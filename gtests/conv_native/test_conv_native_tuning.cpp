/*******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 ******************************************************************************/

// The native convolution's tuning interface: the schema tools/
// native_conv_tuning reads (printed between markers), the tuning file and its
// precedence under ZENDNNL_CONV_NATIVE_CONFIG.

#include <gtest/gtest.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>

#include "conv_test_utils.hpp"
#include "lowoha_operators/conv/conv_native/planner/conv_native_planner.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_hw.hpp"

using namespace conv_test;
using zendnnl::error_handling::status_t;
namespace nat = zendnnl::lowoha::conv::native;
namespace lc = zendnnl::lowoha::conv;

namespace {

constexpr const char *kFileEnv = "ZENDNNL_CONV_NATIVE_TUNING_FILE";
constexpr const char *kConfigEnv = "ZENDNNL_CONV_NATIVE_CONFIG";

/// A tuning file of text, in the environment (without a config) while it
/// lives.
class tuning_file_t {
public:
    explicit tuning_file_t(const std::string &text) {
        path_ = ::testing::TempDir() + "conv_native_tuning_"
                + std::to_string(reinterpret_cast<uintptr_t>(this)) + ".json";
        std::ofstream(path_) << text;
        file_env_.emplace(kFileEnv, path_.c_str());
        config_env_.emplace(kConfigEnv, nullptr);
        nat::conv_native_reload_config();
    }
    ~tuning_file_t() {
        config_env_.reset();
        file_env_.reset();
        nat::conv_native_reload_config();
        std::remove(path_.c_str());
    }

private:
    std::string path_;
    std::optional<env_scope_t> file_env_, config_env_;
};

std::string tuning_text(const std::string &match, const std::string &config,
        const char *format = "zendnnl-native-conv-tuning") {
    return std::string("{\"format\": \"") + format
            + "\", \"version\": 1, \"entries\": [{\"match\": {" + match
            + "}, \"config\": \"" + config + "\"}]}";
}

/// The default case's plan line.
std::string plan_line(const conv_case &c) {
    conv_data d = make_data(c);
    return lc::conv_native_plan_line(
            make_params(c, d, conv_algo_t::native_direct));
}

bool has_vnni() {
    const auto &hw = zendnnl::lowoha::matmul::native::native_hw();
    return hw.base_isa && hw.uarch.avx512vnni;
}

} // namespace

TEST(ConvNativeTuning, SchemaDump) {
    const std::string schema = nat::conv_native_tuning_schema();
    std::cout << "BEGIN NATIVE CONV TUNING SCHEMA\n"
              << schema << "\nEND NATIVE CONV TUNING SCHEMA" << std::endl;
    for (const char *key : {"\"kernel\"", "\"mode\"", "\"staged\"",
                 "\"tiles_outer\"", "\"mr\"", "\"oc_threads\"", "\"oc_blocks\"",
                 "\"row_chunks\"", "\"chunk_pixels\"", "\"match_keys\"",
                 "\"plan_line\"", "\"hardware\"", "zendnnl-native-conv-tuning"})
        EXPECT_NE(schema.find(key), std::string::npos) << key;
}

TEST(ConvNativeTuning, MatchingEntrySetsThePlan) {
    if (!has_vnni()) GTEST_SKIP() << "no AVX512-VNNI";
    conv_case c;
    c.seed = 31;
    tuning_file_t file(tuning_text(
            "\"family\": \"int8\", \"src\": \"u8\", \"ic\": 16, \"oc\": 32, "
            "\"kh\": 3",
            "mr=5:tiles_outer=1:row_chunks=2"));
    const std::string line = plan_line(c);
    EXPECT_NE(line.find("source=tuned"), std::string::npos) << line;
    EXPECT_NE(line.find(" mr=5 "), std::string::npos) << line;
    EXPECT_NE(line.find("tiles_outer=1"), std::string::npos) << line;
    EXPECT_NE(line.find("row_chunks=2"), std::string::npos) << line;
    conv_data d = make_data(c);
    ASSERT_EQ(run_conv(c, d, conv_algo_t::native_direct), status_t::success);
    EXPECT_EQ(check_output(c, d), "");
}

TEST(ConvNativeTuning, OtherProblemsKeepTheHeuristic) {
    if (!has_vnni()) GTEST_SKIP() << "no AVX512-VNNI";
    conv_case c;
    tuning_file_t file(tuning_text("\"oc\": 999", "mr=5"));
    EXPECT_NE(plan_line(c).find("source=heuristic"), std::string::npos);
}

TEST(ConvNativeTuning, ConfigOverridesTheFile) {
    if (!has_vnni()) GTEST_SKIP() << "no AVX512-VNNI";
    conv_case c;
    tuning_file_t file(tuning_text("\"oc\": 32", "mr=5"));
    env_scope_t config(kConfigEnv, "mr=7");
    nat::conv_native_reload_config();
    const std::string line = plan_line(c);
    EXPECT_NE(line.find("source=override"), std::string::npos) << line;
    EXPECT_NE(line.find(" mr=7 "), std::string::npos) << line;
}

TEST(ConvNativeTuning, FileOfAnotherFormatIsIgnored) {
    if (!has_vnni()) GTEST_SKIP() << "no AVX512-VNNI";
    conv_case c;
    tuning_file_t file(tuning_text("\"oc\": 32", "mr=5", "something-else"));
    EXPECT_NE(plan_line(c).find("source=heuristic"), std::string::npos);
}

// A header of the wrong JSON types is a file of another format: ignored with
// a warning, not thrown.
TEST(ConvNativeTuning, FileOfMistypedHeaderIsIgnored) {
    if (!has_vnni()) GTEST_SKIP() << "no AVX512-VNNI";
    conv_case c;
    const std::string entries
            = "[{\"match\": {\"oc\": 32}, \"config\": \"mr=5\"}]";
    for (const std::string head : {"\"format\": 1, \"version\": 1",
                 "\"format\": \"zendnnl-native-conv-tuning\", "
                 "\"version\": \"1\"",
                 "\"format\": \"zendnnl-native-conv-tuning\", "
                 "\"version\": 1.0"}) {
        SCOPED_TRACE(head);
        tuning_file_t file("{" + head + ", \"entries\": " + entries + "}");
        EXPECT_NE(plan_line(c).find("source=heuristic"), std::string::npos);
    }
    tuning_file_t file(
            "{\"format\": \"zendnnl-native-conv-tuning\", \"version\": 1, "
            "\"entries\": {}}");
    EXPECT_NE(plan_line(c).find("source=heuristic"), std::string::npos);
}

// A match value neither an integer nor a name would match any value of its
// key: its entry is skipped instead.
TEST(ConvNativeTuning, EntryOfAnotherMatchValueIsSkipped) {
    if (!has_vnni()) GTEST_SKIP() << "no AVX512-VNNI";
    conv_case c;
    for (const char *value : {"32.0", "true", "null", "[32]"}) {
        SCOPED_TRACE(value);
        tuning_file_t file(tuning_text(
                std::string("\"family\": \"int8\", \"oc\": ") + value, "mr=5"));
        EXPECT_NE(plan_line(c).find("source=heuristic"), std::string::npos);
    }
}

// An oc_threads that does not divide the threads is ignored: the plan keeps
// the heuristic's threads across the output channels.
TEST(ConvNativeTuning, OcThreadsThatDoNotDivideAreIgnored) {
    if (!has_vnni()) GTEST_SKIP() << "no AVX512-VNNI";
    conv_case c;
    c.ih = c.iw = 7;
    c.ic = c.oc = 512;
    conv_data d = make_data(c);
    conv_params p = make_params(c, d, conv_algo_t::native_direct);
    p.num_threads = 8;
    // The plan's oc_threads under config (none for nullptr).
    const auto oc_threads = [&p](const char *config) {
        env_scope_t env(kConfigEnv, config);
        nat::conv_native_reload_config();
        const std::string line = lc::conv_native_plan_line(p);
        const size_t at = line.find(" oc_threads=");
        return at == std::string::npos
                ? std::string()
                : line.substr(at + 12, line.find(' ', at + 12) - at - 12);
    };
    const std::string heuristic = oc_threads(nullptr);
    ASSERT_NE(heuristic, "");
    ASSERT_NE(heuristic, "1") << "a shape whose heuristic splits the channels";
    EXPECT_EQ(oc_threads("oc_threads=3"), heuristic);
    nat::conv_native_reload_config();
}

// The planner's state outlives static destruction: a plan from an exit
// handler, registered before the process's first plan, still finds it.
TEST(ConvNativeTuning, PlansFromAnExitHandler) {
    if (!has_vnni()) GTEST_SKIP() << "no AVX512-VNNI";
    testing::FLAGS_gtest_death_test_style = "threadsafe";
    EXPECT_EXIT(
            {
                std::atexit([] {
                    conv_case c;
                    c.ih = c.iw = 9;
                    if (plan_line(c).find("CONV.NATIVE") == std::string::npos)
                        std::_Exit(1);
                });
                conv_case c;
                std::exit(plan_line(c).empty() ? 1 : 0);
            },
            ::testing::ExitedWithCode(0), "");
}
