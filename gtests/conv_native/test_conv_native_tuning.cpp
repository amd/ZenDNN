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

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#include <sys/stat.h>
#endif

#include "conv_test_utils.hpp"
#include "lowoha_operators/conv/conv_native/planner/conv_native_planner.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_hw.hpp"
#include "matmul_native/native_brgemm_test_utils.hpp"
#include "nlohmann/json.hpp"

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

constexpr const char *kFormat = "zendnnl-native-conv-tuning";

/// A file of one entry; hardware, when not empty, the JSON of its hardware
/// block.
std::string tuning_text(const std::string &match, const std::string &config,
        const char *format = kFormat, int version = 1,
        const std::string &hardware = "") {
    return std::string("{\"format\": \"") + format
            + "\", \"version\": " + std::to_string(version)
            + (hardware.empty() ? "" : ", \"hardware\": " + hardware)
            + ", \"entries\": [{\"match\": {" + match + "}, \"config\": \""
            + config + "\"}]}";
}

/// This CPU's value of every hardware key, as a hardware block.
std::string this_hardware() {
    return native_brgemm_test::hw_match_text(
            zendnnl::lowoha::matmul::native::native_hw());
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

// The schema, with this machine's value of every hardware key (hw_match): the
// hardware block of a file tuned here.
TEST(ConvNativeTuning, SchemaDump) {
    nlohmann::ordered_json doc
            = nlohmann::ordered_json::parse(nat::conv_native_tuning_schema());
    doc["hw_match"] = nlohmann::ordered_json::parse(this_hardware());
    const std::string schema = doc.dump(2);
    std::cout << "BEGIN NATIVE CONV TUNING SCHEMA\n"
              << schema << "\nEND NATIVE CONV TUNING SCHEMA" << std::endl;
    for (const char *key : {"\"kernel\"", "\"mode\"", "\"staged\"",
                 "\"tiles_outer\"", "\"mr\"", "\"oc_threads\"", "\"oc_blocks\"",
                 "\"row_chunks\"", "\"chunk_pixels\"", "\"match_keys\"",
                 "\"plan_line\"", "\"hardware\"", "\"hardware_keys\"",
                 "\"isa_names\"", "\"tuning_versions\"", "\"hw_match\"",
                 "\"families\"", "\"routes\"", "zendnnl-native-conv-tuning"})
        EXPECT_NE(schema.find(key), std::string::npos) << key;
}

// A version 2 file applies where its hardware block holds: with this CPU's
// block, a part of it, or none. A block of another CPU, or one the planner
// cannot read, leaves the heuristic's plan. A version 1 file's block is not
// checked.
TEST(ConvNativeTuning, VersionTwoFilesApplyWhereTheirHardwareHolds) {
    if (!has_vnni()) GTEST_SKIP() << "no AVX512-VNNI";
    conv_case c;
    const std::string match = "\"oc\": 32";
    for (const std::string &hw : {std::string(), this_hardware(),
                 std::string("{\"isa\": [\"avx512vnni\"]}")}) {
        SCOPED_TRACE(hw);
        tuning_file_t file(tuning_text(match, "mr=5", kFormat, 2, hw));
        EXPECT_NE(plan_line(c).find("source=tuned"), std::string::npos);
    }
    for (const char *hw : {"{\"l2_kib\": 1}", "{\"vendor\": \"NoSuchVendor\"}",
                 "{\"l4_kib\": 1}", "{\"l2_kib\": \"big\"}", "[1]",
                 "{\"isa\": [\"avx512_nothing\"]}",
                 "{\"l2_kib\": {\"min\": 2, \"max\": 1}}"}) {
        SCOPED_TRACE(hw);
        tuning_file_t file(tuning_text(match, "mr=5", kFormat, 2, hw));
        EXPECT_NE(plan_line(c).find("source=heuristic"), std::string::npos);
    }
    tuning_file_t old(
            tuning_text(match, "mr=5", kFormat, 1, "{\"l2_kib\": 1}"));
    EXPECT_NE(plan_line(c).find("source=tuned"), std::string::npos);
}

TEST(ConvNativeTuning, FileOfAnotherVersionIsIgnored) {
    if (!has_vnni()) GTEST_SKIP() << "no AVX512-VNNI";
    conv_case c;
    for (const int version : {0, 3}) {
        SCOPED_TRACE(version);
        tuning_file_t file(tuning_text("\"oc\": 32", "mr=5", kFormat, version));
        EXPECT_NE(plan_line(c).find("source=heuristic"), std::string::npos);
    }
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

// ZENDNNL_CONV_NATIVE_CONFIG layers over the matching entry field by field:
// its fields win, the entry's others stay.
TEST(ConvNativeTuning, ConfigOverridesTheFile) {
    if (!has_vnni()) GTEST_SKIP() << "no AVX512-VNNI";
    conv_case c;
    tuning_file_t file(tuning_text("\"oc\": 32", "mr=5:row_chunks=2"));
    env_scope_t config(kConfigEnv, "mr=7:tiles_outer=1");
    nat::conv_native_reload_config();
    const std::string line = plan_line(c);
    EXPECT_NE(line.find("source=tuned+override"), std::string::npos) << line;
    EXPECT_NE(line.find(" mr=7 "), std::string::npos) << line;
    EXPECT_NE(line.find("tiles_outer=1"), std::string::npos) << line;
    EXPECT_NE(line.find("row_chunks=2"), std::string::npos) << line;
}

// The heuristic's constants as config keys: at their defaults the plan is
// the heuristic's, another value moves it.
TEST(ConvNativeTuning, ConstantKeysAtTheirDefaultsKeepThePlan) {
    if (!has_vnni()) GTEST_SKIP() << "no AVX512-VNNI";
    const auto fields = [](const std::string &line) {
        return line.substr(0, line.find(" source="));
    };
    conv_case pw; // a 1x1 of stride 1: gemm chunks of more than 1 KiB
    pw.kh = pw.kw = 1;
    pw.pt = pw.pl = pw.pb = pw.pr = 0;
    pw.ih = pw.iw = 56;
    pw.ic = 256;
    pw.oc = 64;
    conv_case padded; // a narrow padded output: staging, row groups
    padded.ih = padded.iw = 7;
    padded.ic = padded.oc = 256;
    for (const conv_case &c : {conv_case(), pw, padded}) {
        tuning_file_t none("");
        const std::string heuristic = plan_line(c);
        env_scope_t config(kConfigEnv,
                "units_per_thread=8:stage_max_ow=7:tiles_outer_kib=32:"
                "grid_gain_pct=5:chunk_src_kib=64");
        nat::conv_native_reload_config();
        const std::string pinned = plan_line(c);
        EXPECT_EQ(fields(pinned), fields(heuristic));
        EXPECT_NE(pinned.find("source=override"), std::string::npos) << pinned;
    }
    tuning_file_t none("");
    const std::string heuristic = plan_line(pw);
    env_scope_t config(kConfigEnv, "chunk_src_kib=1:units_per_thread=1");
    nat::conv_native_reload_config();
    EXPECT_NE(fields(plan_line(pw)), fields(heuristic));
}

// Each of the heuristic's constants alone moves the plan of a convolution at
// 16 threads: a key the planner stopped reading fails.
TEST(ConvNativeTuning, EachConstantKeyMovesAPlan) {
    if (!has_vnni()) GTEST_SKIP() << "no AVX512-VNNI";
    const auto fields = [](const std::string &line) {
        return line.substr(0, line.find(" source="));
    };
    conv_case pw; // gemm chunks, tiles outer
    pw.kh = pw.kw = 1;
    pw.pt = pw.pl = pw.pb = pw.pr = 0;
    pw.ih = pw.iw = 56;
    pw.ic = 256;
    pw.oc = 64;
    conv_case narrow; // a narrow padded output: staged, few items
    narrow.ih = narrow.iw = 7;
    narrow.ic = narrow.oc = 256;
    conv_case strided; // few pixels a thread: the model's grid
    strided.ih = strided.iw = 56;
    strided.ic = strided.oc = 128;
    strided.sh = strided.sw = 2;
    for (conv_case *c : {&pw, &narrow, &strided})
        c->threads = 16;
    const std::pair<const char *, const conv_case *> keys[]
            = {{"units_per_thread=1", &narrow}, {"stage_max_ow=0", &narrow},
                    {"tiles_outer_kib=1", &pw}, {"grid_gain_pct=100", &strided},
                    {"chunk_src_kib=1", &pw}};
    for (const auto &[config, c] : keys) {
        SCOPED_TRACE(config);
        tuning_file_t none("");
        const std::string heuristic = plan_line(*c);
        env_scope_t set(kConfigEnv, config);
        nat::conv_native_reload_config();
        EXPECT_NE(fields(plan_line(*c)), fields(heuristic));
    }
}

// ZENDNNL_CONV_NATIVE_UARCH sets the cost model's terms; an item of another
// name or of a value out of range is ignored.
TEST(ConvNativeTuning, MachineTermsSetTheModel) {
    if (!has_vnni()) GTEST_SKIP() << "no AVX512-VNNI";
    const auto model_us = [](const std::string &line) {
        return std::stod(line.substr(line.find("model_us=") + 9));
    };
    conv_case c;
    tuning_file_t none("");
    const double base = model_us(plan_line(c));
    {
        env_scope_t uarch("ZENDNNL_CONV_NATIVE_UARCH",
                "bogus=1,ghz=-1,int8_ipc=0,tile_cycles=inf,fork_us=x");
        nat::conv_native_reload_config();
        EXPECT_EQ(model_us(plan_line(c)), base);
    }
    {
        env_scope_t uarch("ZENDNNL_CONV_NATIVE_UARCH", "fork_us=105");
        nat::conv_native_reload_config();
        EXPECT_NEAR(model_us(plan_line(c)), base + 100, 1e-6 * base + 1e-3);
    }
    const std::string schema = nat::conv_native_tuning_schema();
    for (const char *key : {"\"uarch_keys\"", "\"int8_ipc\"", "\"fork_us\"",
                 "\"units_per_thread\"", "\"grid_gain_pct\""})
        EXPECT_NE(schema.find(key), std::string::npos) << key;
    nat::conv_native_reload_config();
}

// A numeric match value is an integer, a list of them or a min-max object.
TEST(ConvNativeTuning, MatchValuesOfRangesAndLists) {
    if (!has_vnni()) GTEST_SKIP() << "no AVX512-VNNI";
    conv_case c; // oc 32
    for (const char *value : {"[16, 32]", "{\"min\": 32}", "{\"max\": 32}",
                 "{\"min\": 1, \"max\": 64}"}) {
        SCOPED_TRACE(value);
        tuning_file_t file(
                tuning_text(std::string("\"oc\": ") + value, "mr=5"));
        EXPECT_NE(plan_line(c).find("source=tuned"), std::string::npos);
    }
    for (const char *value : {"[16, 64]", "{\"min\": 33}", "{\"max\": 31}"}) {
        SCOPED_TRACE(value);
        tuning_file_t file(
                tuning_text(std::string("\"oc\": ") + value, "mr=5"));
        EXPECT_NE(plan_line(c).find("source=heuristic"), std::string::npos);
    }
}

// A path that is not a regular file is ignored without being opened (a FIFO
// would block the call).
TEST(ConvNativeTuning, APathOfNoRegularFileIsIgnored) {
    if (!has_vnni()) GTEST_SKIP() << "no AVX512-VNNI";
    conv_case c;
    for (const std::string &path : {::testing::TempDir(),
                 ::testing::TempDir() + "conv_native_tuning_no_such_file"}) {
        SCOPED_TRACE(path);
        env_scope_t file(kFileEnv, path.c_str());
        env_scope_t config(kConfigEnv, nullptr);
        nat::conv_native_reload_config();
        EXPECT_NE(plan_line(c).find("source=heuristic"), std::string::npos);
    }
    nat::conv_native_reload_config();
}

// A file past 64 MiB is ignored unread, a valid one padded with blanks too.
TEST(ConvNativeTuning, AFileLargerThan64MibIsIgnored) {
    if (!has_vnni()) GTEST_SKIP() << "no AVX512-VNNI";
    conv_case c;
    std::string text = tuning_text("\"oc\": 32", "mr=5");
    {
        tuning_file_t file(text + std::string(1024, ' '));
        ASSERT_NE(plan_line(c).find("source=tuned"), std::string::npos);
    }
    text.resize((size_t(64) << 20) + 1, ' ');
    tuning_file_t file(text);
    EXPECT_NE(plan_line(c).find("source=heuristic"), std::string::npos);
}

#if !defined(_WIN32)
// A FIFO is ignored unopened (an open would block the call). The plan runs in
// a child whose alarm fails, rather than hangs, a loader that opens it.
TEST(ConvNativeTuning, AFifoIsIgnoredUnopened) {
    if (!has_vnni()) GTEST_SKIP() << "no AVX512-VNNI";
    const std::string fifo = ::testing::TempDir() + "conv_native_tuning_fifo";
    std::remove(fifo.c_str());
    if (mkfifo(fifo.c_str(), 0600) != 0)
        GTEST_SKIP() << "mkfifo " << fifo << ": " << std::strerror(errno);
    testing::FLAGS_gtest_death_test_style = "threadsafe";
    EXPECT_EXIT(
            {
                alarm(30);
                env_scope_t file(kFileEnv, fifo.c_str());
                env_scope_t config(kConfigEnv, nullptr);
                nat::conv_native_reload_config();
                conv_case c;
                std::exit(plan_line(c).find("source=heuristic")
                                        != std::string::npos
                                ? 0
                                : 1);
            },
            ::testing::ExitedWithCode(0), "");
    std::remove(fifo.c_str());
}
#endif

// The dot products a cycle of ZENDNNL_MATMUL_NATIVE_UARCH's int8 and bf16
// paths are the cost model's, under ZENDNNL_CONV_NATIVE_UARCH's items. The
// native BRGEMM's model is read once a process: a child reads it.
TEST(ConvNativeTuning, TheMatmulMachineModelSetsTheDotRates) {
    testing::FLAGS_gtest_death_test_style = "threadsafe";
    EXPECT_EXIT(
            {
                env_scope_t matmul(
                        "ZENDNNL_MATMUL_NATIVE_UARCH", "int8_ipc=1,bf16_ipc=3");
                env_scope_t conv("ZENDNNL_CONV_NATIVE_UARCH", "bf16_ipc=4");
                nat::conv_native_reload_config();
                const nlohmann::json u = nlohmann::json::parse(
                        nat::conv_native_tuning_schema())["uarch"];
                std::exit(u["int8_ipc"] == 1.0 && u["bf16_ipc"] == 4.0 ? 0 : 1);
            },
            ::testing::ExitedWithCode(0), "");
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

// A match value of none of the forms would match any value of its key: its
// entry is skipped instead.
TEST(ConvNativeTuning, EntryOfAnotherMatchValueIsSkipped) {
    if (!has_vnni()) GTEST_SKIP() << "no AVX512-VNNI";
    conv_case c;
    for (const char *value :
            {"32.0", "true", "null", "[]", "[32.5]", "{}", "{\"lo\": 1}",
                    "{\"min\": 5, \"max\": 4}", "{\"min\": \"1\"}"}) {
        SCOPED_TRACE(value);
        tuning_file_t file(tuning_text(
                std::string("\"family\": \"int8\", \"oc\": ") + value, "mr=5"));
        EXPECT_NE(plan_line(c).find("source=heuristic"), std::string::npos);
    }
}

// An entry whose match is not an object is skipped, as one of a bad match
// value is; an entry of no match applies to every call.
TEST(ConvNativeTuning, MatchOfNoObjectIsSkipped) {
    if (!has_vnni()) GTEST_SKIP() << "no AVX512-VNNI";
    conv_case c;
    const auto file_of = [](const std::string &match) {
        return std::string("{\"format\": \"") + kFormat
                + "\", \"version\": 1, \"entries\": [{" + match
                + "\"config\": \"mr=5\"}]}";
    };
    for (const char *match : {"\"a_x1\"", "[\"int8\"]", "1", "null"}) {
        SCOPED_TRACE(match);
        tuning_file_t file(file_of(std::string("\"match\": ") + match + ", "));
        EXPECT_NE(plan_line(c).find("source=heuristic"), std::string::npos);
    }
    tuning_file_t file(file_of(""));
    EXPECT_NE(plan_line(c).find("source=tuned"), std::string::npos);
}

// A match bound past int64_t is no match value: the entry is skipped, not
// read wrapped (as a minimum that every call is above).
TEST(ConvNativeTuning, MatchValuesPastInt64AreSkipped) {
    if (!has_vnni()) GTEST_SKIP() << "no AVX512-VNNI";
    conv_case c;
    for (const char *value : {"{\"min\": 9223372036854775808}",
                 "{\"min\": 18446744073709551615}", "[9223372036854775808]"}) {
        SCOPED_TRACE(value);
        tuning_file_t file(
                tuning_text(std::string("\"oc\": ") + value, "mr=5"));
        EXPECT_NE(plan_line(c).find("source=heuristic"), std::string::npos);
    }
    tuning_file_t file(
            tuning_text("\"oc\": {\"min\": -9223372036854775808, \"max\": "
                        "9223372036854775807}",
                    "mr=5"));
    EXPECT_NE(plan_line(c).find("source=tuned"), std::string::npos);
}

// A heuristic's constant past 2^20 is ignored as a value out of range: its
// products with the threads and 1024 would wrap (a gemm chunk of no bytes
// divided by zero).
TEST(ConvNativeTuning, ConstantsPastTheirBoundAreIgnored) {
    if (!has_vnni()) GTEST_SKIP() << "no AVX512-VNNI";
    conv_case c;
    c.kh = c.kw = 1;
    c.pt = c.pl = c.pb = c.pr = 0;
    c.ic = c.oc = 64;
    const std::string heuristic = plan_line(c);
    ASSERT_NE(heuristic.find("mode=gemm"), std::string::npos) << heuristic;
    for (const char *config : {"chunk_src_kib=18014398509481984",
                 "tiles_outer_kib=9007199254740992",
                 "units_per_thread=1152921504606846976", "stage_max_ow=1048577",
                 "chunk_src_kib=1048577"}) {
        SCOPED_TRACE(config);
        env_scope_t env(kConfigEnv, config);
        nat::conv_native_reload_config();
        EXPECT_EQ(plan_line(c), heuristic);
    }
    env_scope_t env(kConfigEnv, "chunk_src_kib=1048576");
    nat::conv_native_reload_config();
    EXPECT_NE(plan_line(c).find("source=override"), std::string::npos);
    env_scope_t none(kConfigEnv, nullptr);
    nat::conv_native_reload_config();
}

// A file nesting deeper than 128 levels is ignored before it is read (its
// hardware block's text would recurse once per level); one within applies.
TEST(ConvNativeTuning, DeeplyNestedFileIsIgnored) {
    if (!has_vnni()) GTEST_SKIP() << "no AVX512-VNNI";
    conv_case c;
    const auto nested = [](size_t levels) {
        return std::string(levels, '[') + std::string(levels, ']');
    };
    for (const std::string &hw :
            {nested(100000), "{\"vendor\": " + nested(200) + "}"}) {
        tuning_file_t file(tuning_text("\"oc\": 32", "mr=5", kFormat, 2, hw));
        EXPECT_NE(plan_line(c).find("source=heuristic"), std::string::npos);
    }
    std::string text = tuning_text("\"oc\": 32", "mr=5");
    text.insert(text.size() - 1, ", \"meta\": " + nested(100));
    tuning_file_t file(text);
    EXPECT_NE(plan_line(c).find("source=tuned"), std::string::npos);
}

// An oc_threads of ZENDNNL_CONV_NATIVE_CONFIG that does not divide the
// threads is ignored before the file's fields: the matching entry's stands,
// with the rest of its plan.
TEST(ConvNativeTuning, AnIgnoredOcThreadsKeepsTheFileOne) {
    if (!has_vnni()) GTEST_SKIP() << "no AVX512-VNNI";
    conv_case c;
    c.ih = c.iw = 7;
    c.ic = c.oc = 512;
    conv_data d = make_data(c);
    conv_params p = make_params(c, d, conv_algo_t::native_direct);
    p.num_threads = 8;
    const std::string heuristic = lc::conv_native_plan_line(p);
    const std::string tuned
            = heuristic.find(" oc_threads=2 ") == std::string::npos
            ? "oc_threads=2"
            : "oc_threads=4";
    tuning_file_t file(tuning_text("\"oc\": 512", tuned + ":mr=4"));
    env_scope_t env(kConfigEnv, "oc_threads=3");
    nat::conv_native_reload_config();
    const std::string line = lc::conv_native_plan_line(p);
    EXPECT_NE(line.find(" " + tuned + " "), std::string::npos) << line;
    EXPECT_NE(line.find(" mr=4 "), std::string::npos) << line;
    EXPECT_NE(line.find(" source=tuned "), std::string::npos) << line;
}

// A mode of ZENDNNL_CONV_NATIVE_CONFIG the call takes by its shape, but not
// under the staging the overrides set together (gemm under an entry's
// staged=1), is ignored before the file's fields: the entry's mode stands.
TEST(ConvNativeTuning, AnIgnoredModeKeepsTheFileOne) {
    if (!has_vnni()) GTEST_SKIP() << "no AVX512-VNNI";
    conv_case c; // a pointwise convolution of stride 1: gemm by its shape
    c.kh = c.kw = 1;
    c.pt = c.pl = c.pb = c.pr = 0;
    c.ic = c.oc = 64;
    tuning_file_t file(tuning_text("\"oc\": 64", "mode=flat:staged=1"));
    env_scope_t env(kConfigEnv, "mode=gemm");
    nat::conv_native_reload_config();
    const std::string line = plan_line(c);
    EXPECT_NE(line.find(" mode=flat "), std::string::npos) << line;
    EXPECT_NE(line.find(" staged=1 "), std::string::npos) << line;
    EXPECT_NE(line.find(" source=tuned "), std::string::npos) << line;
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
