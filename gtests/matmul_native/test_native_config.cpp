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

// Native BRGEMM planner: config text, plan validation, the override and
// tuning-file sources, precedence and fallback, the plan cache, the process
// planner's settings, the kernel registry, the hardware probe, and the
// schema dump.

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <omp.h>

#include "common/zendnnl_global.hpp"
#include "lowoha_operators/common/omp_thread_control.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_src_quant.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_tile_plan.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/families/native_uarch_flags.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/bf16/bf16_brgemm_ukernel.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/int8/native_int4_ukernel.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/int8/native_int8_ukernel.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/native_kernel_registry.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/looper/native_family_traits.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_config.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_planner.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_tuning_file.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_tuning_keys.hpp"
#include "lowoha_operators/matmul/matmul_native/common/cost_model.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_format.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_hw.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_pack.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_utils.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_weight_cache.hpp"
#include "lowoha_operators/matmul/matmul_native/native_layout_policy.hpp"
#include "matmul_native/families/native_bf16_key_docs.hpp"
#include "matmul_native/families/native_f16_key_docs.hpp"
#include "matmul_native/families/native_int4_key_docs.hpp"
#include "matmul_native/families/native_int8_fields.hpp"
#include "matmul_native/families/native_int8_key_docs.hpp"
#include "matmul_native/families/native_q4_0_key_docs.hpp"
#include "matmul_native/families/native_q4_k_key_docs.hpp"
#include "matmul_native/native_brgemm_test_utils.hpp"
#include "matmul_native/native_key_docs.hpp"
#include "nlohmann/json.hpp"

#if !defined(_WIN32)
#include <sys/stat.h>
#endif

namespace {

using namespace zendnnl::lowoha::matmul::native;
using namespace native_brgemm_test::key_docs;
using json = nlohmann::json;
using source_kind = native_plan_source_t;
namespace mm = zendnnl::lowoha::matmul;

bool has_isa() {
    const UarchParams &u = detect_uarch();
    return u.avx512bf16 && u.avx512vnni;
}

native_problem_t problem(
        int M, int N, int K, bool bf16 = true, int threads = 24) {
    native_problem_t p;
    p.M = M;
    p.N = N;
    p.K = K;
    p.pack_nr = 32;
    p.threads = threads;
    p.src_dt = bf16 ? data_type_t::bf16 : data_type_t::u8;
    p.wei_dt = bf16 ? data_type_t::bf16 : data_type_t::s8;
    p.dst_dt = data_type_t::bf16;
    return p;
}

/// The problem of an s4 weight in groups of gs over a bf16 source the call
/// quantizes.
native_problem_t int4_problem(int M, int N, int K, int gs, int threads = 24) {
    native_problem_t p = problem(M, N, K, false, threads);
    p.src_dt = data_type_t::bf16;
    p.wei_dt = data_type_t::s4;
    p.dynamic_quant = true;
    p.int8_scheme = native_int8_scheme_t::per_group;
    p.wei_group_size = gs;
    return p;
}

/// The hardware of the tuning-file examples: every ISA, 48 KiB L1d, 1 MiB
/// L2, 32 MiB L3 shared by 16 logical CPUs, SMT 2, 128 cores.
native_hw_t test_hw() {
    native_hw_t hw;
    hw.uarch.l1d_bytes = 48 << 10;
    hw.uarch.l2_bytes = 1 << 20;
    hw.uarch.l3_domain_bytes = 32 << 20;
    hw.uarch.avx512f = true;
    hw.uarch.avx512bf16 = true;
    hw.uarch.avx512vnni = true;
    hw.logical_cpus = 256;
    hw.smt = 2;
    hw.physical_cores = 128;
    hw.l3_domain_threads = 16;
    return hw;
}

native_config_t config(const std::string &text) {
    native_config_t c;
    std::string why;
    EXPECT_TRUE(parse_native_config(text, c, why)) << text << ": " << why;
    return c;
}

bool parses(const std::string &text) {
    native_config_t c;
    std::string why;
    return parse_native_config(text, c, why);
}

/// The config the source gives p, as text.
std::string config_of(
        const native_config_source_t *source, const native_problem_t &p) {
    if (source == nullptr) return "<no source>";
    const native_config_entry_t *e = source->lookup(p);
    return e == nullptr ? "<none>" : format_native_config(e->config);
}

/// Lines f writes that are planner or loader warnings.
template <typename F>
int warnings_of(F &&f) {
    testing::internal::CaptureStdout();
    f();
    std::cout.flush();
    const std::string out = testing::internal::GetCapturedStdout();
    int n = 0;
    for (size_t at = out.find("native BRGEMM:"); at != std::string::npos;
            at = out.find("native BRGEMM:", at + 1))
        ++n;
    return n;
}

/// n when warnings are written at all.
int shown(int n) {
    return zendnnl::error_handling::apilog_warning_enabled() ? n : 0;
}

/// A tuning file of the format and version this build reads.
std::string tuning(const std::string &rest) {
    return std::string(
                   R"({"format": "zendnnl-native-brgemm-tuning", "version": 2)")
            + (rest.empty() ? "" : ", " + rest) + "}";
}

/// The sources of a tuning file of the given text, read on hw.
native_tuning_sources_t load(
        const std::string &text, const native_hw_t &hw = test_hw()) {
    const native_brgemm_test::temp_file_t file("test.json", text);
    return load_native_tuning_file(file.path(), hw);
}

bool same_grid(const native_plan_t &a, const native_plan_t &b) {
    return a.nr == b.nr && a.mr == b.mr && a.mb == b.mb
            && a.m_blocks == b.m_blocks && a.n_tiles == b.n_tiles
            && a.kc == b.kc && a.threads == b.threads
            && a.col_groups == b.col_groups && a.unit_tiles == b.unit_tiles
            && a.domain_threads == b.domain_threads && a.row_unit == b.row_unit
            && a.traversal == b.traversal
            && a.scratch_floats == b.scratch_floats
            && native_brgemm_test::same_int8_fields(a.int8, b.int8)
            && a.copy_block == b.copy_block && a.copy_par_min == b.copy_par_min;
}

bool same_plan(const native_plan_t &a, const native_plan_t &b) {
    return same_grid(a, b) && a.sources == b.sources
            && a.rules_entry == b.rules_entry && a.table_entry == b.table_entry
            && a.override_entry == b.override_entry;
}

/// A source that gives its one entry to every problem.
class one_entry_source_t final : public native_config_source_t {
public:
    one_entry_source_t(const char *text, const char *label) {
        entry_.config = config(text);
        entry_.label = label;
    }
    const native_config_entry_t *lookup(
            const native_problem_t &) const noexcept override {
        return &entry_;
    }
    const native_config_entry_t &entry() const { return entry_; }

private:
    native_config_entry_t entry_;
};

std::unique_ptr<one_entry_source_t> one_entry(
        const char *text, const char *label) {
    return std::make_unique<one_entry_source_t>(text, label);
}

/// The highest layer the plan applied, heuristic when none.
source_kind top_source(const native_plan_t &q) {
    return native_brgemm_test::top_source(q);
}

/// The docs of the generic keys (kGenericKeys of native_config.cpp), in their
/// order; each family's are kNative<Type>KeyDocs (families/).
const key_doc_t kGenericKeyDocs[] = {
        {"nr", kAllFamilies, true, true, "auto", &field_value<int, &hp_t::nr>},
        {"mr", kAllFamilies, true, true, "auto", &field_value<int, &hp_t::mr>},
        {"mb", kAllFamilies, true, true, "auto", &field_value<int, &hp_t::mb>},
        {"nb", kAllFamilies, true, true, "auto", &field_value<int, &hp_t::nb>},
        {"kc", kFloatFamilies, true, true, "auto",
                &field_value<int, &hp_t::kc>},
        {"col_groups", kAllFamilies, true, true, "auto",
                &field_value<int, &hp_t::col_groups>},
        {"schedule", kAllFamilies, true, true, "auto",
                &field_value<native_schedule_t, &hp_t::schedule>},
        {"traversal", kAllFamilies, true, true, "m_inner",
                &field_value<native_traversal_t, &hp_t::traversal>},
        {"unit_tiles", kAllFamilies, true, true, "auto",
                &field_value<int, &hp_t::unit_tiles>},
        {"threads_cap", kAllFamilies, true, false, "none",
                &field_value<int, &hp_t::threads_cap>},
        {"min_tiles_per_thread", kAllFamilies, true, false, "1",
                &field_value<int, &hp_t::min_tiles_per_thread>},
        {"row_unit", kAllFamilies, true, true, "auto",
                &field_value<int, &hp_t::row_unit>},
        {"tile_rows", kAllFamilies, true, false, "6",
                &field_value<int, &hp_t::tile_rows>},
        {"tall_rows", kFloatFamilies, true, false, "12",
                &field_value<int, &hp_t::tall_rows>},
        {"block_rows", kAllFamilies, true, false, "192",
                &field_value<int, &hp_t::block_rows>},
        {"min_tile_cols", kAllFamilies, true, false, "16",
                &field_value<int, &hp_t::min_tile_cols>},
        {"row_split", kAllFamilies, true, false, "1",
                &field_value<bool, &hp_t::row_split>},
        {"min_pass_k", kAllFamilies, true, false, "256",
                &field_value<int, &hp_t::min_pass_k>},
        {"bf16_l2_pct", kFloatFamilies, true, false, "50",
                &field_value<int, &hp_t::bf16_l2_pct>},
        {"kc_split", kFloatFamilies, true, false, "budget",
                &field_value<native_kc_split_t, &hp_t::kc_split>},
        {"l3_pct", kAllFamilies, true, false, "100",
                &field_value<int, &hp_t::l3_pct>},
        {"domain_threads", kAllFamilies, true, false, "l3_domain_cores",
                &field_value<int, &hp_t::domain_threads>},
        {"copy_block", kAllFamilies, true, false, "64",
                &field_value<int, &hp_t::copy_block>},
        {"bf16_copy_par_min", kFloatFamilies, true, false, "0",
                &field_value<int64_t, &hp_t::bf16_copy_par_min>},
        {"makespan", kAllFamilies, true, false, "1",
                &field_value<int, &hp_t::makespan>},
        {"min_gain_pct", kAllFamilies, true, false, "5",
                &field_value<int, &hp_t::min_gain_pct>},
        {"idle_pct", kAllFamilies, true, false, "10",
                &field_value<int, &hp_t::idle_pct>},
        {"decode_m", kAllFamilies, true, false, "128",
                &field_value<int, &hp_t::decode_m>},
        {"l1_pass", kAllFamilies, true, false, "1",
                &field_value<int, &hp_t::l1_pass>},
        {"l1_pct", kAllFamilies, true, false, "thread_l2",
                &field_value<int, &hp_t::l1_pct>},
        {"l1_pass_max_mb", kAllFamilies, true, false, "64",
                &field_value<int, &hp_t::l1_pass_max_mb>},
        {"traffic_groups", kAllFamilies, true, false, "1",
                &field_value<int, &hp_t::traffic_groups>},
        {"bf16_alias", kFloatFamilies, true, false, "1",
                &field_value<int, &hp_t::bf16_alias>},
        {"bf16_alias_mr", kFloatFamilies, true, false, "8",
                &field_value<int, &hp_t::bf16_alias_mr>},
        {"blocks", kAllFamilies, true, false, "1",
                &field_value<int, &hp_t::blocks>},
        {"bf16_blocks_min_m", kFloatFamilies, true, false, "1024",
                &field_value<int, &hp_t::bf16_blocks_min_m>},
        {"cost_model", kAllFamilies, true, false, "1",
                &field_value<int, &hp_t::cost_model>},
        {"cm_gain_pct", kAllFamilies, true, false, "5",
                &field_value<int, &hp_t::cm_gain_pct>},
        {"cm_short_rows", kAllFamilies, true, false, "8",
                &field_value<int, &hp_t::cm_short_rows>},
        {"cm_fma_pipes", kAllFamilies, true, false, "dot",
                &field_value<int, &hp_t::cm_fma_pipes>},
        {"cm_fma_lat", kAllFamilies, true, false, "6",
                &field_value<int, &hp_t::cm_fma_lat>},
        {"cm_call_cycles", kAllFamilies, true, false, "800",
                &field_value<int, &hp_t::cm_call_cycles>},
        {"cm_tall_pct", kAllFamilies, true, false, "domain_threads",
                &field_value<int, &hp_t::cm_tall_pct>},
        {"cm_l2_bytes", kAllFamilies, true, false, "16",
                &field_value<int, &hp_t::cm_l2_bytes>},
        {"cm_l3_cycles", kAllFamilies, true, false, "10",
                &field_value<int, &hp_t::cm_l3_cycles>},
        {"cm_mem_cycles", kAllFamilies, true, false, "domain_threads",
                &field_value<int, &hp_t::cm_mem_cycles>},
        {"cm_prefetch_kib", kAllFamilies, true, false, "4",
                &field_value<int, &hp_t::cm_prefetch_kib>},
        {"cm_overlap_pct", kAllFamilies, true, false, "20",
                &field_value<int, &hp_t::cm_overlap_pct>},
        {"cm_reuse_pct", kAllFamilies, true, false, "50",
                &field_value<int, &hp_t::cm_reuse_pct>},
        {"cm_stream_cycles", kAllFamilies, true, false, "uarch",
                &field_value<int, &hp_t::cm_stream_cycles>},
        {"cm_sync_tiles", kAllFamilies, true, false, "5",
                &field_value<int, &hp_t::cm_sync_tiles>},
        {"cm_group_slab_pct", kAllFamilies, true, false, "75",
                &field_value<int, &hp_t::cm_group_slab_pct>},
        {"cm_group_l3_pct", kAllFamilies, true, false, "75",
                &field_value<int, &hp_t::cm_group_l3_pct>},
        {"cm_group_skew_pct", kAllFamilies, true, false, "110",
                &field_value<int, &hp_t::cm_group_skew_pct>},
        {"cm_group_rows_pct", kAllFamilies, true, false, "115",
                &field_value<int, &hp_t::cm_group_rows_pct>},
        {"cm_drift_kib", kFloatFamilies, true, false, "4096",
                &field_value<int, &hp_t::cm_drift_kib>},
        {"cm_pass_kib", kFloatFamilies, true, false, "128",
                &field_value<int, &hp_t::cm_pass_kib>},
        {"cm_pass_calls", kFloatFamilies, true, false, "4",
                &field_value<int, &hp_t::cm_pass_calls>},
        {"cm_block_kib", kFloatFamilies, true, false, "16384",
                &field_value<int, &hp_t::cm_block_kib>},
        {"cm_block_k", kFloatFamilies, true, false, "2048",
                &field_value<int, &hp_t::cm_block_k>},
        {"gemv", kAllFamilies, true, false, "1",
                &field_value<bool, &hp_t::gemv>},
        {"gemv_blocks", kAllFamilies, true, true, "auto",
                &field_value<int, &hp_t::gemv_blocks>},
        {"gemv_one_thread_pct", kAllFamilies, true, false, "25",
                &field_value<int, &hp_t::gemv_one_thread_pct>},
};

/// The doc tables: the generic keys' and each family's.
/// A table of key docs: the generic keys' (keys null), or a family
/// module's, with its key table (in whose order its docs are) and the
/// families its module plans.
struct key_doc_table_t {
    const key_doc_t *docs;
    size_t count;
    const native_key_entry_t *keys = nullptr;
    size_t key_count = 0;
    uint32_t module = 0;
};
const key_doc_table_t kKeyDocTables[] = {
        {kGenericKeyDocs, std::size(kGenericKeyDocs)},
        {kNativeBf16KeyDocs, std::size(kNativeBf16KeyDocs), kNativeBf16Keys,
                std::size(kNativeBf16Keys),
                family_bit(native_kernel_kind_t::bf16)},
        {kNativeF16KeyDocs, std::size(kNativeF16KeyDocs), kNativeF16Keys,
                std::size(kNativeF16Keys),
                family_bit(native_kernel_kind_t::f16)
                        | family_bit(native_kernel_kind_t::f16_ph)},
        {kNativeInt8KeyDocs, std::size(kNativeInt8KeyDocs), kNativeInt8Keys,
                std::size(kNativeInt8Keys), kInt8Families},
        {kNativeInt4KeyDocs, std::size(kNativeInt4KeyDocs), kNativeInt4Keys,
                std::size(kNativeInt4Keys),
                family_bit(native_kernel_kind_t::int4)},
        {kNativeQ4_0KeyDocs, std::size(kNativeQ4_0KeyDocs), kNativeQ4_0Keys,
                std::size(kNativeQ4_0Keys),
                family_bit(native_kernel_kind_t::int4)},
        {kNativeQ4_KKeyDocs, std::size(kNativeQ4_KKeyDocs), kNativeQ4_KKeys,
                std::size(kNativeQ4_KKeys),
                family_bit(native_kernel_kind_t::int4)},
};

/// The docs of every table.
size_t key_doc_count() {
    size_t n = 0;
    for (const key_doc_table_t &t : kKeyDocTables)
        n += t.count;
    return n;
}

/// The docs named name.
size_t key_docs_named(const std::string &name) {
    size_t n = 0;
    for (const key_doc_table_t &t : kKeyDocTables)
        for (size_t i = 0; i < t.count; ++i)
            n += name == t.docs[i].name;
    return n;
}

/// The doc of key, nullptr for a key it does not list.
const key_doc_t *key_doc(const native_config_key_t &k) {
    for (const key_doc_table_t &t : kKeyDocTables)
        for (size_t i = 0; i < t.count; ++i)
            if (std::string(t.docs[i].name) == k.name) return &t.docs[i];
    return nullptr;
}

/// A legal value of key, other than its built-in one.
std::string sample_value(const native_config_key_t &k) {
    const key_doc_t *doc = key_doc(k);
    const int64_t builtin
            = doc != nullptr ? doc->value(heuristic_params_t {}) : 0;
    switch (k.type) {
        case native_key_type_t::int32:
        case native_key_type_t::int64:
            return std::to_string(k.max != builtin ? k.max : k.min);
        case native_key_type_t::boolean: return builtin != 0 ? "0" : "1";
        case native_key_type_t::cw_list: return "16";
        default: {
            // The sample of col_groups pins it, which only the row-group
            // schedule allows.
            if (k.type == native_key_type_t::schedule) return "row_groups";
            const std::vector<std::string> names
                    = native_brgemm_test::native_enum_values(k.type);
            return names[builtin == 0 ? names.size() - 1 : 0];
        }
    }
}

} // namespace

TEST(NativeConfigText, RoundTripsEveryKey) {
    size_t count = 0;
    const native_config_key_t *keys = native_config_keys(count);
    ASSERT_GT(count, 0u);
    std::string all;
    for (size_t i = 0; i < count; ++i) {
        const std::string text
                = std::string(keys[i].name) + "=" + sample_value(keys[i]);
        native_config_t c;
        std::string why;
        ASSERT_TRUE(parse_native_config(text, c, why)) << text << ": " << why;
        EXPECT_FALSE(c.empty()) << text;
        EXPECT_EQ(format_native_config(c), text);
        native_config_t again;
        ASSERT_TRUE(parse_native_config(format_native_config(c), again, why));
        EXPECT_TRUE(again == c) << text;
        all += (all.empty() ? "" : ",") + text;
    }
    // Every key at once comes back in schema order.
    native_config_t c = config(all);
    EXPECT_EQ(format_native_config(c), all);
    EXPECT_TRUE(native_config_t {}.empty());
    EXPECT_EQ(format_native_config(native_config_t {}), "");
    EXPECT_TRUE(parses("") && parses("  "));
}

// Every key of today applies to the calls of every family, those its doc
// names among them, so that no call drops a key it set before.
TEST(NativeConfigText, EveryKeyAppliesToTheFamiliesOfItsDoc) {
    size_t count = 0;
    const native_config_key_t *keys = native_config_keys(count);
    ASSERT_EQ(count, key_doc_count());
    for (size_t i = 0; i < count; ++i) {
        EXPECT_EQ(keys[i].families, kNativeKeyEveryFamily) << keys[i].name;
        const key_doc_t *doc = key_doc(keys[i]);
        ASSERT_NE(doc, nullptr) << keys[i].name;
        for (const native_family_desc_t &f : kNativeFamilies) {
            if (((doc->families >> static_cast<int>(f.id)) & 1u) == 0) continue;
            EXPECT_TRUE(keys[i].applies_to(f.id))
                    << keys[i].name << " " << f.name;
        }
    }
    native_config_key_t k = keys[0];
    k.families = 1u << static_cast<int>(native_kernel_kind_t::int8);
    EXPECT_TRUE(k.applies_to(native_kernel_kind_t::int8));
    EXPECT_FALSE(k.applies_to(native_kernel_kind_t::bf16));
}

// The key docs of the schema dump list every key once, each family's table
// its key table's keys in order; each built-in value is heuristic_params_t's,
// and each key moves the field its doc reads.
TEST(NativeConfigText, KeyDocsMatchTheKeyTable) {
    size_t count = 0;
    const native_config_key_t *keys = native_config_keys(count);
    ASSERT_EQ(count, key_doc_count());
    // A module's docs follow its key table, and name only the families its
    // module plans (the INT8 tile's keys those of INT4 too).
    for (const key_doc_table_t &t : kKeyDocTables) {
        if (t.keys == nullptr) continue;
        ASSERT_EQ(t.key_count, t.count);
        for (size_t i = 0; i < t.count; ++i) {
            EXPECT_EQ(std::string(t.keys[i].key.name), t.docs[i].name) << i;
            EXPECT_NE(t.docs[i].families, 0u) << t.docs[i].name;
            EXPECT_EQ(t.docs[i].families & ~t.module, 0u) << t.docs[i].name;
        }
    }
    const heuristic_params_t defaults;
    for (size_t i = 0; i < count; ++i) {
        const native_config_key_t &k = keys[i];
        ASSERT_EQ(key_docs_named(k.name), 1u) << k.name;
        const key_doc_t &d = *key_doc(k);
        const int64_t v = d.value(defaults);
        int64_t text_value = 0;
        const bool integer = k.type == native_key_type_t::int32
                || k.type == native_key_type_t::int64;
        if (integer && !native_text_int64(d.builtin, text_value)) {
            // -1: col_groups by the schedule, cm_tall_pct by the L3 domain,
            // cm_stream_cycles by the machine model (0 is a rate), int4_l1_pct
            // (q4_0_l1_pct, q4_k_l1_pct) and l1_pct by the L2 of the plan's
            // threads, int8_blocks_min_m by the tile's slab and the L3 domain,
            // int8_wide_min_m and int8_u8_src by the machine's INT8 dot rate,
            // int8_dq_fuse by the source's values and int8_dq_fuse_max_m by
            // the rule's decode rows;
            // row_unit 12: the rules' unit, which the cost model's row groups
            // of short calls replace by cm_short_rows.
            const std::string name = k.name;
            const int64_t auto_value = name == "row_unit" ? 12
                    : name == "col_groups" || name == "cm_tall_pct"
                            || name == "cm_stream_cycles"
                            || name == "int4_l1_pct" || name == "q4_0_l1_pct"
                            || name == "q4_k_l1_pct" || name == "l1_pct"
                            || name == "int8_blocks_min_m"
                            || name == "int8_wide_min_m"
                            || name == "int8_u8_src" || name == "int8_dq_fuse"
                            || name == "int8_dq_fuse_max_m"
                    ? -1
                    : 0;
            EXPECT_EQ(v, auto_value) << k.name;
        } else {
            const native_config_t c
                    = config(std::string(k.name) + "=" + d.builtin);
            EXPECT_EQ(d.value(apply_native_config(defaults, c)), v) << k.name;
        }
        const native_config_t other
                = config(std::string(k.name) + "=" + sample_value(k));
        EXPECT_NE(d.value(apply_native_config(defaults, other)), v) << k.name;
        const std::vector<std::string> names
                = native_brgemm_test::native_enum_values(k.type);
        for (const std::string &n : names)
            EXPECT_TRUE(parses(std::string(k.name) + "=" + n)) << k.name;
        if (!names.empty()) {
            EXPECT_FALSE(parses(std::string(k.name) + "=x" + names[0]));
        }
    }
}

TEST(NativeConfigText, RejectsBadTokensAndRanges) {
    for (const char *bad : {"nr=24", "nr=8", "nr=48", "nr=96", "nr=256",
                 "nr=16,nr=32", "foo=1", "nr", "nr=", "=16", "nr=16,", ",nr=16",
                 "nr=16;mb=8", "nr=1 6", "nr=16x", "nr=+16", "mb=99999999999",
                 "mr=0", "mr=13", "kc=1", "kc=1073741825", "col_groups=-1",
                 "col_groups=1025", "schedule=rows", "traversal=k_inner",
                 "threads_cap=0", "min_tiles_per_thread=65", "row_unit=0",
                 "tile_rows=13", "tall_rows=0", "block_rows=8193",
                 "min_tile_cols=8", "min_tile_cols=64", "row_split=2",
                 "row_split=yes", "min_pass_k=255", "min_pass_k=0",
                 "bf16_l2_pct=0", "bf16_l2_pct=1001", "kc_split=half",
                 "l3_pct=0", "domain_threads=0", "domain_threads=1025",
                 "int8_mr=13", "int8_mr_wide=1", "int8_cw=32", "int8_cw=64/16",
                 "int8_cw=8/16", "int8_cw=", "int8_cw=16/", "int8_l2_pct=0",
                 "int8_kc=6", "int8_kc=0", "direct_store=-1",
                 "bias_in_dequant=2", "copy_block=0", "copy_block=4097",
                 "bf16_copy_par_min=-1", "int8_copy_par_min=1099511627777",
                 "split=0", "k_split=1", "makespan=2", "makespan=-1",
                 "min_gain_pct=101", "idle_pct=0", "idle_pct=101",
                 "decode_m=-1", "l1_pass=on", "l1_pct=-2", "l1_pct=1001",
                 "l1_pass_max_mb=0", "l1_pass_max_mb=8193", "traffic_groups=2",
                 "bf16_alias=2", "bf16_alias=-1", "bf16_alias_mr=0",
                 "bf16_alias_mr=13", "bf16_narrow_n=2", "bf16_narrow_n=-1",
                 "bf16_narrow_n_min_m=0", "bf16_narrow_n_min_m=1073741825",
                 "bf16_traversal=2", "bf16_traversal=-1", "bf16_superblock=2",
                 "bf16_superblock=-1", "sb_kib=0", "sb_kib=1073741825",
                 "f16_wide_min_m=0", "f16_wide_min_m=1073741825",
                 "unit_tiles=0", "unit_tiles=4097", "nb=0", "nb=8", "nb=24",
                 "nb=-16", "nb=1048592", "blocks=2", "blocks=-1",
                 "bf16_blocks_min_m=0", "int8_blocks_min_m=1073741825",
                 "gemv=2", "gemv=auto", "gemv=-1", "gemv_blocks=0",
                 "gemv_blocks=5", "gemv_blocks=x", "gemv_one_thread_pct=-1",
                 "gemv_one_thread_pct=1001", "gemv_one_thread_pct=25%"}) {
        EXPECT_FALSE(parses(bad)) << bad;
    }
    // Every integer key rejects one past each end of its range.
    size_t count = 0;
    const native_config_key_t *keys = native_config_keys(count);
    for (size_t i = 0; i < count; ++i) {
        const native_config_key_t &k = keys[i];
        if (k.type != native_key_type_t::int32
                && k.type != native_key_type_t::int64)
            continue;
        const std::string name = std::string(k.name) + "=";
        EXPECT_FALSE(parses(name + std::to_string(k.min - 1))) << k.name;
        EXPECT_FALSE(parses(name + std::to_string(k.max + 1))) << k.name;
        EXPECT_TRUE(parses(name + std::to_string(k.min))) << k.name;
        EXPECT_TRUE(parses(name + std::to_string(k.max))) << k.name;
        if (k.step > 1) {
            EXPECT_FALSE(parses(name + std::to_string(k.min + 1))) << k.name;
        }
    }
    native_config_t c;
    std::string why;
    EXPECT_FALSE(parse_native_config("foo=1", c, why));
    EXPECT_NE(why.find("foo"), std::string::npos) << why;
}

TEST(NativeConfigText, CrossFieldRules) {
    EXPECT_FALSE(parses("schedule=slice,col_groups=4"));
    EXPECT_FALSE(parses("col_groups=0,schedule=row_groups"));
    EXPECT_FALSE(parses("schedule=blocks,col_groups=0"));
    EXPECT_FALSE(parses("col_groups=2,schedule=blocks"));
    EXPECT_TRUE(parses("schedule=blocks,unit_tiles=4"));
    EXPECT_TRUE(parses("schedule=slice,col_groups=0"));
    EXPECT_TRUE(parses("schedule=row_groups,col_groups=4"));
    EXPECT_TRUE(parses("schedule=auto,col_groups=0"));
    EXPECT_TRUE(parses("schedule=auto,col_groups=8"));
    native_config_t c;
    c.schedule = native_schedule_t::slice;
    c.col_groups = 2;
    std::string why;
    EXPECT_FALSE(check_native_config(c, why));
    c.col_groups = 0;
    EXPECT_TRUE(check_native_config(c, why));
}

// nb, the unit of the blocks schedule in columns, sets together with
// unit_tiles, the unit in tiles, and replaces it: the unit takes nb / nr
// tiles.  Like schedule and col_groups, the two choose one unit width: a
// layer that sets either replaces both of the layers under it.
TEST(NativeConfigText, NbReplacesUnitTiles) {
    for (const char *good : {"nb=16", "nb=48", "nb=1048576", " NB = 256 "})
        EXPECT_TRUE(parses(good)) << good;
    const native_config_t both = config("unit_tiles=4,schedule=blocks,nb=128");
    EXPECT_EQ(
            format_native_config(both), "nb=128,schedule=blocks,unit_tiles=4");
    native_config_t layered = config("schedule=blocks,unit_tiles=4,mb=24");
    merge_native_config(layered, config("nb=128"));
    EXPECT_EQ(format_native_config(layered), "mb=24,nb=128,schedule=blocks");
    merge_native_config(layered, config("unit_tiles=2"));
    EXPECT_EQ(format_native_config(layered),
            "mb=24,schedule=blocks,unit_tiles=2");
    merge_native_config(layered, both);
    EXPECT_TRUE(layered == config(format_native_config(both) + ",mb=24"));
    const heuristic_params_t hp
            = apply_native_config(heuristic_params_t {}, both);
    EXPECT_EQ(hp.nb, 128);
    EXPECT_EQ(hp.unit_tiles, 4);
    const native_problem_t p = problem(1024, 4096, 1024);
    for (const int nr : {16, 32}) {
        heuristic_params_t pinned = hp;
        pinned.nr = nr;
        // One pass over K: no bound on the tiles of a unit.
        pinned.kc = p.K;
        const native_plan_t q = heuristic_plan(p, detect_uarch(), pinned);
        EXPECT_EQ(q.unit_tiles, 128 / nr) << nr;
        if (has_isa()) { EXPECT_EQ(validate_native_plan(q, p), nullptr) << nr; }
        pinned.nb = 0;
        EXPECT_EQ(heuristic_plan(p, detect_uarch(), pinned).unit_tiles, 4)
                << nr;
    }
}

TEST(NativeConfigText, KeysAndValuesIgnoreCaseAndSpaces) {
    const native_config_t c = config(
            " NR = 16 , Schedule = ROW_GROUPS , Row_Split = Off , "
            "int8_cw = 16 / 32 , direct_store = TRUE , Blocks = 0 ");
    EXPECT_EQ(format_native_config(c),
            "nr=16,schedule=row_groups,row_split=0,int8_cw=32/16,"
            "direct_store=1,blocks=0");
}

TEST(NativeConfigText, RuleSwitchesSetOff) {
    const heuristic_params_t off = apply_native_config(
            heuristic_params_t {}, config(native_brgemm_test::kNativeRulesOff));
    EXPECT_EQ(off.makespan, 0);
    EXPECT_EQ(off.l1_pass, 0);
    EXPECT_EQ(off.traffic_groups, 0);
    EXPECT_EQ(off.bf16_alias, 0);
    EXPECT_EQ(off.bf16.narrow_n, 0);
    EXPECT_EQ(off.bf16.traversal, 0);
    EXPECT_EQ(off.bf16.superblock, 0);
    EXPECT_EQ(off.blocks, 0);
    // The rule constants take any legal value; the switches stay as they
    // are.
    const heuristic_params_t tuned = apply_native_config(heuristic_params_t {},
            config("min_gain_pct=0,idle_pct=100,decode_m=0,l1_pct=1000,"
                   "l1_pass_max_mb=8192,bf16_alias_mr=12,"
                   "bf16_narrow_n_min_m=1,f16_wide_min_m=1,"
                   "bf16_blocks_min_m=1,int8_blocks_min_m=1073741824"));
    EXPECT_EQ(tuned.makespan, 1);
    EXPECT_EQ(tuned.min_gain_pct, 0);
    EXPECT_EQ(tuned.idle_pct, 100);
    EXPECT_EQ(tuned.decode_m, 0);
    EXPECT_EQ(tuned.l1_pct, 1000);
    EXPECT_EQ(tuned.l1_pass_max_mb, 8192);
    EXPECT_EQ(tuned.bf16_alias_mr, 12);
    EXPECT_EQ(tuned.bf16.narrow_n_min_m, 1);
    EXPECT_EQ(tuned.f16.wide_min_m, 1);
    EXPECT_EQ(tuned.bf16_blocks_min_m, 1);
    EXPECT_EQ(tuned.int8.blocks_min_m, 1073741824);
}

TEST(NativeConfigText, MergeAndApply) {
    native_config_t base = config("nr=16,mb=24,kc_split=equal");
    const native_config_t overlay = config("mb=48,threads_cap=8");
    merge_native_config(base, overlay);
    EXPECT_EQ(format_native_config(base),
            "nr=16,mb=48,threads_cap=8,kc_split=equal");
    EXPECT_FALSE(base == overlay);
    native_config_t unchanged = overlay;
    merge_native_config(unchanged, native_config_t {});
    EXPECT_TRUE(unchanged == overlay);

    const heuristic_params_t hp
            = apply_native_config(heuristic_params_t {}, base);
    EXPECT_EQ(hp.nr, 16);
    EXPECT_EQ(hp.mb, 48);
    EXPECT_EQ(hp.threads_cap, 8);
    EXPECT_EQ(hp.kc_split, native_kc_split_t::equal);
    EXPECT_EQ(hp.block_rows, 192);
    EXPECT_EQ(hp.col_groups, -1);
    const heuristic_params_t same
            = apply_native_config(heuristic_params_t {}, native_config_t {});
    EXPECT_EQ(same.nr, 0);
    EXPECT_EQ(same.int8.copy_par_min, 65536);
    EXPECT_EQ(same.int8.cw_mask, kNativeInt8CwAll);
}

TEST(NativeConfigValidate, BuiltInPlansAreLegal) {
    if (!has_isa()) GTEST_SKIP() << "the CPU lacks AVX512-BF16 or AVX512-VNNI";
    const auto planner = make_native_planner(nullptr, nullptr);
    ASSERT_FALSE(planner->has_sources());
    for (const bool bf16 : {true, false})
        for (const int M : {1, 2, 5, 7, 12, 13, 16, 24, 64, 100, 192, 193, 512,
                     1024, 4096})
            for (const int N : {32, 64, 96, 1024, 4096, 14336})
                for (const int K : {64, 100, 4096, 14336})
                    for (const int T : {1, 8, 24, 64, 128, 256}) {
                        const native_problem_t p = problem(M, N, K, bf16, T);
                        const native_plan_t q = heuristic_plan(p,
                                native_team_uarch(
                                        native_plan_uarch(), native_hw(), T),
                                heuristic_params_t {});
                        const char *why = validate_native_plan(q, p);
                        ASSERT_EQ(why, nullptr)
                                << why << " M=" << M << " N=" << N << " K=" << K
                                << " T=" << T << " bf16=" << bf16;
                        ASSERT_TRUE(same_plan(planner->plan(p), q));
                    }
}

// The K passes of a plan start where the one before ends: a bf16 plan of K
// 2147483646 under the kc override 1024 takes 2097152
// passes, the last of 1022 values from 2147482624, and an f32 plan of K
// 2147483647 under the largest kc override, 1 << 30, two passes, the last
// of 1073741823 values; no start passes K.
TEST(NativeConfigValidate, KPassesOfAPlanEndAtK) {
    struct case_t {
        data_type_t dt;
        int K, kc, passes, last;
    };
    for (const case_t c :
            {case_t {data_type_t::bf16, 2147483646, 1024, 2097152, 1022},
                    case_t {data_type_t::f32, std::numeric_limits<int>::max(),
                            1 << 30, 2, (1 << 30) - 1}}) {
        SCOPED_TRACE("K " + std::to_string(c.K));
        native_problem_t p = problem(4, 32, c.K, true, 1);
        p.src_dt = p.wei_dt = c.dt;
        p.dst_dt = data_type_t::f32;
        heuristic_params_t hp;
        hp.kc = c.kc;
        const native_plan_t q = heuristic_plan(p, native_plan_uarch(), hp);
        // validate_native_plan() asks the kernel registry, which holds only
        // the kernels of the CPU's ISA; the walk below needs no kernel.
        if (has_isa()) { ASSERT_EQ(validate_native_plan(q, p), nullptr); }
        ASSERT_EQ(q.kc, c.kc);
        int passes = 0, last = 0;
        int64_t done = 0;
        native_k_passes_t pass {c.K, q.kc};
        while (pass.next()) {
            ASSERT_EQ(pass.k0, done) << "pass " << passes;
            ASSERT_GE(pass.kl, 1);
            ASSERT_LE(pass.kl, q.kc);
            done += pass.kl;
            last = pass.kl;
            ASSERT_LT(passes++, c.passes) << "a pass past K";
        }
        EXPECT_EQ(passes, c.passes);
        EXPECT_EQ(done, c.K);
        EXPECT_EQ(last, c.last);
        EXPECT_EQ(pass.k0, c.K);
    }
}

TEST(NativeConfigValidate, RejectsEachRule) {
    if (!has_isa()) GTEST_SKIP() << "the CPU lacks AVX512-BF16 or AVX512-VNNI";
    const UarchParams u = native_brgemm_test::native_example_uarch();
    const native_problem_t bp = problem(256, 4096, 4096, true, 24);
    const native_plan_t b = heuristic_plan(bp, u, heuristic_params_t {});
    ASSERT_EQ(validate_native_plan(b, bp), nullptr);
    const auto rejects
            = [](const native_problem_t &p, native_plan_t q, auto &&change) {
        change(q);
        return validate_native_plan(q, p) != nullptr;
    };
    // Whether rule 1 (the tile width) is the rule a plan breaks.
    const auto width_rejects
            = [](const native_plan_t &q, const native_problem_t &p) {
        const char *why = validate_native_plan(q, p);
        return why != nullptr && std::string(why).rfind("nr ", 0) == 0;
    };
    // 1. nr is 16 or 32 and divides pack_nr; a tile of 64 or 128 columns
    // takes 32-column slabs inside its pack blocks: of 64- or 128-column
    // blocks only.
    native_plan_t n48 = b;
    n48.nr = 48;
    EXPECT_TRUE(width_rejects(n48, bp));
    for (const int nr : {64, 128}) {
        heuristic_params_t wide_tiles;
        wide_tiles.nr = nr;
        EXPECT_EQ(validate_native_plan(heuristic_plan(bp, u, wide_tiles), bp),
                nullptr)
                << nr;
        for (const int pack_nr : {16, 48, 64, 128}) {
            native_problem_t other = bp;
            other.pack_nr = pack_nr;
            const native_plan_t q = heuristic_plan(other, u, wide_tiles);
            if (pack_nr == 64 || pack_nr == 128) {
                EXPECT_EQ(validate_native_plan(q, other), nullptr)
                        << nr << " columns of " << pack_nr << "-column blocks";
            } else {
                EXPECT_TRUE(width_rejects(q, other))
                        << nr << " columns of " << pack_nr << "-column blocks";
            }
        }
    }
    // 2. The grid covers the problem.
    EXPECT_TRUE(rejects(bp, b, [](native_plan_t &q) { ++q.n_tiles; }));
    EXPECT_TRUE(rejects(bp, b, [](native_plan_t &q) { ++q.m_blocks; }));
    EXPECT_TRUE(rejects(bp, b, [](native_plan_t &q) { q.mb = 0; }));
    EXPECT_TRUE(rejects(bp, b, [](native_plan_t &q) { q.mb = 257; }));
    // 3. Rows per call, and a BF16 kernel for every row count up to mr.
    EXPECT_TRUE(rejects(bp, b, [](native_plan_t &q) { q.mr = 0; }));
    EXPECT_TRUE(rejects(bp, b, [](native_plan_t &q) { q.mr = 13; }));
    heuristic_params_t narrow;
    narrow.nr = 16;
    narrow.mr = 6;
    EXPECT_EQ(validate_native_plan(heuristic_plan(bp, u, narrow), bp), nullptr);
    narrow.mr = 7;
    EXPECT_NE(validate_native_plan(heuristic_plan(bp, u, narrow), bp), nullptr);
    // 4. A BF16 K pass below K is even.
    EXPECT_TRUE(rejects(bp, b, [](native_plan_t &q) {
        q.kc = 255;
        q.scratch_floats = static_cast<size_t>(q.mb) * q.nr;
    }));
    EXPECT_TRUE(rejects(bp, b, [](native_plan_t &q) {
        q.kc = 1;
        q.scratch_floats = static_cast<size_t>(q.mb) * q.nr;
    }));
    // 5. The team.
    EXPECT_TRUE(rejects(bp, b, [](native_plan_t &q) { q.threads = 0; }));
    EXPECT_TRUE(rejects(bp, b, [](native_plan_t &q) { q.threads = 25; }));
    // 6. Column groups at most the team and the column tiles, for BF16
    //    dividing neither or both (outside BF16, both: below).
    EXPECT_FALSE(rejects(bp, b, [](native_plan_t &q) { q.col_groups = 5; }));
    EXPECT_TRUE(rejects(
            bp, b, [](native_plan_t &q) { q.col_groups = q.threads + 1; }));
    {
        // N 256: groups past the column tiles but within a team of 24.
        const native_problem_t np = problem(256, 256, 4096, true, 24);
        native_plan_t q = heuristic_plan(np, u, heuristic_params_t {});
        q.threads = np.threads;
        ASSERT_EQ(validate_native_plan(q, np), nullptr);
        q.col_groups = q.n_tiles + 1;
        ASSERT_LE(q.col_groups, q.threads);
        const char *why = validate_native_plan(q, np);
        ASSERT_NE(why, nullptr);
        EXPECT_NE(std::string(why).find("col_groups"), std::string::npos)
                << why;
    }
    EXPECT_TRUE(rejects(bp, b, [](native_plan_t &q) { q.col_groups = -1; }));
    // 7. Units and copy sizes.
    EXPECT_TRUE(rejects(bp, b, [](native_plan_t &q) { q.row_unit = 0; }));
    EXPECT_TRUE(rejects(bp, b, [](native_plan_t &q) { q.copy_block = 0; }));
    EXPECT_TRUE(rejects(bp, b, [](native_plan_t &q) { q.copy_par_min = -1; }));
    // 10. The scratch.
    EXPECT_TRUE(rejects(bp, b, [](native_plan_t &q) { ++q.scratch_floats; }));
    // 11. The blocks schedule: at most n_tiles tiles per unit, no column
    // groups, domains of at least one thread, and with K passes the
    // accumulators of every tile of a unit.
    heuristic_params_t blocks;
    blocks.schedule = native_schedule_t::blocks;
    blocks.unit_tiles = 3;
    blocks.kc = 1024;
    const native_plan_t k = heuristic_plan(bp, u, blocks);
    ASSERT_EQ(validate_native_plan(k, bp), nullptr);
    ASSERT_EQ(k.unit_tiles, 3);
    ASSERT_LT(k.kc, bp.K);
    EXPECT_EQ(k.col_groups, 0);
    EXPECT_EQ(k.scratch_floats, static_cast<size_t>(k.mb) * k.nr * 3);
    EXPECT_TRUE(rejects(bp, k, [](native_plan_t &q) { q.unit_tiles = -1; }));
    EXPECT_TRUE(rejects(bp, k, [](native_plan_t &q) {
        q.unit_tiles = q.n_tiles + 1;
        q.scratch_floats = static_cast<size_t>(q.mb) * q.nr * q.unit_tiles;
    }));
    EXPECT_TRUE(rejects(bp, k, [](native_plan_t &q) { q.col_groups = 2; }));
    EXPECT_TRUE(rejects(bp, k, [](native_plan_t &q) { q.domain_threads = 0; }));
    EXPECT_TRUE(rejects(bp, k, [](native_plan_t &q) {
        q.scratch_floats = static_cast<size_t>(q.mb) * q.nr;
    }));
    // A unit of every tile; under BF16 K passes at most the tiles whose
    // accumulators fit the bf16_l2_pct share of L2.
    UarchParams l2 = u;
    l2.l2_bytes = 1 << 20;
    blocks.kc = bp.K;
    blocks.unit_tiles = 100000;
    const native_plan_t one = heuristic_plan(bp, l2, blocks);
    ASSERT_EQ(validate_native_plan(one, bp), nullptr);
    EXPECT_EQ(one.unit_tiles, one.n_tiles);
    EXPECT_EQ(one.scratch_floats, static_cast<size_t>(one.mr) * one.nr);
    blocks.kc = 1024;
    const native_plan_t bound = heuristic_plan(bp, l2, blocks);
    ASSERT_EQ(validate_native_plan(bound, bp), nullptr);
    const int64_t share = l2.l2_bytes / 2;
    const int64_t tile_bytes
            = static_cast<int64_t>(bound.mb) * bound.nr * sizeof(float);
    EXPECT_EQ(bound.unit_tiles,
            std::clamp<int64_t>(share / tile_bytes, 1, bound.n_tiles));
    EXPECT_LT(bound.unit_tiles, bound.n_tiles);
    EXPECT_LE(
            static_cast<int64_t>(bound.scratch_floats * sizeof(float)), share);

    // 8, 9. INT8 widths, rows per call and K passes.
    const native_problem_t ip = problem(64, 4096, 4096, false, 24);
    const native_plan_t i = heuristic_plan(ip, u, heuristic_params_t {});
    ASSERT_EQ(validate_native_plan(i, ip), nullptr);
    ASSERT_EQ(i.nr, 32);
    // An INT8 plan of 64 or 128 columns, its grid and scratch made for them,
    // takes 32-column slabs; one of 256 columns breaks the width rule.
    for (const int nr : {64, 128, 256}) {
        native_plan_t wide = i;
        wide.nr = nr;
        wide.n_tiles = ip.N / nr;
        wide.scratch_floats = native_plan_scratch_floats(wide, ip);
        if (nr == 256)
            EXPECT_TRUE(width_rejects(wide, ip));
        else
            EXPECT_EQ(validate_native_plan(wide, ip), nullptr) << nr;
    }
    EXPECT_TRUE(rejects(
            ip, i, [](native_plan_t &q) { q.int8.cw_mask = kNativeInt8Cw32; }));
    // Column groups of any count up to the team and the column tiles; more
    // break the rule.
    EXPECT_FALSE(rejects(ip, i, [](native_plan_t &q) { q.col_groups = 5; }));
    EXPECT_FALSE(rejects(ip, i, [](native_plan_t &q) { q.col_groups = 3; }));
    EXPECT_TRUE(rejects(
            ip, i, [](native_plan_t &q) { q.col_groups = q.threads + 1; }));
    EXPECT_TRUE(rejects(ip, i, [](native_plan_t &q) { q.int8.rows_nv1 = 13; }));
    EXPECT_TRUE(rejects(ip, i, [](native_plan_t &q) { q.int8.rows_nv1 = 0; }));
    EXPECT_TRUE(rejects(ip, i, [](native_plan_t &q) { q.int8.rows_nv2 = 13; }));
    EXPECT_TRUE(
            rejects(ip, i, [](native_plan_t &q) { q.int8.pass_quads = -1; }));
    EXPECT_TRUE(
            rejects(ip, i, [](native_plan_t &q) { q.int8.pass_budget = -1; }));
    // A per-group problem takes the group kernel's rows per call, 12 at 16
    // columns and 6 at 32; more rows at 32 columns are illegal for it, and
    // the per-channel plan with them too.
    native_problem_t gp = ip;
    gp.int8_scheme = native_int8_scheme_t::per_group;
    const native_plan_t g = heuristic_plan(gp, u, heuristic_params_t {});
    EXPECT_EQ(g.int8.rows_nv1, 12);
    EXPECT_EQ(g.int8.rows_nv2, 6);
    ASSERT_EQ(validate_native_plan(g, gp), nullptr);
    EXPECT_TRUE(rejects(gp, g, [](native_plan_t &q) { q.int8.rows_nv2 = 7; }));
    EXPECT_NE(validate_native_plan(i, gp), nullptr);
    // An s4 weight of several groups takes the INT4 group kernel's rows, 12
    // and 6; one of one group over K the kernels of one group, 12 at both
    // widths, which a weight of several groups may not take.
    native_problem_t s4 = gp;
    s4.wei_dt = data_type_t::s4;
    s4.wei_group_size = 128;
    s4.wei_scale_bytes = 2;
    const native_plan_t q4 = heuristic_plan(s4, u, heuristic_params_t {});
    EXPECT_FALSE(s4.int4_one_group());
    EXPECT_EQ(q4.int8.rows_nv1, 12);
    EXPECT_EQ(q4.int8.rows_nv2, 6);
    ASSERT_EQ(validate_native_plan(q4, s4), nullptr);
    EXPECT_TRUE(rejects(s4, q4, [](native_plan_t &q) { q.int8.rows_nv2 = 7; }));
    native_problem_t whole = s4;
    whole.wei_group_size = whole.K;
    const native_plan_t q1 = heuristic_plan(whole, u, heuristic_params_t {});
    EXPECT_TRUE(whole.int4_one_group());
    EXPECT_EQ(q1.int8.rows_nv1, 12);
    EXPECT_EQ(q1.int8.rows_nv2, 12);
    ASSERT_EQ(validate_native_plan(q1, whole), nullptr);
    EXPECT_TRUE(
            rejects(whole, q1, [](native_plan_t &q) { q.int8.rows_nv2 = 13; }));
    const char *why = validate_native_plan(q1, s4);
    ASSERT_NE(why, nullptr);
    EXPECT_EQ(std::string(why).rfind("no INT4 kernel for the rows per call", 0),
            0u)
            << why;
    // A group of 0 is one group over K, as the layout query takes it.
    native_problem_t zero = s4;
    zero.wei_group_size = 0;
    EXPECT_TRUE(zero.int4_one_group());
    EXPECT_EQ(zero.route(), native_route_t::s4_one_group);
    EXPECT_EQ(s4.route(), native_route_t::s4_group);
    EXPECT_EQ(gp.route(), native_route_t::s8_group);
    const native_plan_t q0 = heuristic_plan(zero, u, heuristic_params_t {});
    EXPECT_EQ(q0.int8.rows_nv2, 12);
    EXPECT_EQ(validate_native_plan(q0, zero), nullptr);
}

TEST(NativeConfigOverride, FiltersAndFirstMatch) {
    const auto src = make_native_override_source(
            "m=1-16,n=4096,k=4096:nr=16,threads_cap=32;dtype=s8:int8_mr=8;"
            "m=1024-:schedule=row_groups,col_groups=8,row_unit=24");
    ASSERT_NE(src, nullptr);
    const native_config_entry_t *e = src->lookup(problem(8, 4096, 4096));
    ASSERT_NE(e, nullptr);
    EXPECT_EQ(format_native_config(e->config), "nr=16,threads_cap=32");
    EXPECT_NE(e->label.find("ZENDNNL_MATMUL_NATIVE_CONFIG clause 1 "),
            std::string::npos)
            << e->label;
    EXPECT_EQ(config_of(src.get(), problem(17, 4096, 4096)), "<none>");
    // The first clause whose filters hold wins.
    EXPECT_EQ(config_of(src.get(), problem(8, 4096, 4096, false)),
            "nr=16,threads_cap=32");
    EXPECT_EQ(
            config_of(src.get(), problem(64, 4096, 4096, false)), "int8_mr=8");
    EXPECT_EQ(config_of(src.get(), problem(2048, 1024, 1024)),
            "col_groups=8,schedule=row_groups,row_unit=24");
    const auto all = make_native_override_source("nr=16,mb=24");
    EXPECT_EQ(
            config_of(all.get(), problem(1, 32, 16, false, 1)), "nr=16,mb=24");
}

TEST(NativeConfigOverride, EveryFilter) {
    const auto holds = [](const char *filters, const native_problem_t &p) {
        const auto src
                = make_native_override_source(std::string(filters) + ":nr=16");
        EXPECT_NE(src, nullptr) << filters;
        return src != nullptr && src->lookup(p) != nullptr;
    };
    const native_problem_t p = problem(5, 4096, 2048, true, 24);
    EXPECT_TRUE(holds("m=5", p));
    EXPECT_FALSE(holds("m=6", p));
    EXPECT_TRUE(holds("m=3-5", p));
    EXPECT_FALSE(holds("m=6-9", p));
    EXPECT_TRUE(holds("m=5-", p));
    EXPECT_FALSE(holds("m=6-", p));
    EXPECT_TRUE(holds("n=4096,k=2048,threads=24,pack_nr=32", p));
    EXPECT_FALSE(holds("n=4095", p));
    EXPECT_FALSE(holds("k=2049-", p));
    EXPECT_FALSE(holds("threads=25-", p));
    EXPECT_FALSE(holds("pack_nr=64", p));
    EXPECT_TRUE(holds("dtype=bf16/s8", p));
    EXPECT_FALSE(holds("dtype=s8", p));
    EXPECT_TRUE(holds("src=bf16", p));
    EXPECT_FALSE(holds("src=u8/s8/f32", p));
    EXPECT_TRUE(holds("dst=bf16", p));
    EXPECT_FALSE(holds("dst=f32/f16/u8/s8/s32", p));
    EXPECT_TRUE(holds("epilogue=store", p));
    EXPECT_FALSE(holds("epilogue=bias/postops/gated", p));
    EXPECT_TRUE(holds("trans_a=0,dynamic=false,has_bias=off", p));
    EXPECT_FALSE(holds("trans_a=1", p));
    native_problem_t q = problem(5, 4096, 2048, false, 24);
    q.src_dt = data_type_t::f32;
    q.dst_dt = data_type_t::f32;
    q.dynamic_quant = true;
    q.trans_a = true;
    q.has_bias = true;
    q.epilogue = native_epilogue_class_t::gated;
    EXPECT_TRUE(
            holds("dtype=s8,src=f32,dst=f32,dynamic=1,trans_a=on,"
                  "has_bias=true,epilogue=gated",
                    q));
    EXPECT_FALSE(holds("dynamic=0", q));
    EXPECT_FALSE(holds("has_bias=0", q));
    EXPECT_TRUE(holds(" M = 1-16 , DTYPE = S8 , Epilogue = Gated ", q));
    // The group size of an s4 weight; 0 for the others.
    const native_problem_t g = int4_problem(5, 4096, 2048, 128);
    EXPECT_TRUE(holds("dtype=s4,group=128,src=bf16,dynamic=1", g));
    EXPECT_TRUE(holds("group=64-256", g));
    EXPECT_FALSE(holds("group=32", g));
    EXPECT_FALSE(holds("dtype=s8", g));
    EXPECT_TRUE(holds("dtype=s8/s4", g));
    EXPECT_TRUE(holds("group=0", p));
    EXPECT_FALSE(holds("group=1-", q));
    // The INT8 scheme: per_channel for a float call and an s8 call of
    // per-channel scales, per_group for an s8 call of scales in groups of K.
    EXPECT_TRUE(holds("int8_scheme=per_channel", p));
    EXPECT_TRUE(holds("dtype=s8,int8_scheme=per_channel", q));
    EXPECT_FALSE(holds("int8_scheme=per_group", q));
    native_problem_t grouped = q;
    grouped.int8_scheme = native_int8_scheme_t::per_group;
    EXPECT_TRUE(holds("dtype=s8,int8_scheme=per_group", grouped));
    EXPECT_FALSE(holds("int8_scheme=per_channel", grouped));
    EXPECT_TRUE(holds("INT8_SCHEME = Per_Channel/Per_Group", grouped));
    // A GGML weight matches its format's name, not its storage type's.
    native_problem_t q4 = int4_problem(5, 4096, 2048, 32);
    q4.ggml = native_ggml_t::q4_0;
    EXPECT_TRUE(holds("dtype=q4_0,group=32", q4));
    EXPECT_FALSE(holds("dtype=s4", q4));
    EXPECT_FALSE(holds("dtype=q4_k/q8_0", q4));
    EXPECT_TRUE(holds("dtype=s4/q4_0", q4));
    EXPECT_FALSE(holds("dtype=q4_0", int4_problem(5, 4096, 2048, 32)));
    q4.ggml = native_ggml_t::q4_k;
    EXPECT_TRUE(holds("DTYPE = Q4_K", q4));
    EXPECT_FALSE(holds("dtype=q4_0", q4));
    native_problem_t q8 = grouped;
    q8.ggml = native_ggml_t::q8_0;
    EXPECT_TRUE(holds("dtype=q8_0,int8_scheme=per_group", q8));
    EXPECT_FALSE(holds("dtype=s8", q8));
    EXPECT_FALSE(holds("dtype=q8_0", grouped));
}

TEST(NativeConfigOverride, EmptySettingsExemptLaterClauses) {
    const auto src = make_native_override_source("m=1-16:;nr=16");
    ASSERT_NE(src, nullptr);
    const native_config_entry_t *e = src->lookup(problem(8, 4096, 4096));
    ASSERT_NE(e, nullptr);
    EXPECT_TRUE(e->config.empty());
    EXPECT_NE(e->label.find("clause 1 "), std::string::npos) << e->label;
    EXPECT_EQ(config_of(src.get(), problem(64, 4096, 4096)), "nr=16");
}

TEST(NativeConfigOverride, DropsBadClausesWithOneWarningEach) {
    std::unique_ptr<native_config_source_t> src;
    EXPECT_EQ(warnings_of([&] {
        src = make_native_override_source("m=1-16:nr=24;nr=16");
    }),
            shown(1));
    ASSERT_NE(src, nullptr);
    const native_config_entry_t *e = src->lookup(problem(8, 4096, 4096));
    ASSERT_NE(e, nullptr);
    EXPECT_EQ(format_native_config(e->config), "nr=16");
    EXPECT_NE(e->label.find("clause 2 "), std::string::npos) << e->label;
    for (const char *bad : {"q=1:nr=16", "m=a:nr=16", "m=5-2:nr=16",
                 "m=-5:nr=16", "m=:nr=16", "dtype=f64:nr=16",
                 "dtype=bf16/:nr=16", "trans_a=maybe:nr=16", ":nr=16",
                 "m=1,m=2:nr=16", "m=1,,n=2:nr=16", "m=1:nr=16:mb=8",
                 "nr=16,foo=1", "m=1-16", "m=1:schedule=slice,col_groups=4"}) {
        EXPECT_EQ(warnings_of([&] {
            EXPECT_EQ(make_native_override_source(bad), nullptr) << bad;
        }),
                shown(1))
                << bad;
    }
    EXPECT_EQ(make_native_override_source(""), nullptr);
    EXPECT_EQ(warnings_of([] {
        EXPECT_EQ(make_native_override_source(" ; ;"), nullptr);
    }),
            0);
}

TEST(NativeConfigOverride, ReadsAtMost64Clauses) {
    std::string text;
    for (int i = 1; i <= 70; ++i)
        text += "m=" + std::to_string(i) + ":nr=16;";
    std::unique_ptr<native_config_source_t> src;
    EXPECT_EQ(warnings_of([&] { src = make_native_override_source(text); }),
            shown(1));
    ASSERT_NE(src, nullptr);
    const native_config_entry_t *e = src->lookup(problem(64, 4096, 4096));
    ASSERT_NE(e, nullptr);
    EXPECT_NE(e->label.find("clause 64 "), std::string::npos) << e->label;
    EXPECT_EQ(src->lookup(problem(65, 4096, 4096)), nullptr);
}

TEST(NativeConfigTuningFile, FormatAndVersion) {
    const std::string entries
            = R"("entries": [{"id": "all", "config": {"nr": 16}}])";
    native_tuning_sources_t s = load(tuning(entries));
    ASSERT_NE(s.table, nullptr);
    EXPECT_EQ(s.rules, nullptr);
    EXPECT_EQ(config_of(s.table.get(), problem(8, 4096, 4096)), "nr=16");
    for (const std::string &bad :
            {std::string("{\"version\": 2, ") + entries + "}",
                    std::string("{\"format\": \"other\", \"version\": 1, ")
                            + entries + "}",
                    std::string("{\"format\": "
                                "\"zendnnl-native-brgemm-tuning\", "
                                "\"version\": 4, ")
                            + entries + "}",
                    std::string("{\"format\": "
                                "\"zendnnl-native-brgemm-tuning\", "
                                "\"version\": 1, ")
                            + entries + "}",
                    std::string("{\"format\": "
                                "\"zendnnl-native-brgemm-tuning\", "
                                "\"version\": 0, ")
                            + entries + "}",
                    std::string("{\"format\": "
                                "\"zendnnl-native-brgemm-tuning\", "
                                "\"version\": 2.0, ")
                            + entries + "}",
                    std::string("{\"format\": "
                                "\"zendnnl-native-brgemm-tuning\", "
                                "\"version\": \"1\", ")
                            + entries + "}",
                    std::string("{\"format\": "
                                "\"zendnnl-native-brgemm-tuning\", "
                                "\"version\": 1.0, ")
                            + entries + "}",
                    std::string("{\"format\": "
                                "\"zendnnl-native-brgemm-tuning\", ")
                            + entries + "}",
                    std::string("{"), std::string("[]"), std::string(""),
                    std::string("{\"format\": "
                                "\"zendnnl-native-brgemm-tuning\", "
                                "\"version\": 2, // comment\n}")}) {
        EXPECT_EQ(warnings_of([&] {
            s = load(bad);
            EXPECT_EQ(s.table, nullptr) << bad;
            EXPECT_EQ(s.rules, nullptr) << bad;
        }),
                shown(1))
                << bad;
    }
    // An unknown top-level key is ignored with one warning; meta is free-form.
    EXPECT_EQ(warnings_of([&] {
        s = load(tuning(R"("extra": [1], "meta": {"tool": "x", "n": [1, 2]}, )"
                + entries));
    }),
            shown(1));
    EXPECT_NE(s.table, nullptr);
}

namespace {

/// A version 2 file with the given hardware block and an entry for every
/// problem.
std::string tuning_with_hardware(const std::string &hardware) {
    return tuning(R"("hardware": )" + hardware
            + R"(, "entries": [{"config": {"nr": 16}}])");
}

bool hardware_applies(const std::string &hardware, const native_hw_t &hw) {
    return load(tuning_with_hardware(hardware), hw).table != nullptr;
}

} // namespace

TEST(NativeConfigTuningFile, HardwareMatch) {
    const native_hw_t hw = test_hw();
    EXPECT_TRUE(hardware_applies("{}", hw));
    EXPECT_TRUE(
            hardware_applies(R"({"isa": ["avx512bf16", "avx512vnni"]})", hw));
    EXPECT_FALSE(hardware_applies(R"({"isa": ["avx512bf16", "amx"]})", hw));
    native_hw_t no_vnni = hw;
    no_vnni.uarch.avx512vnni = false;
    EXPECT_FALSE(hardware_applies(R"({"isa": ["avx512vnni"]})", no_vnni));
    // A file for FP16 machines.
    EXPECT_FALSE(hardware_applies(R"({"isa": ["avx512fp16"]})", hw));
    native_hw_t fp16 = hw;
    fp16.uarch.avx512fp16 = true;
    EXPECT_TRUE(hardware_applies(
            R"({"isa": ["avx512f", "avx512vnni", "avx512fp16"]})", fp16));
    EXPECT_TRUE(
            hardware_applies(R"({"l1d_kib": 48, "l2_kib": 1024, "l3_kib": 32768,
                           "l3_threads": 16, "smt": 2, "cores": 128})",
                    hw));
    EXPECT_FALSE(hardware_applies(R"({"l2_kib": 2048})", hw));
    EXPECT_TRUE(
            hardware_applies(R"({"l2_kib": {"min": 512, "max": 2048}})", hw));
    EXPECT_FALSE(hardware_applies(R"({"l2_kib": {"min": 2048}})", hw));
    EXPECT_TRUE(hardware_applies(R"({"cores": {"min": 64}})", hw));
    EXPECT_FALSE(hardware_applies(R"({"cores": {"max": 64}})", hw));
    EXPECT_FALSE(hardware_applies(R"({"l3_threads": 8})", hw));
    EXPECT_FALSE(hardware_applies(R"({"cores": {"least": 64}})", hw));
    EXPECT_FALSE(hardware_applies(R"({"cores": "128"})", hw));
    EXPECT_FALSE(hardware_applies(R"({"frequency": 3})", hw));
    EXPECT_FALSE(hardware_applies(R"(["isa"])", hw));
    EXPECT_EQ(warnings_of([&] { hardware_applies(R"({"smt": 1})", hw); }),
            shown(1));
}

namespace {

/// test_hw() with a CPU identity.
native_hw_t identified_hw() {
    native_hw_t hw = test_hw();
    hw.vendor = "TestVendorId";
    hw.family = 26;
    hw.model = 17;
    hw.stepping = 1;
    return hw;
}

/// What f writes to stdout: the warnings, when they are on.
template <typename F>
std::string log_of(F &&f) {
    testing::internal::CaptureStdout();
    f();
    std::cout.flush();
    return testing::internal::GetCapturedStdout();
}

/// Checks that the version 2 file with the given hardware block is ignored
/// on hw with one warning that names what.
void hardware_ignored(const std::string &hardware, const native_hw_t &hw,
        const std::string &what) {
    bool applied = true;
    const std::string out
            = log_of([&] { applied = hardware_applies(hardware, hw); });
    EXPECT_FALSE(applied) << hardware;
    int lines = 0;
    for (size_t at = out.find("native BRGEMM:"); at != std::string::npos;
            at = out.find("native BRGEMM:", at + 1))
        ++lines;
    EXPECT_EQ(lines, shown(1)) << hardware << ": " << out;
    if (shown(1) == 1) {
        EXPECT_NE(out.find(what), std::string::npos) << hardware << ": " << out;
    }
}

} // namespace

TEST(NativeConfigTuningFile, HardwareFields) {
    const native_hw_t hw = identified_hw();
    EXPECT_TRUE(hardware_applies("{}", hw));
    // Each key at this CPU's value, then all of them together.
    const std::pair<const char *, const char *> same[]
            = {{"vendor", R"("TestVendorId")"}, {"family", "26"},
                    {"model", "17"}, {"stepping", "1"},
                    {"isa", R"(["avx512f", "avx512bf16", "avx512vnni"])"},
                    {"l1d_kib", "48"}, {"l2_kib", "1024"}, {"l3_kib", "32768"},
                    {"l3_cores", "8"}, {"smt", "2"}, {"l3_threads", "16"},
                    {"cores", "128"}, {"logical_cpus", "256"}};
    std::string all;
    for (const auto &[key, value] : same) {
        const std::string one = "\"" + std::string(key) + "\": " + value;
        EXPECT_TRUE(hardware_applies("{" + one + "}", hw)) << one;
        all += (all.empty() ? "" : ", ") + one;
    }
    EXPECT_TRUE(hardware_applies("{" + all + "}", hw));
    // Each key at another value: the warning names the key and this CPU's
    // value.
    const std::pair<const char *, const char *> other[] = {
            {"vendor", R"("OtherVendor0")"}, {"family", "25"}, {"model", "16"},
            {"stepping", "2"}, {"l1d_kib", "32"}, {"l2_kib", "2048"},
            {"l3_kib", "131072"}, {"l3_cores", "32"}, {"smt", "1"},
            {"l3_threads", "8"}, {"cores", "256"}, {"logical_cpus", "512"}};
    for (size_t i = 0; i < std::size(other); ++i) {
        const std::string key = other[i].first;
        hardware_ignored("{\"" + key + "\": " + other[i].second + "}", hw,
                "hardware." + key + "=" + other[i].second + " does not hold "
                        + same[i < 4 ? i : i + 1].second);
    }
    // The first key that fails, in the order of the key list.
    hardware_ignored(R"({"smt": 1, "model": 16, "l2_kib": 2048})", hw,
            "hardware.model=16 does not hold 17");
}

// The cores key reads the physical cores of the process's CPU set where it
// holds the default team (thread_guard::max_threads() threads), else the
// machine's: a set of 24 cores holds 24, not 128, also while a call runs a
// team of more threads than the set; a set of one CPU, read from a thread
// bound to it, and a set not read hold the machine's 128.
TEST(NativeConfigTuningFile, CoresReadTheProcessCpuSet) {
    native_hw_t hw = identified_hw();
    const int team = zendnnl::lowoha::thread_guard::max_threads();
    hw.cpuset_cpus = std::max(48, team);
    hw.cpuset_cores = 24;
    hw.cpuset_l3_threads = 16;
    hw.cpuset_smt = 2;
    EXPECT_EQ(native_hw_process_cores(hw, team), 24);
    EXPECT_TRUE(hardware_applies(R"({"cores": 24})", hw));
    hardware_ignored(
            R"({"cores": 128})", hw, "hardware.cores=128 does not hold 24");
    {
        const zendnnl::lowoha::thread_guard call(hw.cpuset_cpus + 1);
        ASSERT_EQ(omp_get_max_threads(), hw.cpuset_cpus + 1);
        EXPECT_TRUE(hardware_applies(R"({"cores": 24})", hw));
    }
    hw.cpuset_cpus = hw.cpuset_cores = 1;
    if (team > 1) { EXPECT_TRUE(hardware_applies(R"({"cores": 128})", hw)); }
    hw.cpuset_cpus = hw.cpuset_cores = 0;
    EXPECT_TRUE(hardware_applies(R"({"cores": 128})", hw));
}

TEST(NativeConfigTuningFile, HardwareListsAndRanges) {
    const native_hw_t hw = identified_hw();
    for (const char *yes : {R"({"model": [16, 17, 81]})",
                 R"({"model": {"min": 17}})", R"({"model": {"max": 17}})",
                 R"({"model": {"min": 0, "max": 31}})",
                 R"({"model": {"min": 17, "max": 17}})",
                 R"({"vendor": ["OtherVendor0", "TestVendorId"]})",
                 R"({"l3_kib": {"min": 32768, "max": 131072},
                     "l3_cores": [8, 32]})",
                 R"({"family": [25, 26], "cores": {"min": 64},
                     "logical_cpus": {"max": 512}})"}) {
        EXPECT_TRUE(hardware_applies(yes, hw)) << yes;
    }
    for (const char *no : {R"({"model": [16, 81]})",
                 R"({"model": {"min": 18}})", R"({"model": {"max": 16}})",
                 R"({"model": {"min": 32, "max": 47}})",
                 R"({"vendor": ["OtherVendor0"]})",
                 R"({"vendor": "testvendorid"})",
                 R"({"l3_kib": {"min": 65536}})",
                 R"({"l3_cores": [16, 32]})"}) {
        EXPECT_FALSE(hardware_applies(no, hw)) << no;
    }
    // The warning shows a short list or range as written.
    hardware_ignored(R"({"model": [16, 81]})", hw,
            "hardware.model=[16,81] does not hold 17");
    hardware_ignored(R"({"model": {"min": 18, "max": 31}})", hw,
            R"(hardware.model={"max":31,"min":18} does not hold 17)");
    hardware_ignored(R"({"vendor": ["OtherVendor0", "OtherVendor1"]})", hw,
            R"(hardware.vendor=["OtherVendor0","OtherVendor1"] does not hold "TestVendorId")");
}

TEST(NativeConfigTuningFile, HardwareIsaSubset) {
    const native_hw_t hw = identified_hw();
    for (const char *yes : {R"({"isa": []})", R"({"isa": "avx512vnni"})",
                 R"({"isa": ["avx512bf16", "avx512vnni"]})",
                 R"({"isa": ["avx512vnni", "avx512f", "avx512bf16"]})"}) {
        EXPECT_TRUE(hardware_applies(yes, hw)) << yes;
    }
    native_hw_t no_vnni = hw;
    no_vnni.uarch.avx512vnni = false;
    EXPECT_TRUE(
            hardware_applies(R"({"isa": ["avx512f", "avx512bf16"]})", no_vnni));
    hardware_ignored(R"({"isa": ["avx512bf16", "avx512vnni"]})", no_vnni,
            "hardware.isa lists \"avx512vnni\", which this CPU lacks");
    hardware_ignored(R"({"isa": "avx512vnni"})", no_vnni, "avx512vnni");
}

TEST(NativeConfigTuningFile, HardwareOneFileForAFamily) {
    // Two machines of one family that differ in model, L3 size, L3 domain
    // and core count.
    native_hw_t a = identified_hw();
    a.model = 2;
    a.smt = 1;
    a.logical_cpus = a.physical_cores = 256;
    a.l3_domain_threads = 8;
    native_hw_t b = a;
    b.model = 81;
    b.uarch.l3_domain_bytes = 128 << 20;
    b.logical_cpus = b.physical_cores = 512;
    b.l3_domain_threads = 32;
    const std::string common = R"("vendor": "TestVendorId", "family": 26,
            "isa": ["avx512bf16", "avx512vnni"], "l1d_kib": 48, "l2_kib": 1024)";
    const std::string both = "{" + common
            + R"(, "model": [2, 81], "l3_kib": {"min": 32768, "max": 131072},
                 "l3_cores": {"min": 8, "max": 32}})";
    const std::string for_a
            = "{" + common + R"(, "model": 2, "l3_kib": 32768, "l3_cores": 8})";
    const std::string for_b = "{" + common
            + R"(, "model": 81, "l3_kib": 131072, "l3_cores": 32})";
    EXPECT_TRUE(hardware_applies(both, a));
    EXPECT_TRUE(hardware_applies(both, b));
    EXPECT_TRUE(hardware_applies(for_a, a));
    hardware_ignored(for_a, b, "hardware.model=2 does not hold 81");
    EXPECT_TRUE(hardware_applies(for_b, b));
    hardware_ignored(for_b, a, "hardware.model=81 does not hold 2");
    // The same part with SMT on, or with fewer cores, keeps the file made
    // for a.
    native_hw_t smt_on = a;
    smt_on.smt = 2;
    smt_on.logical_cpus = 512;
    smt_on.l3_domain_threads = 16;
    native_hw_t fewer = a;
    fewer.logical_cpus = fewer.physical_cores = 128;
    EXPECT_TRUE(hardware_applies(for_a, smt_on));
    EXPECT_TRUE(hardware_applies(for_a, fewer));
}

TEST(NativeConfigTuningFile, HardwareFieldsTheCpuDoesNotReport) {
    const native_hw_t hw = identified_hw();
    const struct {
        const char *block;
        void (*forget)(native_hw_t &);
    } cases[] = {
            {R"({"vendor": "TestVendorId"})",
                    [](native_hw_t &h) { h.vendor.clear(); }},
            {R"({"family": {"min": 0}})",
                    [](native_hw_t &h) { h.family = -1; }},
            {R"({"model": {"min": 0}})", [](native_hw_t &h) { h.model = -1; }},
            {R"({"stepping": [0, 1, 2]})",
                    [](native_hw_t &h) { h.stepping = -1; }},
            {R"({"smt": {"max": 2}})", [](native_hw_t &h) { h.smt = 0; }},
            {R"({"l3_threads": {"min": 0}})",
                    [](native_hw_t &h) { h.l3_domain_threads = 0; }},
            {R"({"cores": {"max": 1024}})",
                    [](native_hw_t &h) { h.physical_cores = 0; }},
            {R"({"logical_cpus": {"min": 0}})",
                    [](native_hw_t &h) { h.logical_cpus = 0; }},
            {R"({"l1d_kib": {"min": 0}})",
                    [](native_hw_t &h) { h.uarch.l1d_detected = false; }},
            {R"({"l2_kib": {"min": 0}})",
                    [](native_hw_t &h) { h.uarch.l2_detected = false; }},
            {R"({"l3_kib": [32768]})",
                    [](native_hw_t &h) { h.uarch.l3_detected = false; }},
            {R"({"l3_cores": {"min": 0}})",
                    [](native_hw_t &h) {
        h.l3_domain_threads = 0;
        h.uarch.family_l3_cores = 0;
    }},
    };
    for (const auto &c : cases) {
        native_hw_t forgot = hw;
        c.forget(forgot);
        EXPECT_TRUE(hardware_applies(c.block, hw)) << c.block;
        hardware_ignored(c.block, forgot, "this CPU does not report it");
        // A file that does not ask for the field still applies.
        EXPECT_TRUE(hardware_applies(R"({"isa": "avx512f"})", forgot))
                << c.block;
    }
    // Without the L3 topology the plan's domain, and l3_cores, is
    // family_l3_cores.
    native_hw_t no_topology = hw;
    no_topology.l3_domain_threads = 0;
    no_topology.uarch.family_l3_cores = 4;
    EXPECT_TRUE(hardware_applies(R"({"l3_cores": 4})", no_topology));
    EXPECT_FALSE(hardware_applies(R"({"l3_cores": 8})", no_topology));
}

TEST(NativeConfigTuningFile, HardwareUnusableFiles) {
    const native_hw_t hw = identified_hw();
    const std::pair<const char *, const char *> bad[] = {
            {R"({"signature": "v1;isa=none"})",
                    "unknown hardware key 'signature'"},
            {R"({"frequency": 3})", "unknown hardware key 'frequency'"},
            {R"({"Family": 26})", "unknown hardware key 'Family'"},
            {R"({"family": 25, "sockets": 2})",
                    "unknown hardware key 'sockets'"},
            {R"({"model": {"min": 5, "max": 2}})", "hardware.model has a bad"},
            {R"({"model": {}})", "hardware.model has a bad"},
            {R"({"model": {"min": 1.5}})", "hardware.model has a bad"},
            {R"({"model": {"lo": 1}})", "hardware.model has a bad"},
            {R"({"model": {"min": 1, "max": 20, "step": 1}})",
                    "hardware.model has a bad"},
            {R"({"model": []})", "hardware.model has a bad"},
            {R"({"model": [1, "17"]})", "hardware.model has a bad"},
            {R"({"model": "17"})", "hardware.model has a bad"},
            {R"({"model": 17.0})", "hardware.model has a bad"},
            {R"({"model": true})", "hardware.model has a bad"},
            {R"({"model": null})", "hardware.model has a bad"},
            {R"({"l3_kib": [[32768]]})", "hardware.l3_kib has a bad"},
            {R"({"vendor": 5})", "hardware.vendor has a bad"},
            {R"({"vendor": []})", "hardware.vendor has a bad"},
            {R"({"vendor": ["TestVendorId", 1]})", "hardware.vendor has a bad"},
            {R"({"isa": ["avx512f", 3]})", "hardware.isa has a bad"},
            {R"({"isa": {"avx512f": true}})", "hardware.isa has a bad"},
            {R"({"isa": ["avx512bf16", "amx"]})",
                    "hardware.isa names \"amx\", which this build does not "
                    "know"},
            {R"(["family"])", "hardware is not an object"},
            {R"(26)", "hardware is not an object"},
    };
    for (const auto &[block, what] : bad)
        hardware_ignored(block, hw, what);
}

// This CPU's value of every hardware key, as the schema dump prints it: the
// block applies here, and each key at another value does not.
TEST(NativeConfigTuningFile, HardwareBlockOfThisCpu) {
    const native_hw_t &hw = native_hw();
    const json m = json::parse(native_brgemm_test::hw_match_text(hw));
    EXPECT_TRUE(hardware_applies(m.dump(), hw));
    for (auto it = m.begin(); it != m.end(); ++it) {
        if (it.key() == "isa") continue;
        json other = m;
        if (it.key() == "vendor")
            other["vendor"] = "OtherVendor0";
        else
            other[it.key()] = it->get<int64_t>() + 1;
        EXPECT_FALSE(hardware_applies(other.dump(), hw)) << it.key();
    }
    EXPECT_EQ(m.contains("vendor"), !hw.vendor.empty());
    if (!hw.vendor.empty()) { EXPECT_EQ(hw.vendor.size(), 12u); }
    EXPECT_GE(hw.family, 0);
    EXPECT_GE(hw.model, 0);
    EXPECT_GE(hw.stepping, 0);
    EXPECT_EQ(m.at("l2_kib"), hw.uarch.l2_bytes / 1024);
    EXPECT_EQ(m.at("l3_cores"), native_hw_domain_cores(hw));
    // Every key the block gives is a hardware key of the loader, in its
    // order.
    const nlohmann::ordered_json ordered = nlohmann::ordered_json::parse(
            native_brgemm_test::hw_match_text(hw));
    size_t at = 0;
    for (auto it = ordered.begin(); it != ordered.end(); ++it) {
        while (at < std::size(kNativeHardwareKeys)
                && it.key() != kNativeHardwareKeys[at])
            ++at;
        EXPECT_LT(at, std::size(kNativeHardwareKeys)) << it.key();
    }
}

// The keys of an M = 1 call in a tuning file: a value outside a key's
// range or of another type drops its entry, as for every key; legal values
// reach the plan of an M = 1 call.
TEST(NativeConfigTuningFile, TakesTheKeysOfOneRowCalls) {
    const char *bad[]
            = {R"({"config": {"gemv": 2}})", R"({"config": {"gemv": "auto"}})",
                    R"({"config": {"gemv_blocks": 0}})",
                    R"({"config": {"gemv_blocks": 5}})",
                    R"({"config": {"gemv_one_thread_pct": -1}})",
                    R"({"config": {"gemv_one_thread_pct": 1001}})",
                    R"({"config": {"gemv_one_thread_pct": 25.5}})"};
    std::string list;
    for (const char *e : bad)
        list += std::string(e) + ", ";
    list += R"({"id": "good", "match": {"m": {"max": 1}}, "config":
            {"gemv": false, "gemv_blocks": 3, "gemv_one_thread_pct": 1000}})";
    native_tuning_sources_t s;
    EXPECT_EQ(warnings_of(
                      [&] { s = load(tuning("\"entries\": [" + list + "]")); }),
            shown(7));
    ASSERT_NE(s.table, nullptr);
    const native_config_entry_t *e = s.table->lookup(problem(1, 4096, 4096));
    ASSERT_NE(e, nullptr);
    EXPECT_EQ(format_native_config(e->config),
            "gemv=0,gemv_blocks=3,gemv_one_thread_pct=1000");
    EXPECT_EQ(s.table->lookup(problem(2, 4096, 4096)), nullptr);
    const native_plan_t q = heuristic_plan(problem(1, 4096, 4096),
            native_plan_uarch(test_hw()),
            apply_native_config(heuristic_params_t {}, e->config));
    EXPECT_FALSE(q.gemv);
    EXPECT_EQ(q.gemv_one_thread_pct, 1000);
    const native_plan_t on = heuristic_plan(problem(1, 4096, 4096),
            native_plan_uarch(test_hw()),
            apply_native_config({}, config("gemv_blocks=3")));
    EXPECT_TRUE(on.gemv);
    EXPECT_EQ(on.gemv_blocks, 3);
}

TEST(NativeConfigTuningFile, DropsBadEntriesWithCappedWarnings) {
    const char *bad[] = {R"({"match": {"q": 1}, "config": {"nr": 16}})",
            R"({"config": {"foo": 1}})", R"({"match": {"n": "4096"}})",
            R"({"match": {"trans_a": 1}})", R"({"config": {"nr": 16.0}})",
            R"({"config": {"row_split": 1}})",
            R"({"config": {"int8_cw": "64/16"}})",
            R"({"config": {"schedule": 3}})",
            R"({"config": {"schedule": "slice,nr=16"}})",
            R"({"config": {"nr": 24}})",
            R"({"config": {"schedule": "slice", "col_groups": 4}})", R"(17)",
            R"({"weight": 1})", R"({"id": 5})", R"({"match": [1]})",
            R"({"config": []})", R"({"match": {"n": []}})",
            R"({"match": {"m": {"min": 5, "max": 2}}})",
            R"({"match": {"m": {"lo": 1}}})", R"({"match": {"dtype": "f64"}})"};
    std::string list;
    for (const char *e : bad)
        list += std::string(e) + ", ";
    list += R"({"id": "good", "config": {"nr": 16}})";
    native_tuning_sources_t s;
    EXPECT_EQ(warnings_of(
                      [&] { s = load(tuning("\"entries\": [" + list + "]")); }),
            shown(16 + 1));
    ASSERT_NE(s.table, nullptr);
    const native_config_entry_t *e = s.table->lookup(problem(8, 4096, 4096));
    ASSERT_NE(e, nullptr);
    EXPECT_EQ(format_native_config(e->config), "nr=16");
    const std::string label = e->label;
    EXPECT_NE(label.find("test.json entry 20 (id good)"), std::string::npos)
            << label;
}

TEST(NativeConfigTuningFile, MatchValues) {
    const native_tuning_sources_t s = load(tuning(R"("entries": [
        {"id": "a", "match": {"m": {"min": 1, "max": 16}, "n": [1024, 4096],
                              "dtype": ["bf16"], "trans_a": false},
         "config": {"nr": 16}},
        {"id": "b", "match": {"m": {"min": 17}, "k": 4096, "src": "u8",
                              "dst": ["bf16", "f32"], "epilogue": "store",
                              "has_bias": false, "dynamic": false,
                              "threads": {"max": 64}, "pack_nr": 32},
         "config": {"int8_cw": [16], "direct_store": false}},
        {"id": "c", "match": {"m": {"max": 16}}, "config": {}}])"));
    ASSERT_NE(s.table, nullptr);
    const native_config_source_t *t = s.table.get();
    EXPECT_EQ(config_of(t, problem(16, 4096, 4096)), "nr=16");
    EXPECT_EQ(config_of(t, problem(16, 2048, 4096)), "");
    EXPECT_EQ(config_of(t, problem(17, 4096, 4096)), "<none>");
    EXPECT_EQ(config_of(t, problem(64, 4096, 4096, false, 64)),
            "int8_cw=16,direct_store=0");
    EXPECT_EQ(config_of(t, problem(64, 4096, 4096, false, 65)), "<none>");
    EXPECT_EQ(config_of(t, problem(64, 4096, 2048, false)), "<none>");
}

// An s8 weight's entries can name the INT8 scheme: an entry of per-channel
// scales keys no call of scales in groups of K, and one without the key keys
// both.
TEST(NativeConfigTuningFile, Int8SchemeEntries) {
    const native_tuning_sources_t s = load(tuning(R"("entries": [
        {"id": "a", "match": {"dtype": "s8", "int8_scheme": "per_channel",
                              "n": 4096, "k": 4096},
         "config": {"int8_mr": 2}},
        {"id": "b", "match": {"dtype": "s8", "int8_scheme": ["per_group"],
                              "n": 4096, "k": 4096},
         "config": {"int8_cw": [16]}},
        {"id": "c", "match": {"dtype": "s8", "n": 1024},
         "config": {"nr": 16}}])"));
    ASSERT_NE(s.table, nullptr);
    const native_config_source_t *t = s.table.get();
    native_problem_t channel = problem(8, 4096, 4096, false);
    native_problem_t grouped = channel;
    grouped.int8_scheme = native_int8_scheme_t::per_group;
    EXPECT_EQ(config_of(t, channel), "int8_mr=2");
    EXPECT_EQ(config_of(t, grouped), "int8_cw=16");
    channel.N = grouped.N = 1024;
    EXPECT_EQ(config_of(t, channel), "nr=16");
    EXPECT_EQ(config_of(t, grouped), "nr=16");
    // An entry of a scheme the planner does not name is dropped.
    native_tuning_sources_t d;
    EXPECT_EQ(warnings_of([&] {
        d = load(tuning(R"("entries": [
            {"match": {"int8_scheme": "per_tensor"}, "config": {"nr": 16}},
            {"id": "good", "config": {"mb": 24}}])"));
    }),
            shown(1));
    ASSERT_NE(d.table, nullptr);
    EXPECT_EQ(config_of(d.table.get(), grouped), "mb=24");
}

// An s4 weight's entries name its dtype and group size; those of one dtype
// and an exact n and k are indexed apart from the s8 weight's.
TEST(NativeConfigTuningFile, Int4Entries) {
    const native_tuning_sources_t s = load(tuning(R"("entries": [
        {"id": "a", "match": {"dtype": "s4", "group": 128, "n": 4096,
                              "k": 4096},
         "config": {"int8_mr": 4}},
        {"id": "b", "match": {"dtype": "s8", "n": 4096, "k": 4096},
         "config": {"int8_mr": 2}},
        {"id": "c", "match": {"dtype": ["s4"], "group": {"max": 64}},
         "config": {"int8_cw": [16]}},
        {"id": "d", "match": {"group": 0, "m": {"max": 16}},
         "config": {"nr": 16}}])"));
    ASSERT_NE(s.table, nullptr);
    const native_config_source_t *t = s.table.get();
    EXPECT_EQ(config_of(t, int4_problem(8, 4096, 4096, 128)), "int8_mr=4");
    EXPECT_EQ(config_of(t, int4_problem(8, 4096, 4096, 32)), "int8_cw=16");
    EXPECT_EQ(config_of(t, int4_problem(8, 4096, 4096, 256)), "<none>");
    EXPECT_EQ(config_of(t, int4_problem(8, 1024, 4096, 64)), "int8_cw=16");
    EXPECT_EQ(config_of(t, problem(8, 4096, 4096, false)), "int8_mr=2");
    EXPECT_EQ(config_of(t, problem(8, 1024, 4096, false)), "nr=16");
    EXPECT_EQ(config_of(t, problem(8, 1024, 4096)), "nr=16");
    // An entry of a dtype the planner does not name is dropped.
    native_tuning_sources_t d;
    EXPECT_EQ(warnings_of([&] {
        d = load(tuning(R"("entries": [
            {"match": {"dtype": "u4"}, "config": {"nr": 16}},
            {"id": "good", "config": {"mb": 24}}])"));
    }),
            shown(1));
    ASSERT_NE(d.table, nullptr);
    EXPECT_EQ(config_of(d.table.get(), int4_problem(8, 4096, 4096, 128)),
            "mb=24");
}

// A GGML weight's entries name its format: an entry of its storage type takes
// none of its calls, and an entry of the format none of the storage type's.
TEST(NativeConfigTuningFile, GgmlEntries) {
    const native_tuning_sources_t s = load(tuning(R"("entries": [
        {"id": "a", "match": {"dtype": "q4_0", "n": 4096, "k": 4096},
         "config": {"q4_0_l1_pct": 60}},
        {"id": "b", "match": {"dtype": "s4", "n": 4096, "k": 4096},
         "config": {"int8_mr": 4}},
        {"id": "c", "match": {"dtype": ["q4_k", "q8_0"]},
         "config": {"int8_cw": [16]}}])"));
    ASSERT_NE(s.table, nullptr);
    const native_config_source_t *t = s.table.get();
    native_problem_t q4_0 = int4_problem(8, 4096, 4096, 32);
    q4_0.ggml = native_ggml_t::q4_0;
    native_problem_t q4_k = q4_0;
    q4_k.ggml = native_ggml_t::q4_k;
    native_problem_t q8_0 = problem(8, 4096, 4096, false);
    q8_0.int8_scheme = native_int8_scheme_t::per_group;
    q8_0.ggml = native_ggml_t::q8_0;
    EXPECT_EQ(config_of(t, q4_0), "q4_0_l1_pct=60");
    EXPECT_EQ(config_of(t, int4_problem(8, 4096, 4096, 32)), "int8_mr=4");
    EXPECT_EQ(config_of(t, q4_k), "int8_cw=16");
    EXPECT_EQ(config_of(t, q8_0), "int8_cw=16");
    EXPECT_EQ(config_of(t, problem(8, 4096, 4096, false)), "<none>");
}

// The dtype key names every format: an entry of a format's name and an
// exact n and k (indexed by them) keys a weight of that format and of no
// other.
TEST(NativeConfigTuningFile, DtypeKeysEveryFormat) {
    const auto mb = [](const native_format_desc_t &f) {
        return 8 * (1 + static_cast<int>(f.id));
    };
    std::string entries;
    for (const native_format_desc_t &f : kNativeFormats)
        entries += std::string(entries.empty() ? "" : ", ") + R"({"id": ")"
                + f.name + R"(", "match": {"dtype": ")" + f.name
                + R"(", "n": 4096, "k": 4096}, "config": {"mb": )"
                + std::to_string(mb(f)) + "}}";
    const native_tuning_sources_t s
            = load(tuning("\"entries\": [" + entries + "]"));
    ASSERT_NE(s.table, nullptr);
    for (const native_format_desc_t &f : kNativeFormats) {
        native_problem_t p = problem(8, 4096, 4096);
        p.wei_dt = f.wei_dt;
        EXPECT_EQ(config_of(s.table.get(), p), "mb=" + std::to_string(mb(f)))
                << f.name;
    }
}

TEST(NativeConfigTuningFile, RuleKeys) {
    const native_tuning_sources_t s = load(tuning(R"("entries": [
        {"id": "small", "match": {"m": {"max": 64}},
         "config": {"blocks": 0, "l1_pass": 0, "l1_pct": 75}},
        {"id": "other", "config": {"makespan": 0}}])"));
    ASSERT_NE(s.table, nullptr);
    EXPECT_EQ(config_of(s.table.get(), problem(8, 4096, 4096)),
            "l1_pass=0,l1_pct=75,blocks=0");
    EXPECT_EQ(config_of(s.table.get(), problem(65, 4096, 4096)), "makespan=0");
    // Value names are lower case, and a switch is a number.
    for (const char *bad : {R"({"config": {"schedule": "SLICE"}})",
                 R"({"config": {"schedule": "slice "}})",
                 R"({"config": {"l1_pass": true}})"}) {
        native_tuning_sources_t d;
        EXPECT_EQ(warnings_of([&] {
            d = load(tuning(std::string("\"entries\": [") + bad + "]"));
        }),
                shown(1))
                << bad;
        EXPECT_EQ(d.table, nullptr) << bad;
    }
}

TEST(NativeConfigTuningFile, IndexKeepsFileOrder) {
    const std::string wide
            = R"({"id": "wide", "match": {"m": {"max": 16}}, "config": {"nr": 16}})";
    const std::string exact = R"({"id": "exact", "match": {"dtype": "bf16",
            "n": 4096, "k": 4096}, "config": {"nr": 32}})";
    const std::string other = R"({"id": "other", "match": {"dtype": "bf16",
            "n": 1024, "k": 4096}, "config": {"mb": 24}})";
    const native_tuning_sources_t a = load(tuning(
            "\"entries\": [" + wide + ", " + exact + ", " + other + "]"));
    ASSERT_NE(a.table, nullptr);
    EXPECT_EQ(config_of(a.table.get(), problem(8, 4096, 4096)), "nr=16");
    EXPECT_EQ(config_of(a.table.get(), problem(64, 4096, 4096)), "nr=32");
    EXPECT_EQ(config_of(a.table.get(), problem(64, 1024, 4096)), "mb=24");
    EXPECT_EQ(
            config_of(a.table.get(), problem(64, 4096, 4096, false)), "<none>");
    EXPECT_EQ(config_of(a.table.get(), problem(8, 4096, 4096, false)), "nr=16");
    const native_tuning_sources_t b = load(tuning(
            "\"entries\": [" + exact + ", " + wide + ", " + other + "]"));
    ASSERT_NE(b.table, nullptr);
    EXPECT_EQ(config_of(b.table.get(), problem(8, 4096, 4096)), "nr=32");
    EXPECT_EQ(config_of(b.table.get(), problem(8, 1024, 4096)), "nr=16");
}

// Entries of one name of the dtype key and an exact n and k, of every name
// the key takes (the GGML formats' among them), between entries of any
// dtype, of two names and of a range of n, before and after them: each call
// takes the first entry in file order whose filters hold, as a scan of the
// entries in order finds it.
TEST(NativeConfigTuningFile, IndexTakesTheFirstMatchOfEveryDtype) {
    struct entry_t {
        std::vector<std::string> dtypes; ///< empty: any
        int n; ///< 0: any; < 0: n from -n to -2n
        int k; ///< 0: any
        int m_max; ///< 0: any
    };
    const std::vector<std::string> names(
            kNativeDtypeNames.begin(), kNativeDtypeNames.end());
    std::vector<entry_t> entries = {{{}, 0, 0, 1}};
    for (const std::string &d : names)
        entries.push_back({{d}, 4096, 4096, 0});
    entries.push_back({{}, 1024, 0, 0});
    for (const std::string &d : names) {
        entries.push_back({{d}, 1024, 4096, 0});
        entries.push_back({{d}, 4096, 1024, 16});
        entries.push_back({{d}, -2048, 1024, 0});
        entries.push_back({{d}, 4096, 1024, 0});
    }
    entries.push_back({{names.front(), names.back()}, 11008, 4096, 0});
    entries.push_back({{}, 0, 0, 64});
    for (const std::string &d : names) {
        entries.push_back({{d}, 11008, 4096, 0});
        entries.push_back({{d}, 4096, 4096, 0});
    }
    entries.push_back({{}, 0, 0, 0});
    entries.push_back({{names.back()}, 2048, 4096, 0});
    json list = json::array();
    for (size_t i = 0; i < entries.size(); ++i) {
        const entry_t &e = entries[i];
        json match = json::object();
        if (e.dtypes.size() == 1) match["dtype"] = e.dtypes[0];
        if (e.dtypes.size() > 1) match["dtype"] = e.dtypes;
        if (e.n > 0) match["n"] = e.n;
        if (e.n < 0) match["n"] = {{"min", -e.n}, {"max", -2 * e.n}};
        if (e.k > 0) match["k"] = e.k;
        if (e.m_max > 0) match["m"] = {{"max", e.m_max}};
        list.push_back({{"id", "e" + std::to_string(i)}, {"match", match},
                {"config", json::object()}});
    }
    const native_tuning_sources_t s
            = load(tuning("\"entries\": " + list.dump()));
    ASSERT_NE(s.table, nullptr);
    const auto holds = [](const entry_t &e, const std::string &dtype, int M,
                               int N, int K) {
        return (e.dtypes.empty()
                       || std::find(e.dtypes.begin(), e.dtypes.end(), dtype)
                               != e.dtypes.end())
                && (e.n == 0 || e.n == N
                        || (e.n < 0 && N >= -e.n && N <= -2 * e.n))
                && (e.k == 0 || e.k == K) && (e.m_max == 0 || M <= e.m_max);
    };
    std::vector<int> exact_picks(names.size(), 0);
    for (size_t d = 0; d < names.size(); ++d) {
        native_problem_t p = problem(1, 1, 1, false);
        if (d < std::size(kNativeDtypeFormats)) {
            p.wei_dt = native_format(kNativeDtypeFormats[d]).wei_dt;
        } else {
            const native_ggml_desc_t &g
                    = kNativeGgmlFormats[d - std::size(kNativeDtypeFormats)];
            p.wei_dt = native_format(g.storage).wei_dt;
            p.ggml = g.id;
        }
        for (const int M : {1, 8, 32, 128})
            for (const int N : {1024, 2048, 3072, 4096, 11008})
                for (const int K : {1024, 4096}) {
                    p.M = M;
                    p.N = N;
                    p.K = K;
                    size_t want = entries.size();
                    for (size_t i = 0;
                            i < entries.size() && want == entries.size(); ++i)
                        if (holds(entries[i], names[d], M, N, K)) want = i;
                    const native_config_entry_t *got = s.table->lookup(p);
                    const std::string at = names[d] + " M=" + std::to_string(M)
                            + " N=" + std::to_string(N)
                            + " K=" + std::to_string(K);
                    ASSERT_NE(got, nullptr) << at;
                    EXPECT_NE(got->label.find(
                                      "(id e" + std::to_string(want) + ")"),
                            std::string::npos)
                            << at << ": " << got->label;
                    const entry_t &e = entries[want];
                    if (e.dtypes.size() == 1 && e.n > 0 && e.k > 0)
                        ++exact_picks[d];
                }
        EXPECT_GT(exact_picks[d], 0) << names[d];
    }
}

TEST(NativeConfigTuningFile, TreeRules) {
    const native_tuning_sources_t s = load(tuning(R"("rules": {"kind": "tree",
        "root": {"feature": "m", "le": 16,
                 "then": {"feature": "n_per_thread", "le": 48,
                          "then": {"id": "narrow", "config": {"nr": 16}},
                          "else": {"config": {}}},
                 "else": {"config": {"kc_split": "equal"}}}})"));
    EXPECT_EQ(s.table, nullptr);
    ASSERT_NE(s.rules, nullptr);
    const native_config_entry_t *e
            = s.rules->lookup(problem(8, 6144, 4096, true, 128));
    ASSERT_NE(e, nullptr);
    EXPECT_EQ(format_native_config(e->config), "nr=16");
    EXPECT_NE(e->label.find("(id narrow)"), std::string::npos) << e->label;
    EXPECT_EQ(config_of(s.rules.get(), problem(8, 8192, 4096, true, 128)),
            "<none>");
    EXPECT_EQ(config_of(s.rules.get(), problem(17, 8192, 4096, true, 128)),
            "kc_split=equal");
}

TEST(NativeConfigTuningFile, OrderedRules) {
    const native_tuning_sources_t s
            = load(tuning(R"("rules": {"kind": "ordered",
        "list": [
          {"id": "a", "when": [["m", "<=", 16], ["n_per_thread", "<=", 48]],
           "config": {"nr": 16}},
          {"id": "b", "when": [["k", ">", 8192]], "config": {"kc_split": "equal"}},
          {"id": "e", "when": [["m", "==", 100]], "config": {}},
          {"id": "c", "when": [], "config": {"mb": 24}}]})"));
    ASSERT_NE(s.rules, nullptr);
    const native_config_source_t *r = s.rules.get();
    EXPECT_EQ(config_of(r, problem(8, 6144, 4096, true, 128)), "nr=16");
    EXPECT_EQ(config_of(r, problem(8, 8192, 4096, true, 128)), "mb=24");
    EXPECT_EQ(
            config_of(r, problem(8, 8192, 14336, true, 128)), "kc_split=equal");
    EXPECT_EQ(config_of(r, problem(100, 8192, 4096, true, 128)), "<none>");
    for (const auto &[op, holds] : std::vector<std::pair<std::string, bool>> {
                 {"<", false}, {"<=", true}, {">", false}, {">=", true},
                 {"==", true}, {"!=", false}}) {
        const native_tuning_sources_t o = load(tuning(
                R"("rules": {"kind": "ordered", "list": [{"when": [["m", ")"
                + op + R"(", 8]], "config": {"nr": 16}}]})"));
        ASSERT_NE(o.rules, nullptr) << op;
        EXPECT_EQ(o.rules->lookup(problem(8, 4096, 4096)) != nullptr, holds)
                << op;
    }
}

TEST(NativeConfigTuningFile, EveryFeature) {
    native_problem_t p = problem(24, 4096, 2048, true, 16);
    p.trans_a = true;
    p.has_bias = true;
    p.epilogue = native_epilogue_class_t::bias;
    const std::vector<std::pair<const char *, double>> expected = {{"m", 24},
            {"n", 4096}, {"k", 2048}, {"threads", 16}, {"pack_nr", 32},
            {"bf16", 1}, {"dynamic", 0}, {"trans_a", 1}, {"has_bias", 1},
            {"epilogue", 1}, {"dst_bytes", 2}, {"esz", 2}, {"a_bytes", 98304},
            {"b_bytes", 16777216}, {"col_tiles", 128}, {"m_per_thread", 1.5},
            {"n_per_thread", 256}, {"flops_per_thread", 25165824},
            {"l2", 1048576}, {"l3", 33554432}, {"l3_threads", 16}, {"smt", 2},
            {"cores", 128}, {"a_l3", 0.0029296875}, {"b_l3", 0.5},
            {"slab_l2", 0.125}, {"group", 0}, {"ggml", 0}};
    ASSERT_EQ(expected.size(), std::size(kNativeRuleFeatures));
    // An s4 weight's: its elements are half a byte, its source's one.
    const native_problem_t g = int4_problem(24, 4096, 2048, 128, 16);
    const std::vector<std::pair<const char *, double>> int4
            = {{"bf16", 0}, {"dynamic", 1}, {"esz", 0.5}, {"a_bytes", 49152},
                    {"b_bytes", 4194304}, {"b_l3", 0.125}, {"slab_l2", 0.03125},
                    {"group", 128}};
    const auto holds = [](const char *feature, double value, const char *op,
                               const native_problem_t &q) {
        json rule;
        rule["when"] = json::array({json::array({feature, op, value})});
        rule["config"]["nr"] = 16;
        json doc;
        doc["format"] = "zendnnl-native-brgemm-tuning";
        doc["version"] = 2;
        doc["rules"]["kind"] = "ordered";
        doc["rules"]["list"] = json::array({rule});
        const native_tuning_sources_t r = load(doc.dump());
        EXPECT_NE(r.rules, nullptr) << feature;
        return r.rules != nullptr && r.rules->lookup(q) != nullptr;
    };
    for (const auto &[feature, value] : int4) {
        EXPECT_TRUE(holds(feature, value, "==", g))
                << feature << " != " << value;
        EXPECT_FALSE(holds(feature, value, ">", g)) << feature;
    }
    // A GGML format's weight: its id (native_ggml_t), its storage format's on
    // every other feature.
    for (const native_ggml_desc_t &d : kNativeGgmlFormats) {
        native_problem_t q = g;
        q.ggml = d.id;
        EXPECT_TRUE(holds("ggml", static_cast<int>(d.id), "==", q)) << d.name;
        EXPECT_FALSE(holds("ggml", 0, "==", q)) << d.name;
        for (const auto &[feature, value] : int4)
            EXPECT_TRUE(holds(feature, value, "==", q)) << d.name << feature;
    }
    for (const auto &[feature, value] : expected) {
        const auto rules = [&, name = feature, v = value](const char *op) {
            json rule;
            rule["when"] = json::array({json::array({name, op, v})});
            rule["config"]["nr"] = 16;
            json doc;
            doc["format"] = "zendnnl-native-brgemm-tuning";
            doc["version"] = 2;
            doc["rules"]["kind"] = "ordered";
            doc["rules"]["list"] = json::array({rule});
            return load(doc.dump());
        };
        const native_tuning_sources_t eq = rules("==");
        ASSERT_NE(eq.rules, nullptr) << feature;
        EXPECT_NE(eq.rules->lookup(p), nullptr) << feature << " != " << value;
        const native_tuning_sources_t gt = rules(">");
        ASSERT_NE(gt.rules, nullptr) << feature;
        EXPECT_EQ(gt.rules->lookup(p), nullptr) << feature;
    }
}

namespace {

/// A full tree of the given depth over m; only the leftmost leaf has an
/// opinion.
json full_tree(int depth, bool &first) {
    if (depth == 1) {
        json leaf = {{"config", json::object()}};
        if (first) leaf["config"]["nr"] = 16;
        first = false;
        return leaf;
    }
    json n = {{"feature", "m"}, {"le", 1 << (depth - 2)}};
    n["then"] = full_tree(depth - 1, first);
    n["else"] = full_tree(depth - 1, first);
    return n;
}

native_tuning_sources_t load_tree(const json &root) {
    const json doc = {{"format", "zendnnl-native-brgemm-tuning"},
            {"version", 2}, {"rules", {{"kind", "tree"}, {"root", root}}}};
    return load(doc.dump());
}

native_tuning_sources_t load_ordered(const json &list) {
    const json doc = {{"format", "zendnnl-native-brgemm-tuning"},
            {"version", 2}, {"rules", {{"kind", "ordered"}, {"list", list}}}};
    return load(doc.dump());
}

} // namespace

TEST(NativeConfigTuningFile, RulesBounds) {
    const native_problem_t one_row = problem(1, 4096, 4096);
    // Depth: the root is depth 1; 64 levels load, 65 are dropped.
    for (const int depth : {64, 65}) {
        json root = {{"config", {{"nr", 16}}}};
        for (int d = 1; d < depth; ++d)
            root = {{"feature", "m"}, {"le", 1000 + d}, {"then", root},
                    {"else", {{"config", json::object()}}}};
        native_tuning_sources_t s;
        EXPECT_EQ(warnings_of([&] { s = load_tree(root); }),
                depth == 64 ? 0 : shown(1));
        EXPECT_EQ(s.rules != nullptr, depth == 64) << depth;
    }
    // Nodes: a full tree of 65535 nodes loads; two more are dropped.
    bool first = true;
    json tree = full_tree(16, first);
    native_tuning_sources_t s = load_tree(tree);
    ASSERT_NE(s.rules, nullptr);
    EXPECT_EQ(config_of(s.rules.get(), one_row), "nr=16");
    json *leftmost = &tree;
    while (leftmost->contains("then"))
        leftmost = &(*leftmost)["then"];
    *leftmost = {{"feature", "k"}, {"le", 1}, {"then", *leftmost},
            {"else", *leftmost}};
    EXPECT_EQ(load_tree(tree).rules, nullptr);
    // Ordered: 4096 rules of 32 conditions load; one more of either is dropped.
    const json cond = json::array({"m", ">=", 1});
    json rule = {{"when", json::array()}, {"config", {{"nr", 16}}}};
    for (int i = 0; i < 32; ++i)
        rule["when"].push_back(cond);
    json list = json::array();
    for (int i = 0; i < 4096; ++i)
        list.push_back(rule);
    ASSERT_NE(load_ordered(list).rules, nullptr);
    list.push_back(rule);
    EXPECT_EQ(load_ordered(list).rules, nullptr);
    rule["when"].push_back(cond);
    EXPECT_EQ(load_ordered(json::array({rule})).rules, nullptr);
    // Malformed rules are dropped whole, with one warning.
    for (const char *bad : {
                 R"({"kind": "tree", "root": {"feature": "q", "le": 1, "then": {"config": {}}, "else": {"config": {}}}})",
                 R"({"kind": "tree", "root": {"feature": "m", "le": 1, "then": {"config": {}}}})",
                 R"({"kind": "tree", "root": {"feature": "m", "le": "1", "then": {"config": {}}, "else": {"config": {}}}})",
                 R"({"kind": "tree", "root": {"feature": "m", "le": 1, "then": {"config": {}}, "else": {"config": {}}, "x": 1}})",
                 R"({"kind": "tree", "root": {"config": {"nr": 16}, "n": 3}})",
                 R"({"kind": "tree", "root": {"id": "x"}})",
                 R"({"kind": "tree", "root": [1]})",
                 R"({"kind": "tree", "root": {"config": {}}, "list": []})",
                 R"({"kind": "forest", "root": {"config": {}}})",
                 R"({"root": {"config": {}}})", R"([1])",
                 R"({"kind": "ordered", "list": [{"when": [["m", "=~", 1]], "config": {}}]})",
                 R"({"kind": "ordered", "list": [{"when": [["q", "<", 1]], "config": {}}]})",
                 R"({"kind": "ordered", "list": [{"when": [["m", "<"]], "config": {}}]})",
                 R"({"kind": "ordered", "list": [{"when": [["m", "<", "1"]], "config": {}}]})",
                 R"({"kind": "ordered", "list": [{"when": []}]})",
                 R"({"kind": "ordered", "list": [{"when": [], "config": {}, "then": 1}]})",
                 R"({"kind": "ordered", "list": {"when": []}})"}) {
        native_tuning_sources_t d;
        EXPECT_EQ(warnings_of([&] {
            d = load(tuning(std::string("\"rules\": ") + bad));
        }),
                shown(1))
                << bad;
        EXPECT_EQ(d.rules, nullptr) << bad;
    }
    // A leaf with a bad config is emptied alone, with one warning.
    native_tuning_sources_t leaf;
    EXPECT_EQ(warnings_of([&] {
        leaf = load(tuning(R"("rules": {"kind": "tree", "root": {"feature": "m",
            "le": 16, "then": {"config": {"nr": 24}}, "else": {"config": {"mb": 24}}}})"));
    }),
            shown(1));
    ASSERT_NE(leaf.rules, nullptr);
    EXPECT_EQ(config_of(leaf.rules.get(), one_row), "<none>");
    EXPECT_EQ(config_of(leaf.rules.get(), problem(17, 4096, 4096)), "mb=24");
}

TEST(NativeConfigTuningFile, LoadsFilesOnlyWhenReadable) {
    const native_brgemm_test::temp_file_t file(
            "test.json", tuning(R"("entries": [{"config": {"nr": 16}}])"));
    const std::string &path = file.path();
    native_tuning_sources_t s = load_native_tuning_file(path, test_hw());
    ASSERT_NE(s.table, nullptr);
    EXPECT_EQ(config_of(s.table.get(), problem(8, 4096, 4096)), "nr=16");
    EXPECT_EQ(warnings_of([&] {
        s = load_native_tuning_file(path + ".missing", test_hw());
    }),
            shown(1));
    EXPECT_EQ(s.table, nullptr);
    const native_brgemm_test::temp_file_t big_file("big.json", "");
    const std::string &big = big_file.path();
    {
        std::ofstream f(big, std::ios::binary);
        f.seekp((int64_t {64} << 20) + 16);
        f.put('}');
    }
    EXPECT_EQ(warnings_of([&] { s = load_native_tuning_file(big, test_hw()); }),
            shown(1));
    EXPECT_EQ(s.table, nullptr);
    // A directory, and a FIFO no process writes, are not read: opening the
    // FIFO would block.
    EXPECT_EQ(warnings_of([&] {
        s = load_native_tuning_file(testing::TempDir(), test_hw());
    }),
            shown(1));
    EXPECT_EQ(s.table, nullptr);
#if !defined(_WIN32)
    const native_brgemm_test::temp_file_t fifo_file("fifo", "");
    const std::string &fifo = fifo_file.path();
    std::remove(fifo.c_str());
    ASSERT_EQ(mkfifo(fifo.c_str(), 0600), 0);
    EXPECT_EQ(
            warnings_of([&] { s = load_native_tuning_file(fifo, test_hw()); }),
            shown(1));
    EXPECT_EQ(s.table, nullptr);
#endif
}

namespace {

/// The machine model of the op perf utility's synthetic machine
/// (tools/op_perf_utility/tests/fixtures/example_ceilings.json) as a uarch
/// block: each path it timed at its dot products a cycle and latency, and
/// memory terms in its cycles from its DRAM streams (a thread of the team
/// times the square root of a domain's threads, one thread alone).  Null
/// when the file cannot be read.
json example_model() {
#ifndef ZENDNNL_EXAMPLE_CEILINGS
    return json();
#else
    std::ifstream in(ZENDNNL_EXAMPLE_CEILINGS);
    const json c = in ? json::parse(in, nullptr, false) : json();
    if (!c.is_object() || !c.contains("compute") || !c.contains("bandwidth"))
        return json();
    json model = json::object();
    for (auto it = c.at("compute").begin(); it != c.at("compute").end(); ++it) {
        model[it.key() + "_ipc"] = it->at("instr_per_cycle");
        model[it.key() + "_lat"] = static_cast<int>(
                std::lround(it->at("latency_cycles").get<double>()));
    }
    const int threads = c.at("run").at("threads");
    const double domain = c.at("run").at("domain_threads");
    double team = 0, one = 0;
    for (const json &b : c.at("bandwidth")) {
        if (b.at("level") != "dram") continue;
        if (b.at("threads") == threads) team = b.at("gbps");
        if (b.at("threads") == 1) one = b.at("gbps");
    }
    const double team_bytes
            = team / threads / c.at("clock").at("ghz_team").get<double>();
    const double one_bytes = one / c.at("clock").at("ghz_1core").get<double>();
    if (team_bytes <= 0 || one_bytes <= 0) return json();
    model["mem_cycles"] = static_cast<int>(
            std::lround(1024 / team_bytes * std::sqrt(domain)));
    model["stream_cycles"] = static_cast<int>(std::lround(1024 / one_bytes));
    return model;
#endif
}

/// The keys of hw's hardware block a machine model binds to, those hw
/// reports.
json binding_of(const native_hw_t &hw) {
    const json m = json::parse(native_brgemm_test::hw_match_text(hw));
    json b = json::object();
    for (const char *k : kNativeModelHardwareKeys)
        if (m.contains(k)) b[k] = m.at(k);
    return b;
}

/// A version 3 file of a hardware block and a uarch block (none for null),
/// with rest as more members.
std::string model_file(
        const json &hardware, const json &uarch, const std::string &rest = "") {
    json doc = {{"format", kNativeTuningFormat},
            {"version", kNativeTuningModelVersion}};
    if (!hardware.is_null()) doc["hardware"] = hardware;
    if (!uarch.is_null()) doc["uarch"] = uarch;
    const std::string text = doc.dump();
    return rest.empty() ? text
                        : text.substr(0, text.size() - 1) + ", " + rest + "}";
}

/// The items of a uarch block, as the loader joins them.
std::string model_items(const json &uarch) {
    std::string items;
    for (auto it = uarch.begin(); it != uarch.end(); ++it)
        items += (items.empty() ? "" : ",") + it.key() + "=" + it->dump();
    return items;
}

/// base with the items of uarch applied.
UarchParams with_model(UarchParams base, const json &uarch) {
    std::string why;
    EXPECT_TRUE(apply_native_uarch(base, model_items(uarch), why)) << why;
    return base;
}

/// Whether u holds the value of every item of uarch.
bool holds_model(const UarchParams &u, const json &uarch) {
    for (auto it = uarch.begin(); it != uarch.end(); ++it) {
        const std::string &key = it.key();
        const size_t us = key.rfind('_');
        if (key == "mem_cycles" || key == "stream_cycles") {
            if ((key == "mem_cycles" ? u.mem_cycles : u.stream_cycles)
                    != it->get<int>())
                return false;
            continue;
        }
        for (int i = 0; i < kNativeDotPaths; ++i) {
            if (key.compare(0, us, kNativeDotPathNames[i]) != 0) continue;
            const std::string field = key.substr(us + 1);
            const bool same = field == "ipc"
                    ? u.dot[i].ipc == it->get<double>()
                    : (field == "lat" ? u.dot[i].latency : u.dot[i].chains)
                            == it->get<int>();
            if (!same) return false;
        }
    }
    return true;
}

/// Problems of every quantized and float route the planner prices, at
/// decode and prefill Ms, over a few weights and teams.
std::vector<native_problem_t> model_corpus() {
    std::vector<native_problem_t> out;
    for (const int M : {2, 8, 32, 128, 1024})
        for (const int N : {1536, 4096, 14336})
            for (const int K : {2048, 4096})
                for (const int threads : {1, 8, 32}) {
                    out.push_back(problem(M, N, K, true, threads));
                    out.push_back(problem(M, N, K, false, threads));
                    out.push_back(int4_problem(M, N, K, 128, threads));
                }
    return out;
}

/// Checks that a file is ignored with one warning that names what and holds
/// none of the texts of hidden.
void model_ignored(const std::string &text, const native_hw_t &hw,
        const std::string &what, const std::vector<std::string> &hidden) {
    native_tuning_sources_t s;
    const std::string out = log_of([&] { s = load(text, hw); });
    EXPECT_EQ(s.table, nullptr) << what;
    EXPECT_TRUE(s.uarch.empty()) << what;
    int lines = 0;
    for (size_t at = out.find("native BRGEMM:"); at != std::string::npos;
            at = out.find("native BRGEMM:", at + 1))
        ++lines;
    EXPECT_EQ(lines, shown(1)) << what << ": " << out;
    if (shown(1) == 1) { EXPECT_NE(out.find(what), std::string::npos) << out; }
    // The reason, after the file's path.
    const size_t at = out.find(" ignored: ");
    const std::string reason = at == std::string::npos ? out : out.substr(at);
    for (const std::string &h : hidden)
        EXPECT_EQ(reason.find(h), std::string::npos) << h << " in: " << out;
}

} // namespace

// A version 3 file carries the machine model of one CPU: the items of its
// uarch block, which the loader returns as apply_native_uarch reads them.
TEST(NativeConfigTuningFile, MachineModelOfVersion3) {
    const json model = example_model();
    if (model.is_null()) GTEST_SKIP() << "no example ceilings";
    const native_hw_t hw = identified_hw();
    const json bind = binding_of(hw);
    ASSERT_EQ(bind.size(), std::size(kNativeModelHardwareKeys));
    const std::string entries = R"("entries": [{"config": {"nr": 16}}])";
    native_tuning_sources_t s = load(model_file(bind, model, entries), hw);
    ASSERT_NE(s.table, nullptr);
    EXPECT_EQ(config_of(s.table.get(), problem(8, 4096, 4096)), "nr=16");
    EXPECT_EQ(s.uarch, model_items(model));
    const UarchParams u = native_model_uarch(UarchParams {}, s.uarch, "");
    EXPECT_TRUE(holds_model(u, model));
    EXPECT_EQ(u.dot_source, native_dot_source_t::file);
    EXPECT_STREQ(kNativeDotSourceNames[static_cast<int>(u.dot_source)], "file");
    EXPECT_TRUE(native_dot_prices(u));
    // A chain count of the probe's sweep, here of a rate half again the
    // INT8 path's, which needs more chains than the class default's 12, is
    // the path's chains.
    json swept = model;
    const int chains = static_cast<int>(
            std::ceil(1.5 * model.at("int8_ipc").get<double>()
                    * model.at("int8_lat").get<int>()));
    swept["int8_chains"] = chains;
    s = load(model_file(bind, swept), hw);
    const UarchParams c = native_model_uarch(UarchParams {}, s.uarch, "");
    EXPECT_TRUE(holds_model(c, swept));
    EXPECT_GT(chains, native_dot_chains(UarchParams().dot[0]));
    EXPECT_EQ(
            native_dot_chains(c.dot[static_cast<int>(native_dot_path_t::int8)]),
            chains);
    EXPECT_EQ(
            native_dot_chains(c.dot[static_cast<int>(native_dot_path_t::fp32)]),
            native_dot_chains(
                    u.dot[static_cast<int>(native_dot_path_t::fp32)]));
    // A path left out keeps the class default; the memory terms alone are a
    // model.
    const json memory = {{"mem_cycles", model.at("mem_cycles")},
            {"stream_cycles", model.at("stream_cycles")}};
    s = load(model_file(bind, memory), hw);
    EXPECT_EQ(s.table, nullptr);
    const UarchParams m = native_model_uarch(UarchParams {}, s.uarch, "");
    EXPECT_TRUE(holds_model(m, memory));
    for (int i = 0; i < kNativeDotPaths; ++i) {
        EXPECT_EQ(m.dot[i].ipc, UarchParams().dot[i].ipc);
        EXPECT_EQ(m.dot[i].latency, UarchParams().dot[i].latency);
    }
    // Version 2 reads as before: a uarch block is an unknown key, and the
    // file keeps the class default.
    EXPECT_EQ(warnings_of([&] {
        s = load(tuning(R"("uarch": )" + model.dump() + ", " + entries), hw);
    }),
            shown(1));
    EXPECT_NE(s.table, nullptr);
    EXPECT_TRUE(s.uarch.empty());
    // The versions this build does not read.
    for (const int v : {1, 4}) {
        json doc = json::parse(model_file(bind, model, entries));
        doc["version"] = v;
        model_ignored(doc.dump(), hw, "neither 2 nor 3", {});
    }
}

// A version 3 file's machine model may carry the accel engine's terms as
// items of its uarch block (values derived from the example machine): the
// planner's model takes them with the file's other items, the variable's
// over them, and the vector model is the file's without them.
TEST(NativeConfigTuningFile, MachineModelCarriesTheAccelTerms) {
    const json model = example_model();
    if (model.is_null()) GTEST_SKIP() << "no example ceilings";
    const native_hw_t hw = identified_hw();
    const json bind = binding_of(hw);
    json with_accel = model;
    with_accel["accel_int8_rate"] = 2 * model.at("int8_ipc").get<double>();
    with_accel["accel_lat"] = model.at("int8_lat");
    with_accel["accel_drain"] = model.at("stream_cycles");
    with_accel["accel_panel"] = model.at("stream_cycles");
    with_accel["accel_session"] = model.at("mem_cycles");
    with_accel["accel_smt_pct"] = 50;
    const native_tuning_sources_t s = load(model_file(bind, with_accel), hw);
    ASSERT_FALSE(s.uarch.empty());
    const native_accel_terms_t a = native_model_accel(s.uarch, "");
    EXPECT_EQ(a.rate[static_cast<int>(native_accel_op_t::int8)],
            2 * model.at("int8_ipc").get<double>());
    EXPECT_EQ(a.latency, model.at("int8_lat").get<int>());
    EXPECT_EQ(a.drain, model.at("stream_cycles").get<int>());
    EXPECT_EQ(a.session, model.at("mem_cycles").get<int>());
    EXPECT_EQ(a.smt_pct, 50);
    EXPECT_TRUE(a.priced());
    EXPECT_TRUE(holds_model(
            native_model_uarch(UarchParams {}, s.uarch, ""), model));
    EXPECT_EQ(native_model_accel(s.uarch, "accel_lat=1").latency, 1);
    EXPECT_EQ(native_model_accel(load(model_file(bind, model), hw).uarch, "")
                      .latency,
            0);
}

// Each malformed machine model, a partial one, a missing or several-valued
// binding key and an isa other than every feature of the CPU ignore the
// whole file with one warning, which names keys and ranges, never a value of
// the model.
TEST(NativeConfigTuningFile, MachineModelRefusals) {
    const json example = example_model();
    if (example.is_null()) GTEST_SKIP() << "no example ceilings";
    // Rates of no other value, so that a warning holding one is seen.
    json model = example;
    std::vector<std::string> hidden;
    for (auto it = model.begin(); it != model.end(); ++it) {
        if (it.key().find("_ipc") == std::string::npos) continue;
        *it = it->get<double>() * 1.21875;
        hidden.push_back(it->dump());
    }
    const native_hw_t hw = identified_hw();
    const json bind = binding_of(hw);
    const std::string entries = R"("entries": [{"config": {"nr": 16}}])";
    const auto with = [&](const std::string &key, const json &v) {
        json u = model;
        u[key] = v;
        return u;
    };
    const auto without = [&](const std::string &key) {
        json u = model;
        u.erase(key);
        return u;
    };
    struct bad_t {
        json hardware, uarch;
        std::string what;
        std::vector<std::string> hidden;
    };
    const std::string ipc
            = "uarch.int8_ipc is not a number above 0 and at most 64";
    const std::string lat = "uarch.int8_lat is not a whole number in 1..64";
    const std::string chains
            = "uarch.int8_chains is not a whole number in 1..64";
    json compute = model;
    compute.erase("mem_cycles");
    compute.erase("stream_cycles");
    std::vector<bad_t> cases = {{bind, json(), "uarch is missing", {}},
            {bind, json::array({1}), "uarch is not an object", {}},
            {bind, with("int8_rate", 2), "unknown key 'int8_rate'", {}},
            {bind, with("int8_ipc=1,fp32_ipc", 2), "unknown key", {}},
            {bind, with("int8_ipc", 0), ipc, {}},
            {bind, with("int8_ipc", 64.375), ipc, {"64.375"}},
            {bind, with("int8_ipc", "2"), ipc, {}},
            {bind, with("int8_ipc", true), ipc, {}},
            {bind, with("int8_lat", 4.5), lat, {"4.5"}},
            {bind, with("int8_lat", 0), lat, {}},
            {bind, with("int8_lat", 65), lat, {"65"}},
            {bind, with("int8_chains", 0), chains, {}},
            {bind, with("int8_chains", 65), chains, {"65"}},
            {bind, with("int8_chains", 12.5), chains, {"12.5"}},
            {bind, with("accel_int8_rate", 0), "accel_int8_rate", {}},
            {bind, with("accel_lat", 65), "accel_lat", {"65"}},
            {bind, with("accel_smt_pct", 101), "accel_smt_pct", {"101"}},
            {bind, with("accel_session", 0), "accel_session", {}},
            {bind, with("accel_cfg", 1), "unknown key 'accel_cfg'", {}},
            {bind, with("mem_cycles", 0),
                    "uarch.mem_cycles is not a whole number in 1..1048576", {}},
            {bind, with("stream_cycles", (1 << 20) + 1),
                    "uarch.stream_cycles is not a whole number", {"1048577"}},
            {bind, without("mem_cycles"), "uarch lacks mem_cycles", {}},
            {bind, without("stream_cycles"), "uarch lacks stream_cycles", {}},
            {bind, compute, "uarch lacks mem_cycles", {}},
            {json(), model, "hardware lacks vendor", {}}};
    for (const char *k : kNativeModelHardwareKeys) {
        json h = bind;
        h.erase(k);
        cases.push_back({h, model, std::string("hardware lacks ") + k, {}});
    }
    json listed = bind;
    listed["vendor"] = json::array({bind.at("vendor"), "OtherVendor0"});
    cases.push_back(
            {listed, model, "hardware.vendor is a list or a range", {}});
    json ranged = bind;
    ranged["family"] = {{"min", bind.at("family")}};
    cases.push_back(
            {ranged, model, "hardware.family is a list or a range", {}});
    json threads = bind;
    threads["l3_threads"] = json::array({bind.at("l3_threads")});
    cases.push_back(
            {threads, model, "hardware.l3_threads is a list or a range", {}});
    json other = bind;
    other["model"] = bind.at("model").get<int>() + 1;
    cases.push_back({other, model, "does not apply to this CPU", {}});
    json no_isa = bind;
    no_isa["isa"] = json::array();
    cases.push_back({no_isa, model, "hardware.isa is empty", {}});
    json some_isa = bind;
    some_isa["isa"] = json::array({"avx512f", "avx512bf16"});
    cases.push_back({some_isa, model,
            "hardware.isa leaves out \"avx512vnni\", which this CPU has", {}});
    for (const bad_t &c : cases) {
        std::vector<std::string> h = hidden;
        h.insert(h.end(), c.hidden.begin(), c.hidden.end());
        model_ignored(model_file(c.hardware, c.uarch, entries), hw, c.what, h);
    }
    // The model of this CPU made with a feature masked binds no CPU that has
    // it.
    native_hw_t fp16 = hw;
    fp16.uarch.avx512fp16 = true;
    model_ignored(model_file(bind, model, entries), fp16,
            "hardware.isa leaves out \"avx512fp16\", which this CPU has",
            hidden);
}

// The planner prices with a machine file's model, over the CPU's facts, and
// plans every problem as under the same model given by
// ZENDNNL_MATMUL_NATIVE_UARCH; an entry's cm_* pins give the pin's plan.
TEST(NativeConfigPlanner, MachineFileModel) {
    if (!has_isa()) GTEST_SKIP() << "the CPU lacks AVX512-BF16 or AVX512-VNNI";
    const json example = example_model();
    if (example.is_null()) GTEST_SKIP() << "no example ceilings";
    const json bind = binding_of(native_hw());
    if (bind.size() != std::size(kNativeModelHardwareKeys))
        GTEST_SKIP() << "this CPU does not report every key a model binds to";
    if (!native_uarch_text().empty())
        GTEST_SKIP() << "ZENDNNL_MATMUL_NATIVE_UARCH is set";
    const UarchParams host = native_plan_uarch(native_hw());
    const heuristic_params_t builtin {};
    // Pins of every model term the cost model reads (cm_fma_lat pins the
    // floor by default): the plan of the class default under the same pins.
    const auto pins_of = [](const json &m) {
        return json {
                {"cm_fma_pipes",
                        static_cast<int>(m.at("int8_ipc").get<double>()) + 1},
                {"cm_mem_cycles", m.at("mem_cycles").get<int>() / 2},
                {"cm_stream_cycles", m.at("stream_cycles").get<int>() * 2}};
    };
    const auto params_of = [&](const json &pins) {
        return apply_native_config(builtin,
                config("cm_fma_pipes=" + pins.at("cm_fma_pipes").dump()
                        + ",cm_mem_cycles=" + pins.at("cm_mem_cycles").dump()
                        + ",cm_stream_cycles="
                        + pins.at("cm_stream_cycles").dump()));
    };
    // The checks below fail for a planner that ignores the file or its pins
    // only where the model moves plans of the corpus on this CPU, and the
    // pins move plans of the model: the example's BF16 rate is cut until both
    // move one.
    json model;
    for (const double cut : {2.0, 4.0, 8.0}) {
        json m = example;
        m["bf16_ipc"] = example.at("bf16_ipc").get<double>() / cut;
        const UarchParams e = with_model(host, m);
        const heuristic_params_t pinned_params = params_of(pins_of(m));
        bool moved = false, pins_moved = false;
        for (const native_problem_t &p : model_corpus()) {
            const native_plan_t q = heuristic_plan(p, e, builtin);
            moved = moved || !same_grid(q, heuristic_plan(p, host, builtin));
            pins_moved = pins_moved
                    || !same_grid(heuristic_plan(p, host, pinned_params), q);
        }
        if (moved && pins_moved) {
            model = m;
            break;
        }
    }
    if (model.is_null())
        GTEST_SKIP() << "no model of the example moves a plan of the corpus "
                        "on this CPU";
    const native_brgemm_test::temp_file_t file(
            "machine.json", model_file(bind, model));
    const auto planner = make_native_planner(nullptr, file.path().c_str());
    EXPECT_FALSE(planner->has_sources());
    const UarchParams &u = planner->uarch();
    const UarchParams env = with_model(host, model);
    EXPECT_EQ(u.dot_source, native_dot_source_t::file);
    EXPECT_TRUE(native_dot_prices(u));
    EXPECT_TRUE(holds_model(u, model));
    EXPECT_EQ(u.fma_ports, env.fma_ports);
    EXPECT_EQ(u.l2_bytes, host.l2_bytes);
    EXPECT_EQ(u.l3_domain_cores, host.l3_domain_cores);
    EXPECT_EQ(u.physical_cores, host.physical_cores);
    for (const native_problem_t &p : model_corpus())
        EXPECT_TRUE(same_grid(planner->plan(p),
                heuristic_plan(p,
                        native_team_uarch(env, native_hw(), p.threads),
                        builtin)))
                << "M=" << p.M << " N=" << p.N << " K=" << p.K
                << " threads=" << p.threads << " "
                << native_format(p.wei_dt).name;
    const json pins = pins_of(model);
    const native_brgemm_test::temp_file_t pinned("pinned.json",
            model_file(bind, model,
                    R"("entries": [{"id": "pins", "config": )" + pins.dump()
                            + "}]"));
    const auto pinned_planner
            = make_native_planner(nullptr, pinned.path().c_str());
    const heuristic_params_t pinned_params = params_of(pins);
    for (const native_problem_t &p : model_corpus()) {
        const native_plan_t q = pinned_planner->plan(p);
        EXPECT_TRUE(same_grid(q,
                heuristic_plan(p,
                        native_team_uarch(host, native_hw(), p.threads),
                        pinned_params)))
                << "M=" << p.M << " N=" << p.N << " K=" << p.K
                << " threads=" << p.threads << " "
                << native_format(p.wei_dt).name;
    }
}

// ZENDNNL_MATMUL_NATIVE_UARCH sets its items over a file's model, item by
// item; a value it refuses leaves the file's model.
TEST(NativeConfigPlanner, TheVariableOverTheFileItemByItem) {
    const json model = example_model();
    if (model.is_null()) GTEST_SKIP() << "no example ceilings";
    const std::string items = model_items(model);
    const double ipc = model.at("int8_ipc").get<double>() * 1.5;
    const std::string over = "int8_ipc=" + json(ipc).dump();
    const UarchParams base;
    const UarchParams u = native_model_uarch(base, items, over);
    EXPECT_EQ(u.dot[static_cast<int>(native_dot_path_t::int8)].ipc, ipc);
    json rest = model;
    rest.erase("int8_ipc");
    EXPECT_TRUE(holds_model(u, rest));
    EXPECT_EQ(u.dot_source, native_dot_source_t::set);
    const UarchParams kept = native_model_uarch(base, items, "int8_ipc=0");
    EXPECT_TRUE(holds_model(kept, model));
    EXPECT_EQ(kept.dot_source, native_dot_source_t::file);
    EXPECT_EQ(native_model_uarch(base, "", "").dot_source,
            native_dot_source_t::class_default);

    if (!has_isa()) GTEST_SKIP() << "the CPU lacks AVX512-BF16 or AVX512-VNNI";
    const json bind = binding_of(native_hw());
    if (bind.size() != std::size(kNativeModelHardwareKeys))
        GTEST_SKIP() << "this CPU does not report every key a model binds to";
    const native_brgemm_test::temp_file_t file(
            "machine.json", model_file(bind, model));
    // The process planner of a child that sets both.
    native_brgemm_test::expect_in_child(
            {{"ZENDNNL_MATMUL_NATIVE_UARCH", over.c_str()},
                    {"ZENDNNL_MATMUL_NATIVE_TUNING_FILE", file.path().c_str()}},
            [&] {
        const UarchParams &v = native_planner().uarch();
        const int i8 = static_cast<int>(native_dot_path_t::int8);
        int bad = 0;
        if (v.dot[i8].ipc != ipc || !holds_model(v, rest)
                || v.dot_source != native_dot_source_t::set) {
            std::fprintf(stderr, "the variable over the file: int8 ipc %g\n",
                    v.dot[i8].ipc);
            ++bad;
        }
        return bad;
    }, "ZENDNNL_MATMUL_NATIVE_UARCH over a machine file");
    native_brgemm_test::expect_in_child(
            {{"ZENDNNL_MATMUL_NATIVE_UARCH", "int8_ipc=0"},
                    {"ZENDNNL_MATMUL_NATIVE_TUNING_FILE", file.path().c_str()}},
            [&] {
        const UarchParams &v = native_planner().uarch();
        int bad = 0;
        if (native_uarch_refusal().empty() || !holds_model(v, model)
                || v.dot_source != native_dot_source_t::file) {
            std::fprintf(stderr, "a refused variable over the file\n");
            ++bad;
        }
        return bad;
    }, "a refused ZENDNNL_MATMUL_NATIVE_UARCH over a machine file");
}

TEST(NativeConfigPlanner, PrecedenceAndFieldMerge) {
    if (!has_isa()) GTEST_SKIP() << "the CPU lacks AVX512-BF16 or AVX512-VNNI";
    const UarchParams &u = detect_uarch();
    native_planner_t planner(u, one_entry("nr=16", "o"),
            one_entry("nr=32,mb=24", "t"),
            one_entry("mb=48,threads_cap=8", "r"));
    ASSERT_TRUE(planner.has_sources());
    const native_problem_t p = problem(256, 4096, 4096, true, 64);
    const native_plan_t q = planner.plan(p);
    heuristic_params_t hp;
    hp.nr = 16;
    hp.mb = 24;
    hp.threads_cap = 8;
    EXPECT_TRUE(same_grid(q, heuristic_plan(p, u, hp)));
    EXPECT_EQ(q.nr, 16);
    EXPECT_EQ(q.mb, 24);
    EXPECT_LE(q.threads, 8);
    EXPECT_EQ(top_source(q), source_kind::override);
    EXPECT_NE(q.override_entry, nullptr);
    EXPECT_NE(q.table_entry, nullptr);
    EXPECT_NE(q.rules_entry, nullptr);
    EXPECT_EQ(native_plan_source_names(q), "override+table+rules");
    EXPECT_EQ(native_plan_config_text(q), "nr=16,mb=24,threads_cap=8");
    EXPECT_EQ(validate_native_plan(q, p), nullptr);
}

// The override's unit width replaces the table's, whichever of nb and
// unit_tiles each sets.
TEST(NativeConfigPlanner, UnitWidthOfTheHighestLayer) {
    if (!has_isa()) GTEST_SKIP() << "the CPU lacks AVX512-BF16 or AVX512-VNNI";
    const UarchParams &u = detect_uarch();
    const native_problem_t p = problem(256, 4096, 1024, true, 64);
    {
        native_planner_t planner(u, one_entry("unit_tiles=2", "o"),
                one_entry("schedule=blocks,nr=32,kc=1024,nb=128", "t"),
                nullptr);
        const native_plan_t q = planner.plan(p);
        EXPECT_EQ(q.unit_tiles, 2);
        EXPECT_EQ(native_plan_config_text(q),
                "nr=32,kc=1024,schedule=blocks,unit_tiles=2");
    }
    {
        native_planner_t planner(u, one_entry("nb=128", "o"),
                one_entry("schedule=blocks,nr=32,kc=1024,unit_tiles=2", "t"),
                nullptr);
        const native_plan_t q = planner.plan(p);
        EXPECT_EQ(q.unit_tiles, 4);
        EXPECT_EQ(native_plan_config_text(q),
                "nr=32,nb=128,kc=1024,schedule=blocks");
    }
}

TEST(NativeConfigPlanner, IncrementalFallbackWarnsOncePerEntry) {
    if (!has_isa()) GTEST_SKIP() << "the CPU lacks AVX512-BF16 or AVX512-VNNI";
    const UarchParams &u = detect_uarch();
    // M above the cache bound: every call resolves again.
    const native_problem_t p = problem(2048, 4096, 14336, true, 64);
    {
        auto bad = one_entry("nr=16,mr=7", "bad o");
        const native_config_entry_t &bad_entry = bad->entry();
        native_planner_t planner(u, std::move(bad),
                one_entry("threads_cap=8", "t"),
                one_entry("kc_split=equal", "r"));
        native_plan_t q;
        EXPECT_EQ(warnings_of([&] { q = planner.plan(p); }), shown(1));
        EXPECT_TRUE(bad_entry.warned.load());
        EXPECT_EQ(warnings_of([&] { q = planner.plan(p); }), 0);
        heuristic_params_t hp;
        hp.threads_cap = 8;
        hp.kc_split = native_kc_split_t::equal;
        EXPECT_TRUE(same_grid(q, heuristic_plan(p, u, hp)));
        EXPECT_EQ(top_source(q), source_kind::table);
        EXPECT_EQ(q.override_entry, nullptr);
        EXPECT_EQ(native_plan_source_names(q), "table+rules");
        EXPECT_EQ(native_plan_config_text(q), "threads_cap=8,kc_split=equal");
    }
    {
        // A lower layer that breaks the plan goes; a legal higher one stays.
        native_planner_t planner(u, one_entry("mb=24", "o"),
                one_entry("nr=16,mr=7", "bad t"), nullptr);
        native_plan_t q;
        EXPECT_EQ(warnings_of([&] { q = planner.plan(p); }), shown(1));
        heuristic_params_t hp;
        hp.mb = 24;
        EXPECT_TRUE(same_grid(q, heuristic_plan(p, u, hp)));
        EXPECT_EQ(native_plan_source_names(q), "override");
        EXPECT_EQ(native_plan_config_text(q), "mb=24");
        EXPECT_EQ(q.table_entry, nullptr);
    }
    {
        native_planner_t planner(
                u, one_entry("nr=16,mr=7", "bad o"), nullptr, nullptr);
        native_plan_t q;
        EXPECT_EQ(warnings_of([&] { q = planner.plan(p); }), shown(1));
        EXPECT_TRUE(same_plan(q, heuristic_plan(p, u, heuristic_params_t {})));
        EXPECT_EQ(q.sources, 0);
        EXPECT_EQ(top_source(q), source_kind::heuristic);
        EXPECT_EQ(native_plan_source_names(q), "heuristic");
        EXPECT_EQ(native_plan_config_text(q), "-");
    }
}

// A lower layer legal alone but illegal under a higher one is dropped as a
// conflict; the drops past the first 16 warnings get one more line.
TEST(NativeConfigPlanner, DropWarningsNameConflictsAndAreCapped) {
    if (!has_isa()) GTEST_SKIP() << "the CPU lacks AVX512-BF16 or AVX512-VNNI";
    const UarchParams &u = detect_uarch();
    const native_problem_t p = problem(2048, 4096, 14336, true, 64);
    {
        native_planner_t planner(
                u, one_entry("mr=12", "o"), one_entry("nr=16", "t"), nullptr);
        native_plan_t q;
        const std::string out = log_of([&] { q = planner.plan(p); });
        EXPECT_EQ(native_plan_source_names(q), "override");
        EXPECT_EQ(q.mr, 12);
        if (shown(1) == 1) {
            EXPECT_NE(out.find("t conflicts with a higher layer"),
                    std::string::npos)
                    << out;
        }
    }
    std::string entries;
    for (int m = 1; m <= 20; ++m)
        entries += std::string(m > 1 ? ", " : "") + R"({"match": {"m": )"
                + std::to_string(m) + R"(}, "config": {"nr": 16, "mr": 7}})";
    native_tuning_sources_t s = load(tuning("\"entries\": [" + entries + "]"));
    ASSERT_NE(s.table, nullptr);
    native_planner_t planner(u, nullptr, std::move(s.table), nullptr);
    EXPECT_EQ(warnings_of([&] {
        for (int m = 1; m <= 20; ++m)
            planner.plan(problem(m, 4096, 4096, true, 64));
    }),
            shown(17));
}

// A per-group INT8 problem does not apply the keys its scheme does not
// apply (native_config_key_t::int8_schemes): the heuristic decides them, the
// config text leaves them out, the entry notes them once at the verbose
// level and no warning is written, and a layer with no other key is not
// applied.  A per-channel problem and a BF16 problem apply them.
TEST(NativeConfigPlanner, PerChannelKeysSkipPerGroupProblems) {
    if (!has_isa()) GTEST_SKIP() << "the CPU lacks AVX512-BF16 or AVX512-VNNI";
    const UarchParams &u = detect_uarch();
    const native_problem_t channel = problem(64, 4096, 4096, false);
    native_problem_t group = channel;
    group.int8_scheme = native_int8_scheme_t::per_group;
    {
        auto o = one_entry("int8_mr=4,int8_kc=64,direct_store=0", "o");
        const native_config_entry_t &entry = o->entry();
        native_planner_t planner(u, std::move(o), nullptr, nullptr);
        native_plan_t q;
        EXPECT_EQ(warnings_of([&] { q = planner.plan(group); }), 0);
        EXPECT_TRUE(entry.scope_noted.load());
        heuristic_params_t hp;
        hp.int8.mr = 4;
        hp.int8.direct_store = false;
        EXPECT_TRUE(same_grid(q, heuristic_plan(group, u, hp)));
        EXPECT_FALSE(q.int8.direct_store);
        EXPECT_EQ(q.int8.scheme, native_int8_scheme_t::per_group);
        EXPECT_EQ(top_source(q), source_kind::override);
        EXPECT_EQ(native_plan_config_text(q), "int8_mr=4,direct_store=0");
        EXPECT_EQ(validate_native_plan(q, group), nullptr);
        const native_plan_t c = planner.plan(channel);
        hp.int8.kc = 64;
        EXPECT_TRUE(same_grid(c, heuristic_plan(channel, u, hp)));
        EXPECT_EQ(c.int8.pass_quads, 16);
        EXPECT_FALSE(c.int8.direct_store);
        EXPECT_EQ(native_plan_config_text(c),
                "int8_mr=4,int8_kc=64,direct_store=0");
    }
    {
        native_planner_t planner(u, one_entry("int8_kc=64", "o"),
                one_entry("l1_pass=0,min_pass_k=512", "t"), nullptr);
        const native_plan_t q = planner.plan(group);
        EXPECT_TRUE(
                same_plan(q, heuristic_plan(group, u, heuristic_params_t {})));
        EXPECT_EQ(top_source(q), source_kind::heuristic);
        EXPECT_EQ(native_plan_config_text(q), "-");
        const native_plan_t c = planner.plan(channel);
        EXPECT_EQ(native_plan_source_names(c), "override+table");
        EXPECT_EQ(native_plan_config_text(c),
                "min_pass_k=512,int8_kc=64,l1_pass=0");
        const native_plan_t b = planner.plan(problem(64, 4096, 4096, true));
        EXPECT_EQ(native_plan_source_names(b), "override+table");
    }
}

TEST(NativeConfigPlanner, SettingsPlanner) {
    EXPECT_FALSE(make_native_planner(nullptr, nullptr)->has_sources());
    EXPECT_FALSE(make_native_planner("", "")->has_sources());
    EXPECT_TRUE(make_native_planner("nr=16", nullptr)->has_sources());
    std::unique_ptr<native_planner_t> planner;
    EXPECT_EQ(warnings_of([&] { planner = make_native_planner("nr=24", ""); }),
            shown(1));
    EXPECT_FALSE(planner->has_sources());
    EXPECT_EQ(warnings_of([&] {
        planner = make_native_planner(nullptr, "/nonexistent/tuning.json");
    }),
            shown(1));
    EXPECT_FALSE(planner->has_sources());
    const native_brgemm_test::temp_file_t file(
            "planner.json", tuning(R"("entries": [{"config": {"nr": 16}}])"));
    EXPECT_TRUE(
            make_native_planner(nullptr, file.path().c_str())->has_sources());
}

// The process planner reads both settings once, at its first use: in a child
// process that has them, the override and the file are its layers.
TEST(NativeConfigPlanner, ProcessPlannerReadsTheSettings) {
    if (!has_isa()) GTEST_SKIP() << "the CPU lacks AVX512-BF16 or AVX512-VNNI";
    const native_brgemm_test::temp_file_t file("process.json",
            tuning(R"("entries": [{"id": "file", "config": {"mb": 24}}])"));
    native_brgemm_test::expect_in_child(
            {{"ZENDNNL_MATMUL_NATIVE_CONFIG", "m=1-64:nr=16"},
                    {"ZENDNNL_MATMUL_NATIVE_TUNING_FILE", file.path().c_str()}},
            [] {
        int bad = 0;
        const native_planner_t &planner = native_planner();
        if (!planner.has_sources()) {
            std::fprintf(stderr, "the process planner has no layer\n");
            return 1;
        }
        const native_plan_t low_m = planner.plan(problem(8, 4096, 4096));
        if (native_plan_source_names(low_m) != "override+table"
                || low_m.nr != 16 || low_m.mb != 8) {
            std::fprintf(stderr, "M=8: %s nr=%d mb=%d\n",
                    native_plan_source_names(low_m).c_str(), low_m.nr,
                    low_m.mb);
            ++bad;
        }
        const native_plan_t large = planner.plan(problem(512, 4096, 4096));
        if (native_plan_source_names(large) != "table" || large.mb != 24) {
            std::fprintf(stderr, "M=512: %s mb=%d\n",
                    native_plan_source_names(large).c_str(), large.mb);
            ++bad;
        }
        return bad;
    }, "ZENDNNL_MATMUL_NATIVE_CONFIG and ZENDNNL_MATMUL_NATIVE_TUNING_FILE");
}

TEST(NativeConfigPlanner, RuleSwitchThroughTheOverride) {
    if (!has_isa()) GTEST_SKIP() << "the CPU lacks AVX512-BF16 or AVX512-VNNI";
    const UarchParams &u = native_plan_uarch();
    heuristic_params_t off;
    off.makespan = 0;
    const auto planner = make_native_planner("makespan=0", nullptr);
    ASSERT_TRUE(planner->has_sources());
    for (const bool bf16 : {true, false})
        for (const int M : {1, 32, 1031})
            for (const int N : {1536, 4096}) {
                const native_problem_t p = problem(M, N, 4096, bf16, 32);
                const native_plan_t q = planner->plan(p);
                EXPECT_TRUE(same_grid(q,
                        heuristic_plan(
                                p, native_team_uarch(u, native_hw(), 32), off)))
                        << "M=" << M << " N=" << N << " bf16=" << bf16;
                EXPECT_EQ(top_source(q), source_kind::override);
                EXPECT_EQ(native_plan_config_text(q), "makespan=0");
                EXPECT_EQ(validate_native_plan(q, p), nullptr);
            }
}

// A miss, a hit, another problem of one shape, and M on both sides of the
// cache's bound give the plan of the source.
TEST(NativeConfigCache, HitMissAndLargeM) {
    if (!has_isa()) GTEST_SKIP() << "the CPU lacks AVX512-BF16 or AVX512-VNNI";
    const UarchParams &u = detect_uarch();
    const native_problem_t a = problem(8, 4096, 4096);
    native_planner_t none(u, nullptr, nullptr, nullptr);
    EXPECT_TRUE(same_plan(none.plan(a), heuristic_plan(a, u, {})));

    native_planner_t planner(
            u, make_native_override_source("nr=16"), nullptr, nullptr);
    const native_plan_t miss = planner.plan(a);
    const native_plan_t hit = planner.plan(a);
    EXPECT_TRUE(same_plan(miss, hit));
    EXPECT_EQ(miss.nr, 16);
    EXPECT_EQ(top_source(miss), source_kind::override);
    native_problem_t b = a;
    b.has_bias = true;
    heuristic_params_t hp;
    hp.nr = 16;
    for (const native_problem_t &p :
            {b, problem(kNativePlanCacheMaxM + 1, 4096, 4096),
                    problem(kNativePlanCacheMaxM, 4096, 4096)})
        for (int pass = 0; pass < 2; ++pass) {
            const native_plan_t q = planner.plan(p);
            EXPECT_TRUE(same_grid(q, heuristic_plan(p, u, hp))) << p.M;
            EXPECT_EQ(top_source(q), source_kind::override) << p.M;
        }
}

TEST(NativeConfigCache, FullWindowsStayCorrect) {
    if (!has_isa()) GTEST_SKIP() << "the CPU lacks AVX512-BF16 or AVX512-VNNI";
    const UarchParams &u = detect_uarch();
    native_planner_t planner(
            u, make_native_override_source("nr=16"), nullptr, nullptr);
    heuristic_params_t hp;
    hp.nr = 16;
    std::vector<native_problem_t> problems;
    for (int M = 1; M <= 1000; ++M)
        for (int j = 1; j <= 20; ++j)
            problems.push_back(problem(M, 32 * j, 256));
    int wrong = 0;
    for (const native_problem_t &p : problems) {
        const native_plan_t q = planner.plan(p);
        wrong += !same_grid(q, heuristic_plan(p, u, hp))
                || top_source(q) != source_kind::override;
    }
    EXPECT_EQ(wrong, 0);
    for (const native_problem_t &p : problems) {
        const native_plan_t q = planner.plan(p);
        wrong += !same_grid(q, heuristic_plan(p, u, hp))
                || top_source(q) != source_kind::override;
    }
    EXPECT_EQ(wrong, 0);
}

TEST(NativeConfigCache, ConcurrentHits) {
    if (!has_isa()) GTEST_SKIP() << "the CPU lacks AVX512-BF16 or AVX512-VNNI";
    const UarchParams &u = detect_uarch();
    native_planner_t planner(u,
            make_native_override_source("m=1-256:nr=16;mb=24"), nullptr,
            nullptr);
    std::vector<native_problem_t> problems;
    std::vector<native_plan_t> expected;
    for (int M = 1; M <= 512; ++M) {
        problems.push_back(problem(M, 4096, 4096, M % 2 == 0, 24));
        heuristic_params_t hp;
        if (M <= 256)
            hp.nr = 16;
        else
            hp.mb = 24;
        expected.push_back(heuristic_plan(problems.back(), u, hp));
    }
    std::atomic<int> wrong {0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([&, t] {
            for (int round = 0; round < 4; ++round)
                for (size_t i = 0; i < problems.size(); ++i) {
                    const size_t at = (i + 64 * t) % problems.size();
                    if (!same_grid(planner.plan(problems[at]), expected[at]))
                        wrong.fetch_add(1);
                }
        });
    }
    for (std::thread &t : threads)
        t.join();
    EXPECT_EQ(wrong.load(), 0);
}

namespace {

using native_brgemm_test::route_kernel_rows;

/// Largest m such that every row count 1 .. m is in mask.
int full_rows(uint32_t mask) {
    int m = 0;
    while (m < 32 && ((mask >> m) & 1u) != 0)
        ++m;
    return m;
}

} // namespace

TEST(NativeConfigRegistry, MatchesTheSelectors) {
    const native_kernel_registry_t &r = native_kernel_registry();
    const UarchParams &u = detect_uarch();
    // Tiles of 64 and 128 columns run the nr 32 kernels slab by slab.
    for (const int nr : {16, 32, 64, 128}) {
        const native_kernel_caps_t *c = r.caps(native_kernel_kind_t::bf16, nr);
        if (!u.avx512bf16) {
            EXPECT_EQ(c, nullptr);
            EXPECT_EQ(r.table<native_kernel_kind_t::bf16>(nr), nullptr);
            continue;
        }
        ASSERT_NE(c, nullptr) << nr;
        for (int mr = 1; mr <= 12; ++mr)
            EXPECT_EQ(r.table<native_kernel_kind_t::bf16>(nr)[mr],
                    select_bf16_brgemm_tall_kernel(mr,
                            native_tile_slab_cols(
                                    native_kernel_kind_t::bf16, nr)))
                    << nr << " " << mr;
        const int max_mr
                = full_rows(route_kernel_rows(native_route_t::bf16, nr));
        EXPECT_EQ(c->max_mr, max_mr);
        EXPECT_TRUE(r.covers(native_kernel_kind_t::bf16, max_mr, nr));
        EXPECT_FALSE(r.covers(native_kernel_kind_t::bf16, max_mr + 1, nr));
        EXPECT_EQ(c->int8_schemes, 0u);
    }
    // The INT8, INT4 and FP32 tiles of 64 and 128 columns too, with the rows
    // and the schemes of the slab.
    for (const int nr : {16, 32, 64, 128}) {
        const int nv = std::min(nr, 32) / 16;
        const native_kernel_caps_t *c = r.caps(native_kernel_kind_t::int8, nr);
        if (!u.avx512vnni) {
            EXPECT_EQ(c, nullptr);
            continue;
        }
        ASSERT_NE(c, nullptr) << nr;
        EXPECT_EQ(c->max_mr,
                full_rows(route_kernel_rows(native_route_t::s8_channel, nr)));
        EXPECT_EQ(c->max_mr, native_int8_ukernel_max_mr(nv));
        // The per-channel kernels serve per-channel calls, the group kernels
        // per-group calls.
        const native_kernel_caps_t *g = r.caps(native_kernel_kind_t::int8, nr,
                native_int8_scheme_t::per_group);
        ASSERT_NE(g, nullptr) << nr;
        EXPECT_EQ(r.caps(native_kernel_kind_t::int8, nr,
                          native_int8_scheme_t::per_channel),
                c);
        EXPECT_EQ(g->max_mr, native_int8_group_ukernel_max_mr(nv));
        for (const native_kernel_caps_t *k : {c, g}) {
            const native_int8_scheme_t s = k == c
                    ? native_int8_scheme_t::per_channel
                    : native_int8_scheme_t::per_group;
            EXPECT_TRUE(k->serves(s)) << nr;
            EXPECT_FALSE(k->serves(k == c ? native_int8_scheme_t::per_group
                                          : native_int8_scheme_t::per_channel))
                    << nr;
            EXPECT_TRUE(r.covers(native_kernel_kind_t::int8, k->max_mr, nr, s))
                    << nr;
            EXPECT_FALSE(
                    r.covers(native_kernel_kind_t::int8, k->max_mr + 1, nr, s))
                    << nr;
            EXPECT_FALSE(r.covers(native_kernel_kind_t::int8, 0, nr, s)) << nr;
        }
    }
    // The s4 group kernels, both orders, serve per-group calls.
    for (const int nr : {16, 32, 64, 128}) {
        const int nv = std::min(nr, 32) / 16;
        const native_kernel_caps_t *c = r.caps(native_kernel_kind_t::int4, nr);
        if (!u.avx512vnni) {
            EXPECT_EQ(c, nullptr);
            continue;
        }
        ASSERT_NE(c, nullptr) << nr;
        EXPECT_EQ(c->max_mr, native_int4_group_ukernel_max_mr(nv));
        for (int mr = 1; mr <= c->max_mr; ++mr)
            for (const native_int8_order_t order : {native_int8_order_t::fused,
                         native_int8_order_t::reference})
                EXPECT_NE(select_native_int4_group_ukernel(
                                  native_format_t::s4, mr, nv, order),
                        nullptr)
                        << nr << " " << mr;
        EXPECT_TRUE(c->serves(native_int8_scheme_t::per_group)) << nr;
        EXPECT_FALSE(c->serves(native_int8_scheme_t::per_channel)) << nr;
        EXPECT_TRUE(r.covers(native_kernel_kind_t::int4, c->max_mr, nr)) << nr;
        EXPECT_FALSE(r.covers(native_kernel_kind_t::int4, c->max_mr + 1, nr))
                << nr;
        EXPECT_NE(r.caps(native_kernel_kind_t::int8, nr,
                          native_int8_scheme_t::per_group),
                c)
                << nr;
        EXPECT_EQ(r.caps(native_kernel_kind_t::int4, nr,
                          native_int8_scheme_t::per_group),
                c)
                << nr;
        // The kernels of one group over K serve {1, N} weight scales, 12
        // rows at either width.
        const native_kernel_caps_t *one = r.caps(native_kernel_kind_t::int4, nr,
                native_int8_scheme_t::per_channel);
        ASSERT_NE(one, nullptr) << nr;
        EXPECT_NE(one, c) << nr;
        EXPECT_EQ(one->kind, native_kernel_kind_t::int4) << nr;
        EXPECT_EQ(one->max_mr, native_int4_one_group_ukernel_max_mr(nv)) << nr;
        EXPECT_EQ(one->max_mr, 12) << nr;
        for (int mr = 1; mr <= one->max_mr; ++mr)
            for (const native_int8_order_t order : {native_int8_order_t::fused,
                         native_int8_order_t::reference})
                EXPECT_NE(select_native_int4_one_group_ukernel(
                                  native_format_t::s4, mr, nv, order),
                        nullptr)
                        << nr << " " << mr;
        EXPECT_TRUE(one->serves(native_int8_scheme_t::per_channel)) << nr;
        EXPECT_FALSE(one->serves(native_int8_scheme_t::per_group)) << nr;
        EXPECT_TRUE(r.covers(native_kernel_kind_t::int4, 12, nr,
                native_int8_scheme_t::per_channel))
                << nr;
        EXPECT_FALSE(r.covers(native_kernel_kind_t::int4, 13, nr,
                native_int8_scheme_t::per_channel))
                << nr;
        EXPECT_FALSE(r.covers(native_kernel_kind_t::int4, 0, nr,
                native_int8_scheme_t::per_channel))
                << nr;
        EXPECT_EQ(r.covers(native_kernel_kind_t::int4, 7, nr,
                          native_int8_scheme_t::per_group),
                c->max_mr >= 7)
                << nr;
        EXPECT_NE(r.caps(native_kernel_kind_t::int8, nr,
                          native_int8_scheme_t::per_channel),
                one)
                << nr;
    }
    // FP32 tiles of 16 or 32 columns, and of 32-column slabs, every row
    // count 1 .. 12.
    for (const int nr : {16, 32, 64, 128}) {
        const int nv = std::min(nr, 32) / 16;
        const native_kernel_caps_t *c = r.caps(native_kernel_kind_t::f32, nr);
        if (!u.avx512f) {
            EXPECT_EQ(c, nullptr);
            EXPECT_EQ(r.table<native_kernel_kind_t::f32>(nr), nullptr);
            continue;
        }
        ASSERT_NE(c, nullptr) << nr;
        for (int mr = 1; mr <= 12; ++mr)
            EXPECT_EQ(r.table<native_kernel_kind_t::f32>(nr)[mr],
                    select_native_fp32_ukernel(mr, nv))
                    << nr << " " << mr;
        EXPECT_EQ(c->max_mr,
                full_rows(route_kernel_rows(native_route_t::f32, nr)));
        EXPECT_EQ(c->max_mr, native_fp32_ukernel_max_mr(nv));
        EXPECT_EQ(c->max_mr, 12);
        EXPECT_TRUE(r.covers(native_kernel_kind_t::f32, 12, nr));
        EXPECT_FALSE(r.covers(native_kernel_kind_t::f32, 13, nr));
        EXPECT_FALSE(r.covers(native_kernel_kind_t::f32, 0, nr));
        EXPECT_EQ(c->int8_schemes, 0u);
    }
    for (const int nr : {48, 96, 256}) {
        EXPECT_EQ(r.caps(native_kernel_kind_t::bf16, nr), nullptr) << nr;
        EXPECT_EQ(r.caps(native_kernel_kind_t::int8, nr), nullptr) << nr;
        EXPECT_EQ(r.caps(native_kernel_kind_t::int4, nr), nullptr) << nr;
        EXPECT_EQ(r.caps(native_kernel_kind_t::f32, nr), nullptr) << nr;
        EXPECT_EQ(r.table<native_kernel_kind_t::bf16>(nr), nullptr) << nr;
        EXPECT_EQ(r.table<native_kernel_kind_t::f32>(nr), nullptr) << nr;
    }
    // A tile of several slabs has the caps of its slab, and for INT8 and
    // INT4 those of each scheme.
    const auto same_caps = [](const native_kernel_caps_t *slab,
                                   const native_kernel_caps_t *c, int nr) {
        ASSERT_EQ(c == nullptr, slab == nullptr) << nr;
        if (slab == nullptr) return;
        EXPECT_EQ(c->nr, nr);
        EXPECT_EQ(c->kind, slab->kind) << nr;
        EXPECT_EQ(c->max_mr, slab->max_mr) << nr;
        EXPECT_EQ(c->int8_schemes, slab->int8_schemes) << nr;
    };
    for (const native_kernel_kind_t kind :
            {native_kernel_kind_t::bf16, native_kernel_kind_t::int8,
                    native_kernel_kind_t::f32, native_kernel_kind_t::int4,
                    native_kernel_kind_t::f16, native_kernel_kind_t::f16_ph}) {
        const int slab = native_slab_cols(kind);
        EXPECT_EQ(slab, kind == native_kernel_kind_t::f16_ph ? 64 : 32);
        for (int nr = 2 * slab; nr <= kNativeMaxTileCols; nr *= 2) {
            EXPECT_EQ(native_tile_slab_cols(kind, nr), slab);
            same_caps(r.caps(kind, slab), r.caps(kind, nr), nr);
            for (const native_int8_scheme_t scheme :
                    {native_int8_scheme_t::per_channel,
                            native_int8_scheme_t::per_group})
                same_caps(r.caps(kind, slab, scheme), r.caps(kind, nr, scheme),
                        nr);
        }
        EXPECT_EQ(native_tile_slab_cols(kind, 16), 16);
    }
    EXPECT_FALSE(r.covers(native_kernel_kind_t::int8, 0, 16));
    if (u.avx512bf16 && u.avx512vnni) {
        EXPECT_EQ(route_kernel_rows(native_route_t::bf16, 16), 0x3fu);
        EXPECT_EQ(route_kernel_rows(native_route_t::bf16, 32), 0xfffu);
        EXPECT_EQ(r.caps(native_kernel_kind_t::int8, 16)->max_mr, 12);
        EXPECT_EQ(r.caps(native_kernel_kind_t::int8, 32)->max_mr, 12);
    }
}

// The CPU's topology and the L3 domain the built-in plan uses: for a default
// team the process's CPU set holds, the physical cores of one L3 of those
// CPUs when the topology gives them, else those cores as one domain, else
// the family's; for another team, the machine's.
TEST(NativeConfigHw, Probe) {
    const UarchParams &u = detect_uarch();
    const native_hw_t &hw = native_hw();
    const UarchParams &plan = native_plan_uarch();
    const int domain = plan.l3_domain_cores > 0 ? plan.l3_domain_cores
                                                : plan.family_l3_cores;
    EXPECT_EQ(hw.uarch.l2_bytes, u.l2_bytes);
    EXPECT_GT(hw.logical_cpus, 0);
#if !defined(_WIN32)
    if (hw.smt > 0) { EXPECT_EQ(hw.physical_cores, hw.logical_cpus / hw.smt); }
#endif
    EXPECT_EQ(u.l3_domain_cores, 0);
    const int team = zendnnl::lowoha::thread_guard::max_threads();
    if (hw.cpuset_cpus > 0 && team <= hw.cpuset_cpus) {
        const bool set = hw.cpuset_l3_threads > 0;
        const int threads = set ? hw.cpuset_l3_threads : hw.l3_domain_threads;
        const int smt = std::max(
                1, set && hw.cpuset_smt > 0 ? hw.cpuset_smt : hw.smt);
        const int cores
                = hw.cpuset_cores > 0 ? hw.cpuset_cores : hw.physical_cores;
        EXPECT_EQ(plan.physical_cores, native_hw_team_cores(hw, team));
        EXPECT_EQ(plan.l3_domain_cores,
                threads > 0 ? std::max(1, threads / smt) : std::max(0, cores));
    } else {
        EXPECT_EQ(plan.physical_cores, std::max(0, hw.physical_cores));
        EXPECT_EQ(plan.l3_domain_cores,
                hw.l3_domain_threads > 0
                        ? std::max(
                                  1, hw.l3_domain_threads / std::max(1, hw.smt))
                        : 0);
    }
    EXPECT_GE(domain, 1);
    EXPECT_EQ(plan.family_l3_cores, u.family_l3_cores);
    EXPECT_EQ(plan.l1d_bytes, u.l1d_bytes);
    EXPECT_EQ(plan.l2_bytes, u.l2_bytes);
    EXPECT_EQ(plan.l3_domain_bytes, u.l3_detected ? u.l3_domain_bytes : 0);
    EXPECT_EQ(native_plan_uarch(test_hw()).l3_domain_cores, 8);
}

namespace {

const char *key_type_name(native_key_type_t t) {
    switch (t) {
        case native_key_type_t::int32: return "int";
        case native_key_type_t::int64: return "int64";
        case native_key_type_t::boolean: return "bool";
        case native_key_type_t::cw_list: return "list";
        default: return "enum";
    }
}

/// The INT8 schemes of a mask of native_int8_scheme_bit.
json scheme_names(uint8_t mask) {
    json names = json::array();
    for (const native_int8_scheme_t s : {native_int8_scheme_t::per_channel,
                 native_int8_scheme_t::per_group}) {
        if ((mask & native_int8_scheme_bit(s)) != 0)
            names.push_back(native_int8_scheme_name(s));
    }
    return names;
}

/// The name of a family's instruction set, as the schema names the CPU's;
/// AVX-512 F for the base set.
const char *isa_name(native_isa_t isa) {
    switch (isa) {
        case native_isa_t::base: return "avx512f";
        case native_isa_t::avx512_bf16: return "avx512bf16";
        case native_isa_t::avx512_vnni: return "avx512vnni";
        case native_isa_t::avx512_fp16: return "avx512fp16";
    }
    return "";
}

json cw_widths(int64_t mask) {
    json widths = json::array();
    if ((mask & kNativeInt8Cw32) != 0) widths.push_back(32);
    if ((mask & kNativeInt8Cw16) != 0) widths.push_back(16);
    return widths;
}

/// The schema of key k: its type, legal values and default, the problems
/// and INT8 schemes it applies to, and its effect on the output bits.
nlohmann::ordered_json key_json(const native_config_key_t &k) {
    const key_doc_t *d = key_doc(k);
    nlohmann::ordered_json j;
    j["name"] = k.name;
    j["type"] = key_type_name(k.type);
    if (d == nullptr) return j;
    const int64_t builtin = d->value(heuristic_params_t {});
    switch (k.type) {
        case native_key_type_t::int32:
        case native_key_type_t::int64: {
            int64_t text_value = 0;
            if (native_text_int64(d->builtin, text_value)) {
                j["default"] = builtin;
            } else {
                j["default"] = d->builtin;
                j["auto"] = builtin;
            }
            if (k.pow2) {
                json values = json::array();
                for (int64_t v = k.min; v <= k.max; v *= 2)
                    values.push_back(v);
                j["values"] = values;
            } else {
                j["min"] = k.min;
                j["max"] = k.max;
                if (k.step > 1) j["multiple_of"] = k.step;
            }
            break;
        }
        case native_key_type_t::boolean: j["default"] = builtin != 0; break;
        case native_key_type_t::cw_list:
            j["default"] = cw_widths(builtin);
            j["values"] = cw_widths(kNativeInt8CwAll);
            j["must_contain"] = json::array({16});
            break;
        default:
            j["default"] = d->builtin;
            j["values"] = native_brgemm_test::native_enum_values(k.type);
            break;
    }
    j["applies"] = (d->families & ~kFloatFamilies) == 0 ? "bf16"
            : (d->families & ~kInt8Families) == 0       ? "int8"
                                                        : "both";
    j["int8_schemes"] = scheme_names(
            (d->families & kInt8Families) == 0 ? 0 : k.int8_schemes);
    json families = json::array();
    for (const native_family_desc_t &f : kNativeFamilies)
        if ((d->families & (1u << static_cast<int>(f.id))) != 0)
            families.push_back(f.name);
    j["families"] = families;
    j["bits"] = d->same_bits ? "same" : "changes";
    j["kind"] = d->pin ? "pin" : "param";
    return j;
}

/// The fields a [MATMUL.NATIVE_BRGEMM] line prints, each for some calls:
/// the call, the plan, the call's choices that are not plan fields (gemv,
/// int8_dq, direct, dequant_bias, wei, order, team, padded_n, pairing,
/// gemv_threads, gemv_blocks) and the plan's provenance (source, cfg).
const char *const kPlanLineFields[] = {"M", "N", "K", "pack_nr", "nr", "mb",
        "kc", "kernels", "tiles", "threads", "col_groups", "unit_tiles", "nb",
        "domain_threads", "transA", "gemv", "mr", "row_unit", "traversal",
        "sb_blocks", "int8_rows", "int8_cw", "int8_dq", "int8_wide", "int8_src",
        "int8_scheme", "direct", "wei", "gs", "order", "pass_budget",
        "int8_pass", "dequant_bias", "copy_block", "source", "cfg", "team",
        "padded_n", "pairing", "gemv_threads", "gemv_blocks"};

/// The values of the plan line's gemv field: the GEMV kernels an M = 1 call
/// runs on, by its type, and none for a call on the tiles.
/// The gemv values of the plan line: none, then the GEMV kernels' names of
/// the routes (native_route_desc_t::gemv), those of the float routes first,
/// each once, in route order.
std::vector<std::string> plan_line_gemv() {
    std::vector<std::string> names = {"none"};
    for (const bool rows : {true, false})
        for (const native_route_desc_t &r : kNativeRoutes)
            if ((r.cls == native_route_class_t::rows) == rows
                    && std::find(names.begin(), names.end(), r.gemv)
                            == names.end())
                names.push_back(r.gemv);
    return names;
}

/// What the planner reads and offers on this build and CPU: the config keys,
/// the match keys, rule features and comparisons, the formats with their
/// routes and the families, the kernels of each route (k_unit their family's
/// k_step), the hardware and what the plan reads of it (uarch), this
/// CPU's value of every hardware key (hw_match), and the fields of the plan
/// line and the values of its gemv field.
nlohmann::ordered_json schema_json() {
    const native_hw_t &hw = native_hw();
    const UarchParams &u = native_plan_uarch();
    nlohmann::ordered_json doc;
    doc["format"] = "zendnnl-native-brgemm-schema";
    doc["version"] = 1;
    json isa = json::array();
    for (const char *f : kNativeIsaNames) {
        const std::string name = f;
        if ((name == "avx512f" && hw.uarch.avx512f)
                || (name == "avx512bf16" && hw.uarch.avx512bf16)
                || (name == "avx512vnni" && hw.uarch.avx512vnni)
                || (name == "avx512fp16" && hw.uarch.avx512fp16))
            isa.push_back(name);
    }
    doc["hw"] = {{"vendor", hw.vendor}, {"family", hw.family},
            {"model", hw.model}, {"stepping", hw.stepping}, {"isa", isa},
            {"l1d_kib", hw.uarch.l1d_bytes / 1024},
            {"l2_kib", hw.uarch.l2_bytes / 1024},
            {"l3_kib", hw.uarch.l3_domain_bytes / 1024},
            {"logical_cpus", hw.logical_cpus}, {"smt", hw.smt},
            {"physical_cores", hw.physical_cores},
            {"l3_domain_threads", hw.l3_domain_threads},
            {"cpuset_cpus", hw.cpuset_cpus}, {"cpuset_cores", hw.cpuset_cores},
            {"cpuset_l3_cores", native_plan_uarch(hw).l3_domain_cores},
            {"domain_assumed", native_plan_domain_assumed(hw)},
            {"place_cores", hw.place_cores}};
    json accel_ops = json::array();
    for (int i = 0; i < kNativeAccelOps; ++i)
        if ((hw.accel.ops & (1u << i)) != 0)
            accel_ops.push_back(kNativeAccelOpNames[i]);
    doc["hw"]["accel"] = {{"version", hw.accel.version}, {"ops", accel_ops},
            {"tiles", hw.accel.tiles}, {"tile_rows", hw.accel.tile_rows},
            {"row_bytes", hw.accel.row_bytes},
            {"scale_groups", hw.accel.scale_groups},
            {"os_ready", hw.accel.os_ready}};
    nlohmann::ordered_json op_k = nlohmann::ordered_json::object();
    for (int i = 0; i < kNativeAccelOps; ++i)
        op_k[kNativeAccelOpNames[i]] = hw.accel.op_k[i];
    doc["hw"]["accel"]["op_k"] = op_k;
    nlohmann::ordered_json dot = nlohmann::ordered_json::object();
    for (int i = 0; i < kNativeDotPaths; ++i)
        dot[kNativeDotPathNames[i]]
                = {{"ipc", u.dot[i].ipc}, {"latency", u.dot[i].latency},
                        {"chains", native_dot_chains(u.dot[i])}};
    doc["uarch"] = {{"l1d_bytes", u.l1d_bytes}, {"l2_bytes", u.l2_bytes},
            {"l3_bytes", u.l3_domain_bytes}, {"num_cores", u.num_cores},
            {"family_l3_cores", u.family_l3_cores},
            {"l3_domain_cores", u.l3_domain_cores},
            {"physical_cores", u.physical_cores}, {"fma_ports", u.fma_ports},
            {"avx512f", u.avx512f}, {"avx512bf16", u.avx512bf16},
            {"avx512vnni", u.avx512vnni}, {"avx512fp16", u.avx512fp16},
            {"dot", dot},
            {"dot_source",
                    kNativeDotSourceNames[static_cast<int>(u.dot_source)]},
            {"mem_cycles", u.mem_cycles}, {"stream_cycles", u.stream_cycles},
            {"priced", native_dot_prices(u)}};
    for (const native_uarch_flag_desc_t &f : kNativeUarchFlags)
        doc["uarch"][f.name] = native_has_flag(u.flags, f.id);
    const native_accel_terms_t &a = native_plan_accel();
    nlohmann::ordered_json accel_rate = nlohmann::ordered_json::object();
    for (int i = 0; i < kNativeAccelOps; ++i)
        accel_rate[kNativeAccelOpNames[i]] = a.rate[i];
    doc["uarch"]["accel"] = {{"rate", accel_rate}, {"latency", a.latency},
            {"drain", a.drain}, {"panel", a.panel}, {"session", a.session},
            {"smt_pct", a.smt_pct}, {"priced", a.priced()}};
    doc["hw_match"] = nlohmann::ordered_json::parse(
            native_brgemm_test::hw_match_text(hw));

    size_t count = 0;
    const native_config_key_t *keys = native_config_keys(count);
    nlohmann::ordered_json key_list = nlohmann::ordered_json::array();
    for (size_t i = 0; i < count; ++i)
        key_list.push_back(key_json(keys[i]));
    doc["keys"] = key_list;

    nlohmann::ordered_json match = nlohmann::ordered_json::object();
    const std::vector<std::vector<std::string>> named = {
            {std::begin(kNativeDtypeNames), std::end(kNativeDtypeNames)},
            {std::begin(kNativeSrcNames), std::end(kNativeSrcNames)},
            {std::begin(kNativeDstNames), std::end(kNativeDstNames)},
            {std::begin(kNativeEpilogueNames), std::end(kNativeEpilogueNames)},
            {std::begin(kNativeInt8SchemeNames),
                    std::end(kNativeInt8SchemeNames)}};
    for (int i = 0; i < static_cast<int>(std::size(kNativeMatchKeys)); ++i) {
        if (i < kNativeNumericMatchKeys)
            match[kNativeMatchKeys[i]] = "range";
        else if (i < kNativeNumericMatchKeys + kNativeNamedMatchKeys)
            match[kNativeMatchKeys[i]] = named[i - kNativeNumericMatchKeys];
        else
            match[kNativeMatchKeys[i]] = "bool";
    }
    doc["match_keys"] = match;
    doc["features"] = std::vector<std::string>(
            std::begin(kNativeRuleFeatures), std::end(kNativeRuleFeatures));
    doc["rule_ops"] = std::vector<std::string>(
            std::begin(kNativeRuleOps), std::end(kNativeRuleOps));

    // The formats, each with its routes, and the families of the tables
    // (native_format.hpp), then the registry's kernels of each route.
    const char *const route_classes[] = {"rows", "channel", "group"};
    nlohmann::ordered_json formats = nlohmann::ordered_json::array();
    for (const native_format_desc_t &f : kNativeFormats) {
        // The position of a route among its format's routes, which names
        // the vec route each route computes (native_route_base).
        const auto position = [&f](native_route_t id) {
            int n = 0;
            for (const native_route_desc_t &r : kNativeRoutes) {
                if (r.id == id) return n;
                n += r.format == f.id ? 1 : 0;
            }
            return -1;
        };
        nlohmann::ordered_json routes = nlohmann::ordered_json::array();
        for (const native_route_desc_t &route : kNativeRoutes)
            if (route.format == f.id)
                routes.push_back({{"family", native_family(route.family).name},
                        {"int8_schemes", scheme_names(route.schemes)},
                        {"class", route_classes[static_cast<int>(route.cls)]},
                        {"priced", route.priced}, {"gemv", route.gemv},
                        {"rows",
                                kNativeRowsNames[static_cast<int>(
                                        native_route_leaves(route.id))]},
                        {"base", position(native_route_base(route.id))}});
        // The bytes of one weight scale of each type the format takes.
        std::vector<int> scale_bytes;
        for (unsigned i = 0; i < 8 * sizeof(f.contract.scale_types); ++i) {
            if ((f.contract.scale_types & (1u << i)) == 0) continue;
            const int b = static_cast<int>(
                    native_scale_bytes(static_cast<native_scale_t>(i)));
            if (std::find(scale_bytes.begin(), scale_bytes.end(), b)
                    == scale_bytes.end())
                scale_bytes.push_back(b);
        }
        std::sort(scale_bytes.begin(), scale_bytes.end());
        formats.push_back({{"name", f.name},
                {"elem_bits", f.geometry.elem_bits},
                {"k_per_word", f.geometry.k_per_word},
                {"planes", f.geometry.planes},
                {"src_bits", f.contract.src_bits}, {"quantized", f.quantized()},
                {"grouped",
                        (native_type_bit(f.wei_dt) & kNativeGroupedTypes) != 0},
                {"scale_bytes", scale_bytes}, {"routes", routes}});
    }
    doc["formats"] = formats;
    // The GGML formats, each over its storage format, planned by its family.
    nlohmann::ordered_json ggml = nlohmann::ordered_json::array();
    for (const native_ggml_desc_t &g : kNativeGgmlFormats)
        ggml.push_back({{"name", g.name}, {"id", static_cast<int>(g.id)},
                {"storage", native_format(g.storage).name}, {"family", g.name},
                {"block", g.contract.block_k}, {"group", g.contract.group_k},
                {"scale_bytes", native_scale_bytes(g.contract.scale)},
                {"offset",
                        g.contract.offset == native_offset_t::none ? "none"
                                                                   : "f32"}});
    doc["ggml"] = ggml;
    nlohmann::ordered_json families = nlohmann::ordered_json::array();
    for (const native_family_desc_t &f : kNativeFamilies) {
        const native_family_engine_t &e = native_family_engine(f.id);
        json ops = json::array();
        for (int i = 0; i < kNativeAccelOps; ++i)
            if ((e.accel_ops & (1u << i)) != 0)
                ops.push_back(kNativeAccelOpNames[i]);
        families.push_back({{"name", f.name}, {"isa", isa_name(f.isa)},
                {"k_step", f.k_step}, {"k_block", f.k_block},
                {"slab_cols", native_slab_cols(f.id)},
                {"operand_bits", f.operand_bits},
                {"vector_cols", f.vector_cols},
                {"path", kNativeDotPathNames[static_cast<int>(f.path)]},
                {"engine", kNativeEngineNames[static_cast<int>(e.engine)]},
                {"acc", kNativeAccHomeNames[static_cast<int>(e.acc)]},
                {"a_layout", kNativeALayoutNames[static_cast<int>(e.a_layout)]},
                {"accel_ops", ops},
                {"row_groups_any_team", native_row_groups_any_shape(f.id)}});
    }
    doc["families"] = families;
    nlohmann::ordered_json kernels = nlohmann::ordered_json::array();
    for (const native_kernel_caps_t &c : native_kernel_registry().all())
        kernels.push_back({{"kind", native_family(c.kind).name}, {"nr", c.nr},
                {"mr_mask", route_kernel_rows(c.route, c.nr)},
                {"max_mr", c.max_mr}, {"k_unit", native_family(c.kind).k_step},
                {"int8_schemes", scheme_names(c.int8_schemes)},
                {"engine", kNativeEngineNames[static_cast<int>(c.engine)]},
                {"tile_mt", c.tile_mt}, {"tile_nt", c.tile_nt}});
    doc["kernels"] = kernels;
    // The wide calls of the per-channel INT8 tile: their columns, two pack
    // blocks under one broadcast of each source quad, and the rows of the
    // kernels of that width.
    doc["int8_wide"] = {{"cols", kNativeInt8WideCols},
            {"max_mr", native_int8_ukernel_max_mr(kNativeInt8WideNv)}};
    // The quantizers of a source the INT8 tile region runs: a build without
    // them quantizes there per token alone, on the per-channel s8 and the s4
    // routes, of a weight of no GGML format.
    nlohmann::ordered_json src_quants = nlohmann::ordered_json::array();
    for (const native_src_quant_desc_t &q : kNativeSrcQuants)
        src_quants.push_back({{"name", q.name}, {"grouped", q.grouped},
                {"zero_points", q.zero_points}});
    doc["src_quants"] = src_quants;
    // The items of a version 3 file's uarch block: per path its fields, then
    // the memory terms, which a file gives both of, the items of the
    // machine's identity (0 or 1 each), the accel terms (a rate per op,
    // "accel_<op>_rate", and the other terms) and the hardware keys the
    // model binds to.
    const nlohmann::ordered_json cycles
            = {{"min", 1}, {"max", kNativeUarchMaxCycles}, {"whole", true}};
    std::vector<std::string> flags;
    for (const native_uarch_flag_desc_t &f : kNativeUarchFlags)
        flags.push_back(f.name);
    nlohmann::ordered_json memory = nlohmann::ordered_json::object();
    for (const char *k : kNativeUarchMemoryKeys)
        memory[k] = cycles;
    nlohmann::ordered_json accel_terms = nlohmann::ordered_json::object();
    for (size_t i = 0; i < std::size(kNativeUarchAccelKeys); ++i)
        accel_terms[std::string("accel_") + kNativeUarchAccelKeys[i]] = {
                {"min", 1}, {"max", kNativeUarchAccelMax[i]}, {"whole", true}};
    const nlohmann::ordered_json accel_items
            = {{"ops",
                       std::vector<std::string>(std::begin(kNativeAccelOpNames),
                               std::end(kNativeAccelOpNames))},
                    {"rate", {{"above", 0}, {"max", kNativeUarchMaxIpc}}},
                    {"terms", accel_terms}};
    const nlohmann::ordered_json uarch_keys = {
            {"paths",
                    std::vector<std::string>(std::begin(kNativeDotPathNames),
                            std::end(kNativeDotPathNames))},
            {"path_fields",
                    {{"ipc", {{"above", 0}, {"max", kNativeUarchMaxIpc}}},
                            {"lat",
                                    {{"min", 1},
                                            {"max", kNativeUarchMaxLatency},
                                            {"whole", true}}},
                            {"chains",
                                    {{"min", 1}, {"max", kNativeUarchMaxChains},
                                            {"whole", true}}}}},
            {"memory", memory}, {"flags", flags}, {"accel", accel_items},
            {"hardware",
                    std::vector<std::string>(
                            std::begin(kNativeModelHardwareKeys),
                            std::end(kNativeModelHardwareKeys))}};
    doc["tuning_file"] = {{"format", kNativeTuningFormat},
            {"version", kNativeTuningVersion},
            {"versions",
                    std::vector<int64_t>(std::begin(kNativeTuningVersions),
                            std::end(kNativeTuningVersions))},
            {"hardware_keys",
                    std::vector<std::string>(std::begin(kNativeHardwareKeys),
                            std::end(kNativeHardwareKeys))},
            {"isa",
                    std::vector<std::string>(std::begin(kNativeIsaNames),
                            std::end(kNativeIsaNames))},
            {"uarch_keys", uarch_keys}};
    doc["plan_line"] = std::vector<std::string>(
            std::begin(kPlanLineFields), std::end(kPlanLineFields));
    doc["plan_line_gemv"] = plan_line_gemv();
    return doc;
}

/// The fields of each [MATMUL.NATIVE_BRGEMM] line of text, in order, each a
/// name and its value; a token without '=' is a name with no value.
std::vector<std::vector<std::pair<std::string, std::string>>> plan_line_fields(
        const std::string &text) {
    const std::string tag = "[MATMUL.NATIVE_BRGEMM] ";
    std::vector<std::vector<std::pair<std::string, std::string>>> lines;
    for (size_t at = text.find(tag); at != std::string::npos;
            at = text.find(tag, at + 1)) {
        const size_t from = at + tag.size();
        const size_t end = text.find('\n', from);
        std::istringstream line(
                text.substr(from, end == std::string::npos ? end : end - from));
        std::vector<std::pair<std::string, std::string>> fields;
        for (std::string token; line >> token;) {
            const size_t eq = token.find('=');
            fields.emplace_back(token.substr(0, eq),
                    eq == std::string::npos ? "" : token.substr(eq + 1));
        }
        lines.push_back(fields);
    }
    return lines;
}

/// One native call whose plan line names some of kPlanLineFields: groups
/// is the weight scale groups along K of an s8 or s4 weight (0: one scale
/// per column), src_groups gives a dynamic source {M, groups} scales.
struct line_call_t {
    const char *what;
    data_type_t dt; ///< the weight's type
    int M, N, K;
    int groups = 0;
    bool src_groups = false;
    mm::matmul_gated_act_t gated = mm::matmul_gated_act_t::none;
};

status_t run_line_call(const line_call_t &l) {
    namespace nt = native_brgemm_test;
    const bool int8 = l.dt == data_type_t::s8 || l.dt == data_type_t::s4;
    const bool own = l.dt == data_type_t::f16 || l.dt == data_type_t::f32;
    const data_type_t src_dt = own ? l.dt : data_type_t::bf16;
    const int G = std::max(1, l.groups);
    nt::call_t c;
    c.M = l.M;
    c.N = l.N;
    c.K = l.K;
    c.transB = true;
    c.gated = l.gated;
    const nt::buffer_t src = nt::random_buffer(
            src_dt, static_cast<size_t>(l.M) * l.K, 11, -1.0f, 1.0f);
    const nt::buffer_t wei = l.dt == data_type_t::s4
            ? nt::random_buffer(data_type_t::u8,
                      native_raw_weight_bytes(l.dt, l.K, l.N, l.K, true), 12, 0,
                      255)
            : nt::random_buffer(
                      l.dt, static_cast<size_t>(l.N) * l.K, 12, -1.0f, 1.0f);
    const nt::buffer_t wei_scale = nt::random_buffer(
            data_type_t::f32, static_cast<size_t>(G) * l.N, 13, 0.002f, 0.01f);
    const nt::buffer_t src_scale = nt::make_buffer(
            static_cast<size_t>(l.M) * (l.src_groups ? G : 1) * sizeof(float));
    const nt::buffer_t dst = nt::make_buffer(
            static_cast<size_t>(l.M) * c.out_cols() * nt::dt_bytes(src_dt));
    c.src = src.get();
    c.wei = wei.get();
    c.dst = dst.get();
    mm::matmul_params &p = c.params;
    p.dtypes.src = src_dt;
    p.dtypes.wei = l.dt;
    p.dtypes.dst = src_dt;
    p.num_threads = 4;
    p.weight_cache_type = 1;
    p.lowoha_algo = zendnnl::common::matmul_algo_t::native_brgemm_blocked;
    if (int8) {
        p.dtypes.compute = data_type_t::s8;
        p.dynamic_quant = true;
        auto &q = p.quant_params;
        q.wei_scale.buff = wei_scale.get();
        q.wei_scale.dt = data_type_t::f32;
        q.wei_scale.dims = {l.groups > 0 ? l.groups : 1, l.N};
        q.src_scale.buff = src_scale.get();
        q.src_scale.dt = data_type_t::f32;
        q.src_scale.dims = {l.M, l.src_groups ? G : 1};
    }
    return nt::run_matmul(c);
}

} // namespace

// Prints the schema between two marker lines, which delimit it for a parser
// of the test output.
TEST(NativeConfigSchema, SchemaDump) {
    const std::string text = schema_json().dump(2);
    std::cout << "BEGIN NATIVE TUNING SCHEMA\n"
              << text << "\nEND NATIVE TUNING SCHEMA" << std::endl;
    const json doc = json::parse(text, nullptr, false);
    ASSERT_FALSE(doc.is_discarded());
    EXPECT_EQ(doc.at("format"), "zendnnl-native-brgemm-schema");
    EXPECT_EQ(doc.at("version"), 1);
    const native_hw_t &hw = native_hw();
    EXPECT_EQ(doc.at("hw").at("vendor"), hw.vendor);
    EXPECT_EQ(doc.at("hw").at("smt"), hw.smt);
    EXPECT_EQ(doc.at("hw").at("cpuset_cpus"), hw.cpuset_cpus);
    EXPECT_EQ(doc.at("hw").at("cpuset_cores"), hw.cpuset_cores);
    EXPECT_EQ(doc.at("hw").at("cpuset_l3_cores"),
            native_plan_uarch(hw).l3_domain_cores);
    EXPECT_EQ(
            doc.at("hw").at("domain_assumed"), native_plan_domain_assumed(hw));
    EXPECT_EQ(doc.at("hw").at("place_cores"), json(hw.place_cores));
    EXPECT_EQ(doc.at("uarch").at("l2_bytes"), detect_uarch().l2_bytes);
    EXPECT_EQ(doc.at("uarch").at("family_l3_cores"),
            detect_uarch().family_l3_cores);
    EXPECT_EQ(doc.at("uarch").at("l3_domain_cores"),
            native_plan_uarch().l3_domain_cores);
    EXPECT_EQ(doc.at("uarch").at("physical_cores"),
            native_plan_uarch().physical_cores);
    size_t count = 0;
    const native_config_key_t *keys = native_config_keys(count);
    const json &k = doc.at("keys");
    ASSERT_EQ(k.size(), count);
    for (size_t i = 0; i < count; ++i)
        EXPECT_EQ(k[i].at("name"), keys[i].name);
    const auto key = [&k](const std::string &name) -> const json & {
        for (const json &e : k)
            if (e.at("name") == name) return e;
        static const json none = json::object();
        return none;
    };
    EXPECT_EQ(key("nr").value("default", json()), "auto");
    EXPECT_EQ(key("nr").value("auto", json()), 0);
    EXPECT_EQ(
            key("nr").value("values", json()), json::array({16, 32, 64, 128}));
    EXPECT_EQ(key("col_groups").value("auto", json()), -1);
    EXPECT_EQ(key("schedule").value("values", json()),
            json::array({"auto", "slice", "row_groups", "blocks"}));
    EXPECT_EQ(key("unit_tiles").value("auto", json()), 0);
    EXPECT_EQ(key("nb").value("auto", json()), 0);
    EXPECT_EQ(key("nb").value("multiple_of", json()), 16);
    EXPECT_EQ(key("nb").value("applies", json()), "both");
    EXPECT_EQ(key("row_split").value("default", json()), true);
    EXPECT_EQ(key("min_pass_k").value("multiple_of", json()), 2);
    EXPECT_EQ(key("min_pass_k").value("applies", json()), "both");
    // The families a key applies to, next to its INT8 schemes.
    EXPECT_EQ(key("nb").value("families", json()),
            json::array({"bf16", "int8", "f32", "int4", "f16", "f16_ph"}));
    EXPECT_EQ(key("kc").value("families", json()),
            json::array({"bf16", "f32", "f16", "f16_ph"}));
    EXPECT_EQ(key("kc").value("int8_schemes", json()), json::array());
    EXPECT_EQ(key("int4_l1_pct").value("families", json()),
            json::array({"int4"}));
    EXPECT_EQ(key("bf16_traversal").value("families", json()),
            json::array({"bf16"}));
    EXPECT_EQ(key("f16_wide_min_m").value("families", json()),
            json::array({"f16", "f16_ph"}));
    EXPECT_EQ(key("int4_l1_pct").value("int8_schemes", json()),
            json::array({"per_group"}));
    EXPECT_EQ(key("int8_cw").value("default", json()), json::array({32, 16}));
    EXPECT_EQ(key("int8_cw").value("must_contain", json()), json::array({16}));
    EXPECT_EQ(key("bias_in_dequant").value("bits", json()), "changes");
    // The keys of an M = 1 call apply to every family and keep the bits.
    EXPECT_EQ(key("gemv").value("default", json()), true);
    EXPECT_EQ(key("gemv_blocks").value("auto", json()), 0);
    EXPECT_EQ(key("gemv_blocks").value("max", json()), 4);
    EXPECT_EQ(key("gemv_blocks").value("kind", json()), "pin");
    EXPECT_EQ(key("gemv_one_thread_pct").value("default", json()), 25);
    for (const char *name : {"gemv", "gemv_blocks", "gemv_one_thread_pct"}) {
        EXPECT_EQ(key(name).value("families", json()),
                json::array({"bf16", "int8", "f32", "int4", "f16", "f16_ph"}))
                << name;
        EXPECT_EQ(key(name).value("bits", json()), "same") << name;
    }
    EXPECT_EQ(key("threads_cap").value("default", json()), "none");
    EXPECT_EQ(
            key("domain_threads").value("default", json()), "l3_domain_cores");
    // The rule switches, on by default.
    const std::vector<std::string> switches
            = native_brgemm_test::native_rule_switches();
    EXPECT_EQ(switches,
            (std::vector<std::string> {"makespan", "l1_pass", "traffic_groups",
                    "bf16_alias", "bf16_narrow_n", "bf16_traversal",
                    "bf16_superblock", "blocks", "cost_model"}));
    for (const std::string &name : switches) {
        EXPECT_EQ(key(name).value("default", json()), 1) << name;
        EXPECT_FALSE(key(name).contains("auto")) << name;
        EXPECT_EQ(key(name).value("min", json()), 0) << name;
        EXPECT_EQ(key(name).value("max", json()), 1) << name;
        EXPECT_EQ(key(name).value("bits", json()), "same") << name;
    }
    for (const auto &[name, value] :
            std::vector<std::pair<const char *, int>> {{"min_gain_pct", 5},
                    {"idle_pct", 10}, {"decode_m", 128}, {"l1_pass_max_mb", 64},
                    {"bf16_alias_mr", 8}, {"bf16_narrow_n_min_m", 1024},
                    {"f16_wide_min_m", 192}, {"bf16_blocks_min_m", 1024},
                    {"cm_gain_pct", 5}, {"cm_short_rows", 8}, {"cm_fma_lat", 6},
                    {"cm_call_cycles", 800}, {"cm_l2_bytes", 16},
                    {"cm_l3_cycles", 10}, {"cm_prefetch_kib", 4},
                    {"cm_overlap_pct", 20}, {"cm_reuse_pct", 50},
                    {"cm_sync_tiles", 5}, {"cm_group_slab_pct", 75},
                    {"cm_group_l3_pct", 75}, {"cm_group_skew_pct", 110},
                    {"cm_group_rows_pct", 115}, {"cm_drift_kib", 4096},
                    {"cm_pass_kib", 128}, {"cm_pass_calls", 4},
                    {"cm_block_kib", 16384}, {"cm_block_k", 2048},
                    {"cm_int8_l1_pct", 0}, {"cm_int4_min_m", 48}}) {
        EXPECT_EQ(key(name).value("default", json()), value) << name;
        EXPECT_EQ(key(name).value("bits", json()), "same") << name;
    }
    // The s4 group batches' share of L1 follows the L2 of the plan's threads.
    EXPECT_EQ(key("int4_l1_pct").value("default", json()), "thread_l2");
    EXPECT_EQ(key("int4_l1_pct").value("auto", json()), -1);
    EXPECT_EQ(key("int4_l1_pct").value("min", json()), -1);
    EXPECT_EQ(key("int4_l1_pct").value("bits", json()), "same");
    // The L1 pass's share of L1 follows the L2 of the plan's threads.
    EXPECT_EQ(key("l1_pct").value("default", json()), "thread_l2");
    EXPECT_EQ(key("l1_pct").value("auto", json()), -1);
    EXPECT_EQ(key("l1_pct").value("min", json()), -1);
    EXPECT_EQ(key("l1_pct").value("bits", json()), "same");
    // The rows of the INT8 blocks schedule follow the tile's B slab against
    // L1 and the cores of an L3 domain.
    EXPECT_EQ(key("int8_blocks_min_m").value("default", json()), "slab_l1");
    EXPECT_EQ(key("int8_blocks_min_m").value("auto", json()), -1);
    EXPECT_EQ(key("int8_blocks_min_m").value("min", json()), -1);
    EXPECT_EQ(key("int8_blocks_min_m").value("bits", json()), "same");
    // The wide calls of the per-channel tile and its u8 view of an s8 source
    // follow the machine's INT8 dot rate. Neither changes the bits.
    for (const char *name : {"int8_wide_min_m", "int8_u8_src"}) {
        EXPECT_EQ(key(name).value("default", json()), "int8_dot") << name;
        EXPECT_EQ(key(name).value("auto", json()), -1) << name;
        EXPECT_EQ(key(name).value("min", json()), -1) << name;
        EXPECT_EQ(key(name).value("applies", json()), "int8") << name;
        EXPECT_EQ(key(name).value("kind", json()), "param") << name;
        EXPECT_EQ(key(name).value("bits", json()), "same") << name;
    }
    EXPECT_EQ(key("int8_u8_src").value("max", json()), 1);
    // Where a call quantizes a bf16 / f32 source per token, in shares of
    // the region, and the most rows its tile region quantizes, the
    // rule's decode rows: keys of the per-channel s8 calls and the s4 calls
    // alike, neither of which changes the bits.
    EXPECT_EQ(key("int8_dq_fuse").value("default", json()), "shared");
    EXPECT_EQ(key("int8_dq_fuse").value("max", json()), 2);
    EXPECT_EQ(
            key("int8_dq_fuse_max_m").value("default", json()), "decode_rows");
    EXPECT_EQ(key("int8_dq_fuse_max_m").value("max", json()), kNativeKeyBig30);
    for (const char *name : {"int8_dq_fuse", "int8_dq_fuse_max_m"}) {
        EXPECT_EQ(key(name).value("auto", json()), -1) << name;
        EXPECT_EQ(key(name).value("min", json()), -1) << name;
        EXPECT_EQ(key(name).value("applies", json()), "int8") << name;
        EXPECT_EQ(key(name).value("families", json()),
                json::array({"int8", "int4"}))
                << name;
        EXPECT_EQ(key(name).value("int8_schemes", json()),
                json::array({"per_channel", "per_group"}))
                << name;
        EXPECT_EQ(key(name).value("kind", json()), "param") << name;
        EXPECT_EQ(key(name).value("bits", json()), "same") << name;
    }
    EXPECT_EQ(doc.at("int8_wide").at("cols"), kNativeInt8WideCols);
    EXPECT_EQ(doc.at("int8_wide").at("max_mr"),
            native_int8_ukernel_max_mr(kNativeInt8WideNv));
    ASSERT_EQ(doc.at("src_quants").size(), std::size(kNativeSrcQuants));
    for (size_t i = 0; i < std::size(kNativeSrcQuants); ++i)
        EXPECT_EQ(doc.at("src_quants").at(i).at("name"),
                kNativeSrcQuants[i].name);
    EXPECT_EQ(doc.at("uarch").at("int8_wide_dot"),
            native_has_flag(
                    native_plan_uarch().flags, kNativeInt8WideDotFlag.id));
    // The cost model's inputs and its row-group bounds apply to BF16 and
    // per-channel INT8 plans, its stream rules to BF16 and its INT8 rule to
    // INT8; the dot products a cycle default to the machine model's
    // (uarch.dot), the step floor at 0 is its latency over the accumulator
    // sets, the memory rate defaults to the L3 domain and the stream rate to
    // the machine model's (uarch.stream_cycles).
    EXPECT_EQ(key("cm_fma_pipes").value("default", json()), "dot");
    EXPECT_EQ(key("cm_fma_pipes").value("auto", json()), 0);
    EXPECT_EQ(key("cm_fma_lat").value("min", json()), 0);
    EXPECT_EQ(key("cm_mem_cycles").value("default", json()), "domain_threads");
    EXPECT_EQ(key("cm_mem_cycles").value("auto", json()), 0);
    EXPECT_EQ(key("cm_stream_cycles").value("default", json()), "uarch");
    EXPECT_EQ(key("cm_stream_cycles").value("auto", json()), -1);
    EXPECT_EQ(key("cm_stream_cycles").value("min", json()), -1);
    EXPECT_EQ(key("cm_tall_pct").value("default", json()), "domain_threads");
    EXPECT_EQ(key("cm_tall_pct").value("auto", json()), -1);
    for (const char *name : {"cost_model", "cm_gain_pct", "cm_short_rows",
                 "cm_fma_pipes", "cm_fma_lat", "cm_call_cycles", "cm_tall_pct",
                 "cm_l2_bytes", "cm_l3_cycles", "cm_mem_cycles",
                 "cm_prefetch_kib", "cm_overlap_pct", "cm_reuse_pct",
                 "cm_stream_cycles", "cm_sync_tiles", "cm_group_slab_pct",
                 "cm_group_l3_pct", "cm_group_skew_pct", "cm_group_rows_pct"}) {
        EXPECT_EQ(key(name).value("applies", json()), "both") << name;
        EXPECT_EQ(key(name).value("kind", json()), "param") << name;
    }
    for (const char *name : {"cm_drift_kib", "cm_pass_kib", "cm_pass_calls",
                 "cm_block_kib", "cm_block_k"}) {
        EXPECT_EQ(key(name).value("applies", json()), "bf16") << name;
        EXPECT_EQ(key(name).value("kind", json()), "param") << name;
    }
    for (const char *name : {"cm_int8_l1_pct", "cm_int4_min_m"}) {
        EXPECT_EQ(key(name).value("applies", json()), "int8") << name;
        EXPECT_EQ(key(name).value("kind", json()), "param") << name;
    }
    // The INT8 schemes a key applies to: the per-group tile reads neither
    // the K pass nor the bias placement, and takes neither wide calls nor
    // the u8 view of an s8 source; the cost
    // model's switch, margin and
    // the inputs of its price apply to both (it prices the per-group tile of
    // an s4 weight), its row-group bounds and INT8 rule to per-channel calls
    // and its s4 row blocks to per-group calls.
    const json both = json::array({"per_channel", "per_group"});
    for (const json &e : k) {
        const std::string name = e.at("name");
        const bool per_channel = name == "int8_kc" || name == "int8_l2_pct"
                || name == "int8_wide_min_m" || name == "int8_u8_src"
                || name == "bias_in_dequant" || name == "min_pass_k"
                || name == "l1_pass" || name == "l1_pct"
                || name == "l1_pass_max_mb" || name == "cm_reuse_pct"
                || name.rfind("cm_group_", 0) == 0 || name == "cm_int8_l1_pct";
        const bool per_group = name == "cm_int4_min_m" || name == "int4_l1_pct"
                || name == "cm_q4_0_min_m" || name == "q4_0_l1_pct"
                || name == "cm_q4_k_min_m" || name == "q4_k_l1_pct";
        const json want = e.at("applies") == "bf16" ? json::array()
                : per_channel ? json::array({"per_channel"})
                : per_group   ? json::array({"per_group"})
                              : both;
        EXPECT_EQ(e.at("int8_schemes"), want) << name;
    }
    // Each INT8 kernel family serves one scheme; the s4 group kernels per
    // group and those of one group over K per channel, K in octets, every
    // row count to their widest tile.
    size_t group_kernels = 0;
    size_t int4_kernels = 0;
    size_t int4_one_group_kernels = 0;
    for (const json &c : doc.at("kernels")) {
        if (c.at("kind") == "int4") {
            const bool one_group
                    = c.at("int8_schemes") == json::array({"per_channel"});
            ++(one_group ? int4_one_group_kernels : int4_kernels);
            EXPECT_TRUE(one_group
                    || c.at("int8_schemes") == json::array({"per_group"}));
            EXPECT_EQ(c.at("k_unit"), 8);
            const int max_mr = c.at("max_mr");
            if (one_group) { EXPECT_EQ(max_mr, 12) << c.at("nr"); }
            EXPECT_EQ(c.at("mr_mask"), (1u << max_mr) - 1) << c.at("nr");
            continue;
        }
        if (c.at("kind") != "int8") {
            EXPECT_EQ(c.at("int8_schemes"), json::array());
            continue;
        }
        const bool group = c.at("int8_schemes") == json::array({"per_group"});
        group_kernels += group ? 1 : 0;
        EXPECT_TRUE(
                group || c.at("int8_schemes") == json::array({"per_channel"}));
    }
    // At 16 and 32 columns, and tiles of 64 and 128.
    EXPECT_EQ(group_kernels, detect_uarch().avx512vnni ? 4u : 0u);
    EXPECT_EQ(int4_kernels, detect_uarch().avx512vnni ? 4u : 0u);
    EXPECT_EQ(int4_one_group_kernels, detect_uarch().avx512vnni ? 4u : 0u);
    // The FP32 kernels: every row count 1 .. 12 at 16 and 32 columns and
    // tiles of 64 and 128, K in steps of one.
    std::vector<json> f32_kernels;
    for (const json &c : doc.at("kernels"))
        if (c.at("kind") == "f32") f32_kernels.push_back(c);
    if (detect_uarch().avx512f) {
        ASSERT_EQ(f32_kernels.size(), 4u);
        for (size_t i = 0; i < 4; ++i) {
            EXPECT_EQ(f32_kernels[i].at("nr"), 16 << i);
            EXPECT_EQ(f32_kernels[i].at("mr_mask"), 0xfff);
            EXPECT_EQ(f32_kernels[i].at("max_mr"), 12);
            EXPECT_EQ(f32_kernels[i].at("k_unit"), 1);
        }
    } else {
        EXPECT_TRUE(f32_kernels.empty());
    }
    // The F16 kernels at 16 and 32 columns and tiles of 64 and 128, with
    // AVX-512 F; the F16_PH kernels, where the registry has them, at 16, 32
    // and 64 (two blocks), and tiles of 128.
    std::vector<int> f16_widths, f16_ph_widths;
    for (const json &c : doc.at("kernels")) {
        if (c.at("kind") != "f16" && c.at("kind") != "f16_ph") continue;
        (c.at("kind") == "f16" ? f16_widths : f16_ph_widths)
                .push_back(c.at("nr").get<int>());
        EXPECT_EQ(c.at("max_mr"), 12) << c.at("kind") << " " << c.at("nr");
        EXPECT_EQ(c.at("mr_mask"), 0xfff) << c.at("kind") << " " << c.at("nr");
        EXPECT_EQ(c.at("k_unit"), 1);
        EXPECT_EQ(c.at("int8_schemes"), json::array());
    }
    EXPECT_EQ(f16_widths,
            detect_uarch().avx512f ? std::vector<int>({16, 32, 64, 128})
                                   : std::vector<int>());
    EXPECT_EQ(f16_ph_widths,
            native_kernel_registry().f16_kind() == native_kernel_kind_t::f16_ph
                    ? std::vector<int>({16, 32, 64, 128})
                    : std::vector<int>());
    // row_unit's auto value is the rules' unit: a set unit of another value
    // pins the unit of the cost model's row groups of short calls.
    EXPECT_EQ(key("row_unit").value("default", json()), "auto");
    EXPECT_EQ(key("row_unit").value("auto", json()), 12);
    EXPECT_EQ(doc.at("uarch").at("fma_ports"), native_plan_uarch().fma_ports);
    // The machine model per compute path, and each family's path.
    const json &dot = doc.at("uarch").at("dot");
    ASSERT_EQ(dot.size(), static_cast<size_t>(kNativeDotPaths));
    for (int i = 0; i < kNativeDotPaths; ++i) {
        const native_dot_t &d = native_plan_uarch().dot[i];
        const json &e = dot.at(kNativeDotPathNames[i]);
        EXPECT_DOUBLE_EQ(e.at("ipc").get<double>(), d.ipc);
        EXPECT_EQ(e.at("latency"), d.latency);
        EXPECT_EQ(e.at("chains"), native_dot_chains(d));
    }
    EXPECT_EQ(doc.at("uarch").at("dot_source"),
            kNativeDotSourceNames[static_cast<int>(
                    native_plan_uarch().dot_source)]);
    EXPECT_EQ(doc.at("uarch").at("mem_cycles"), native_plan_uarch().mem_cycles);
    EXPECT_EQ(doc.at("uarch").at("stream_cycles"),
            native_plan_uarch().stream_cycles);
    EXPECT_EQ(doc.at("uarch").at("priced"),
            native_dot_prices(native_plan_uarch()));
    for (const json &f : doc.at("families"))
        EXPECT_TRUE(dot.contains(f.at("path").get<std::string>()))
                << f.at("name");
    EXPECT_EQ(doc.at("match_keys").size(), 14u);
    EXPECT_EQ(doc.at("match_keys").at("group"), "range");
    EXPECT_EQ(doc.at("match_keys").at("dtype"),
            json::array({"bf16", "s8", "f32", "s4", "f16", "q4_0", "q8_0",
                    "q4_k"}));
    // The GGML formats over their storage formats.
    ASSERT_EQ(doc.at("ggml").size(), std::size(kNativeGgmlFormats));
    EXPECT_EQ(doc.at("ggml")[0].at("name"), "q4_0");
    // The id of each, which the rule feature ggml stores in tuning files.
    for (size_t i = 0; i < std::size(kNativeGgmlFormats); ++i)
        EXPECT_EQ(doc.at("ggml")[i].at("id"),
                static_cast<int>(kNativeGgmlFormats[i].id));
    EXPECT_EQ(doc.at("ggml")[0].at("storage"), "s4");
    EXPECT_EQ(doc.at("ggml")[0].at("scale_bytes"), 2);
    EXPECT_EQ(doc.at("ggml")[1].at("storage"), "s8");
    EXPECT_EQ(doc.at("ggml")[2].at("block"), 256);
    EXPECT_EQ(doc.at("ggml")[2].at("offset"), "f32");
    EXPECT_EQ(doc.at("match_keys").at("int8_scheme"),
            json::array({"per_channel", "per_group"}));
    EXPECT_EQ(doc.at("features").size(), 28u);
    EXPECT_EQ(doc.at("features").back(), "ggml");
    // The formats with their routes, and the families.
    ASSERT_EQ(doc.at("formats").size(), std::size(kNativeFormats));
    EXPECT_EQ(doc.at("formats")[2].at("name"), "s4");
    EXPECT_EQ(doc.at("formats")[2].at("elem_bits"), 4);
    EXPECT_EQ(doc.at("formats")[2].at("k_per_word"), 8);
    EXPECT_EQ(doc.at("formats")[2].at("src_bits"), 8);
    EXPECT_EQ(doc.at("formats")[2].at("quantized"), true);
    EXPECT_EQ(doc.at("formats")[2].at("planes"), 2);
    EXPECT_EQ(doc.at("formats")[2].at("grouped"), true);
    EXPECT_EQ(doc.at("formats")[1].at("grouped"), false);
    EXPECT_EQ(doc.at("formats")[2].at("scale_bytes"), json::parse("[2, 4]"));
    EXPECT_EQ(doc.at("formats")[0].at("scale_bytes"), json::array());
    EXPECT_EQ(doc.at("formats")[2].at("routes"),
            json::parse(R"([{"family": "int4", "int8_schemes": ["per_group"],
                             "class": "group", "priced": true, "gemv": "s4",
                             "rows": "f32", "base": 0},
                    {"family": "int4", "int8_schemes": ["per_channel"],
                             "class": "group", "priced": true,
                             "gemv": "s4", "rows": "f32", "base": 1}])"));
    // Every route of today is of the vector engine: it computes itself.
    for (const json &f : doc.at("formats"))
        for (size_t i = 0; i < f.at("routes").size(); ++i)
            EXPECT_EQ(f.at("routes")[i].at("base"), i) << f.at("name");
    EXPECT_EQ(doc.at("formats")[1].at("routes")[1].at("priced"), false);
    EXPECT_EQ(doc.at("formats")[1].at("routes")[1].at("gemv"), "s8_group");
    // The per-channel s8 route leaves int32 rows for its finish.
    EXPECT_EQ(doc.at("formats")[1].at("routes")[0].at("rows"), "i32");
    EXPECT_EQ(doc.at("formats")[1].at("routes")[1].at("rows"), "f32");
    EXPECT_EQ(doc.at("plan_line_gemv"),
            json::parse(R"(["none", "bf16", "f32", "f16", "f16_ph", "s8",
                    "s8_group", "s4"])"));
    EXPECT_EQ(doc.at("formats")[4].at("routes").size(), 2u);
    ASSERT_EQ(doc.at("families").size(), std::size(kNativeFamilies));
    EXPECT_EQ(doc.at("families")[5],
            json::parse(R"({"name": "f16_ph", "isa": "avx512fp16",
                    "k_step": 1, "k_block": 256, "slab_cols": 64,
                    "operand_bits": 16, "vector_cols": 32, "path": "fp16",
                    "engine": "vec", "acc": "regs", "a_layout": "rows",
                    "accel_ops": [], "row_groups_any_team": true})"));
    for (size_t i = 0; i < std::size(kNativeFamilies); ++i)
        EXPECT_EQ(doc.at("families")[i].at("row_groups_any_team"),
                native_row_groups_any_shape(kNativeFamilies[i].id))
                << doc.at("families")[i].at("name");
    for (const json &c : doc.at("kernels"))
        EXPECT_EQ(std::make_tuple(
                          c.at("engine"), c.at("tile_mt"), c.at("tile_nt")),
                std::make_tuple(json("vec"), json(0), json(0)))
                << c.dump();
    EXPECT_EQ(
            doc.at("tuning_file").at("format"), "zendnnl-native-brgemm-tuning");
    EXPECT_EQ(doc.at("tuning_file").at("version"), 2);
    EXPECT_EQ(doc.at("tuning_file").at("versions"), json::array({2, 3}));
    // The items of a machine file are those apply_native_uarch reads, each
    // at the ends of its range.
    const json &uk = doc.at("tuning_file").at("uarch_keys");
    EXPECT_EQ(uk.at("paths").size(), static_cast<size_t>(kNativeDotPaths));
    EXPECT_EQ(uk.at("hardware"),
            json::array({"vendor", "family", "model", "isa", "l3_cores",
                    "l3_threads"}));
    // Whether apply_native_uarch takes key at value v.
    const auto takes = [](const std::string &key, double v) {
        char text[48];
        std::snprintf(
                text, sizeof(text), v == std::floor(v) ? "%.0f" : "%g", v);
        UarchParams u;
        std::string why;
        return apply_native_uarch(u, key + "=" + text, why);
    };
    const json &ipc = uk.at("path_fields").at("ipc");
    EXPECT_EQ(uk.at("path_fields").size(), 3u);
    for (const json &path : uk.at("paths")) {
        const std::string p = path.get<std::string>() + "_";
        const double above = ipc.at("above"), top = ipc.at("max");
        EXPECT_FALSE(takes(p + "ipc", above));
        EXPECT_TRUE(takes(p + "ipc", above + 0.01));
        EXPECT_TRUE(takes(p + "ipc", top));
        EXPECT_FALSE(takes(p + "ipc", top + 0.5));
        for (const char *field : {"lat", "chains"}) {
            const json &f = uk.at("path_fields").at(field);
            EXPECT_TRUE(f.at("whole"));
            const double lo = f.at("min"), hi = f.at("max");
            EXPECT_TRUE(takes(p + field, lo));
            EXPECT_TRUE(takes(p + field, hi));
            EXPECT_FALSE(takes(p + field, lo - 1));
            EXPECT_FALSE(takes(p + field, hi + 1));
            EXPECT_FALSE(takes(p + field, lo + 0.5));
        }
    }
    EXPECT_EQ(uk.at("memory").size(), 2u);
    for (auto it = uk.at("memory").begin(); it != uk.at("memory").end(); ++it) {
        EXPECT_TRUE(it->at("whole"));
        const double lo = it->at("min"), hi = it->at("max");
        EXPECT_TRUE(takes(it.key(), lo));
        EXPECT_TRUE(takes(it.key(), hi));
        EXPECT_FALSE(takes(it.key(), lo - 1));
        EXPECT_FALSE(takes(it.key(), hi + 1));
        EXPECT_FALSE(takes(it.key(), lo + 0.5));
    }
    // The items of the machine's identity: 0 or 1 each.
    EXPECT_EQ(uk.at("flags"), json::array({"int8_wide_dot"}));
    for (const json &flag : uk.at("flags")) {
        const std::string key = flag.get<std::string>();
        EXPECT_TRUE(takes(key, 0));
        EXPECT_TRUE(takes(key, 1));
        EXPECT_FALSE(takes(key, -1));
        EXPECT_FALSE(takes(key, 2));
        EXPECT_FALSE(takes(key, 0.5));
    }
    // The accel items: a rate per op above 0 and at most its max, then the
    // other terms, whole numbers in their ranges.
    const json &accel = uk.at("accel");
    EXPECT_EQ(accel.at("ops").size(), static_cast<size_t>(kNativeAccelOps));
    EXPECT_EQ(accel.at("terms").size(), std::size(kNativeUarchAccelKeys));
    const double above = accel.at("rate").at("above"),
                 top = accel.at("rate").at("max");
    for (const json &op : accel.at("ops")) {
        const std::string key = "accel_" + op.get<std::string>() + "_rate";
        EXPECT_FALSE(takes(key, above));
        EXPECT_TRUE(takes(key, above + 0.01));
        EXPECT_TRUE(takes(key, top));
        EXPECT_FALSE(takes(key, top + 0.5));
    }
    for (auto it = accel.at("terms").begin(); it != accel.at("terms").end();
            ++it) {
        EXPECT_TRUE(it->at("whole"));
        const double lo = it->at("min"), hi = it->at("max");
        EXPECT_TRUE(takes(it.key(), lo));
        EXPECT_TRUE(takes(it.key(), hi));
        EXPECT_FALSE(takes(it.key(), lo - 1));
        EXPECT_FALSE(takes(it.key(), hi + 1));
        EXPECT_FALSE(takes(it.key(), lo + 0.5));
    }
}

// The [MATMUL.NATIVE_BRGEMM] lines of a call of each weight type, INT8
// scheme, schedule (superblocks included) and epilogue the line tells apart,
// and of an M = 1 call
// of each weight type and INT8 scheme, print the fields kPlanLineFields
// lists and the gemv values plan_line_gemv lists, which the schema dump
// hands the offline tuner: every field and gemv value of every line is
// listed, an M = 1 call names GEMV kernels and every other call none, and
// every listed field and value is in a line (of f16 and f16_ph, the one
// this CPU's f16 calls take).
TEST(NativeConfigSchema, PlanLineFields) {
    if (!has_isa())
        GTEST_SKIP() << "the native kernels need AVX512-BF16 and AVX512-VNNI";
    native_brgemm_test::expect_in_child(
            {{"ZENDNNL_API_LOG_LEVEL", "4"},
                    {"ZENDNNL_MATMUL_NATIVE_CONFIG",
                            "m=3:schedule=blocks;m=1,n=96:gemv_blocks=1;"
                            "m=200:schedule=slice,sb_kib=1;"
                            "m=24:nr=64,int8_wide_min_m=1,int8_u8_src=1"}},
            [] {
        const line_call_t calls[] = {
                {"bf16, padded columns", data_type_t::bf16, 8, 40, 64},
                {"bf16, blocks schedule", data_type_t::bf16, 3, 128, 64},
                {"bf16, superblocks", data_type_t::bf16, 200, 64, 64},
                {"bf16, gated", data_type_t::bf16, 8, 128, 64, 0, false,
                        mm::matmul_gated_act_t::silu_and_mul},
                {"s8, per column", data_type_t::s8, 8, 64, 64},
                {"s8, per column, wide calls of a u8 view", data_type_t::s8, 24,
                        128, 64},
                {"s8, per group", data_type_t::s8, 8, 64, 128, 4, true},
                {"s4", data_type_t::s4, 8, 64, 128, 2},
                {"f16", data_type_t::f16, 8, 64, 64},
                {"f32", data_type_t::f32, 8, 64, 64},
                {"bf16, M = 1", data_type_t::bf16, 1, 64, 64},
                {"s8 per column, M = 1", data_type_t::s8, 1, 64, 64},
                {"s8 per group, M = 1", data_type_t::s8, 1, 64, 128, 4, true},
                {"s4, M = 1", data_type_t::s4, 1, 64, 128, 2},
                {"f16, M = 1", data_type_t::f16, 1, 64, 64},
                {"f32, M = 1", data_type_t::f32, 1, 64, 64},
                {"bf16, M = 1, gemv_blocks set", data_type_t::bf16, 1, 96, 64}};
        const std::string f16_unused = native_kernel_registry().f16_kind()
                        == native_kernel_kind_t::f16_ph
                ? "f16"
                : "f16_ph";
        int bad = 0;
        const std::vector<std::string> gemvs = plan_line_gemv();
        std::set<std::string> seen, seen_gemv;
        for (const line_call_t &l : calls) {
            ::testing::internal::CaptureStdout();
            const status_t st = run_line_call(l);
            const auto lines = plan_line_fields(
                    ::testing::internal::GetCapturedStdout());
            if (st != status_t::success || lines.size() != 1) {
                std::fprintf(stderr, "%s: status %d, %zu plan lines\n", l.what,
                        static_cast<int>(st), lines.size());
                ++bad;
                continue;
            }
            for (const auto &[f, value] : lines[0]) {
                seen.insert(f);
                if (std::find(std::begin(kPlanLineFields),
                            std::end(kPlanLineFields), f)
                        == std::end(kPlanLineFields)) {
                    std::fprintf(stderr, "%s: %s is not listed\n", l.what,
                            f.c_str());
                    ++bad;
                }
                if (f != "gemv") continue;
                seen_gemv.insert(value);
                const bool listed = std::find(gemvs.begin(), gemvs.end(), value)
                        != gemvs.end();
                if (!listed || (value == "none") != (l.M != 1)) {
                    std::fprintf(
                            stderr, "%s: gemv=%s\n", l.what, value.c_str());
                    ++bad;
                }
            }
            // A blocks plan names its unit in columns: nr times its tiles.
            const auto field = [&](const char *name) {
                for (const auto &[f, value] : lines[0])
                    if (f == name) return value;
                return std::string();
            };
            const std::string tiles = field("unit_tiles");
            if (!tiles.empty()
                    && field("nb")
                            != std::to_string(std::stoi(field("nr"))
                                    * std::stoi(tiles))) {
                std::fprintf(stderr, "%s: nb=%s at nr=%s and unit_tiles=%s\n",
                        l.what, field("nb").c_str(), field("nr").c_str(),
                        tiles.c_str());
                ++bad;
            }
        }
        for (const char *f : kPlanLineFields) {
            if (seen.count(f) != 0) continue;
            std::fprintf(stderr, "no line printed %s\n", f);
            ++bad;
        }
        for (const std::string &g : gemvs) {
            if (seen_gemv.count(g) != 0 || g == f16_unused) continue;
            std::fprintf(stderr, "no line printed gemv=%s\n", g.c_str());
            ++bad;
        }
        return bad;
    }, "the fields of the plan line");
}

// The offline tuner (tools/native_brgemm_tuning) knows the planner through its
// schema fixture, the dump above: this build's config keys, match keys, rule
// features and comparisons, tuning-file names, plan-line fields and gemv
// values, the kernels of every kind this CPU has, and the fields of the hw and
// uarch blocks.  A change to any of them fails here until the tuner follows it
// and its fixtures are refreshed (refresh_fixtures.sh), and its own tests pass
// on the new fixture.
TEST(NativeConfigSchema, TheTunerFollowsThePlanner) {
#ifndef ZENDNNL_TUNER_SCHEMA
    GTEST_SKIP() << "built without the path of the tuner's schema";
#else
    std::ifstream in(ZENDNNL_TUNER_SCHEMA);
    if (!in) GTEST_SKIP() << "no tuner schema at " << ZENDNNL_TUNER_SCHEMA;
    std::stringstream text;
    text << in.rdbuf();
    const json tuner = json::parse(text.str(), nullptr, false);
    ASSERT_TRUE(tuner.is_object()) << ZENDNNL_TUNER_SCHEMA;
    const json live = json::parse(schema_json().dump());
    const std::string fix
            = ": tools/native_brgemm_tuning does not follow the "
              "planner (refresh_fixtures.sh, then its tests)";
    for (const char *member : {"format", "version", "match_keys", "features",
                 "rule_ops", "formats", "ggml", "families", "int8_wide",
                 "tuning_file", "plan_line", "plan_line_gemv"})
        EXPECT_EQ(tuner.value(member, json()), live.at(member))
                << member << fix;
    const json &keys = live.at("keys");
    const json tuner_keys = tuner.value("keys", json::array());
    std::vector<std::string> names, tuner_names;
    for (const json &k : keys)
        names.push_back(k.at("name"));
    for (const json &k : tuner_keys)
        tuner_names.push_back(k.value("name", ""));
    EXPECT_EQ(tuner_names, names) << "keys" << fix;
    for (const json &k : keys) {
        const auto it = std::find_if(
                tuner_keys.begin(), tuner_keys.end(), [&k](const json &t) {
            return t.value("name", "") == k.at("name");
        });
        if (it == tuner_keys.end()) continue;
        EXPECT_EQ(*it, k) << "key " << k.at("name") << fix;
    }
    // A kind of kernel this CPU has none of is the dump machine's.
    const json &kernels = live.at("kernels");
    const json tuner_kernels = tuner.value("kernels", json::array());
    std::set<std::string> kinds;
    for (const json &c : kernels)
        kinds.insert(c.at("kind").get<std::string>());
    for (const json &c : kernels)
        EXPECT_TRUE(std::find(tuner_kernels.begin(), tuner_kernels.end(), c)
                != tuner_kernels.end())
                << "kernel " << c.dump() << fix;
    for (const json &c : tuner_kernels)
        EXPECT_TRUE(
                std::find(kernels.begin(), kernels.end(), c) != kernels.end()
                || kinds.count(c.value("kind", "")) == 0)
                << "kernel " << c.dump() << fix;
    for (const char *member : {"hw", "uarch"}) {
        std::vector<std::string> fields, tuner_fields;
        for (auto it = live.at(member).begin(); it != live.at(member).end();
                ++it)
            fields.push_back(it.key());
        const json t = tuner.value(member, json::object());
        for (auto it = t.begin(); it != t.end(); ++it)
            tuner_fields.push_back(it.key());
        EXPECT_EQ(tuner_fields, fields) << member << fix;
    }
#endif
}
