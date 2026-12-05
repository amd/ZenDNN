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

// The native convolution's family, format, kernel and route tables: the
// family of a call's types, the schema dump that lists the tables for
// tools/native_conv_tuning, the format a packed filter's header names, the
// kernels each entry of the caps stands for, and the plan lines that name a
// call's family and input.

#include <gtest/gtest.h>

#include <cstring>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "conv_test_utils.hpp"
#include "lowoha_operators/conv/conv_native/common/conv_native_families.hpp"
#include "lowoha_operators/conv/conv_native/common/conv_native_pack.hpp"
#include "lowoha_operators/conv/conv_native/families/bf16/bf16_call.hpp"
#include "lowoha_operators/conv/conv_native/families/int8/int8_call.hpp"
#include "lowoha_operators/conv/conv_native/kernel/conv_native_kernels.hpp"
#include "lowoha_operators/conv/conv_native/kernel/conv_native_registry.hpp"
#include "lowoha_operators/conv/conv_native/planner/conv_native_planner.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/bf16/bf16_brgemm_ukernel.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/int8/native_int8_ukernel.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_hw.hpp"
#include "nlohmann/json.hpp"

using namespace conv_test;
namespace nat = zendnnl::lowoha::conv::native;
namespace lc = zendnnl::lowoha::conv;
using dt = zendnnl::common::data_type_t;

namespace {

/// Reloads the planner's configuration from the environment when it ends.
struct reload_on_exit_t {
    ~reload_on_exit_t() { nat::conv_native_reload_config(); }
};

/// The heuristic's plans while it lives: neither a config nor a tuning file
/// from the environment, which is the caller's again afterwards.
struct heuristic_scope_t {
    reload_on_exit_t reload; // destroyed last, after the variables are back
    env_scope_t config {"ZENDNNL_CONV_NATIVE_CONFIG", nullptr};
    env_scope_t file {"ZENDNNL_CONV_NATIVE_TUNING_FILE", nullptr};
    heuristic_scope_t() { nat::conv_native_reload_config(); }
};

std::string plan_line(const conv_case &c) {
    conv_data d = make_data(c);
    return lc::conv_native_plan_line(
            make_params(c, d, conv_algo_t::native_direct));
}

} // namespace

// The family of a call is the one whose kernels read its input (an f32 input
// quantized is of the type it is quantized to) over its filter: INT8 over an
// s8 filter, BF16 over a bf16 one, and none for any other pair.
TEST(ConvNativeFamilies, TypesPickTheFamily) {
    struct pick_t {
        dt src, wei;
        bool any;
        nat::conv_family_t f;
    };
    for (const pick_t &p : std::vector<pick_t> {
                 {dt::u8, dt::s8, true, nat::conv_family_t::int8},
                 {dt::s8, dt::s8, true, nat::conv_family_t::int8},
                 {dt::bf16, dt::bf16, true, nat::conv_family_t::bf16},
                 {dt::f32, dt::s8, false, {}}, {dt::u8, dt::u8, false, {}},
                 {dt::u8, dt::bf16, false, {}}, {dt::bf16, dt::s8, false, {}},
                 {dt::f32, dt::f32, false, {}}, {dt::f16, dt::f16, false, {}},
                 {dt::s32, dt::s8, false, {}}}) {
        SCOPED_TRACE(std::string(nat::conv_type_name(p.src)) + " over "
                + nat::conv_type_name(p.wei));
        nat::conv_family_t f = nat::conv_family_t::bf16;
        ASSERT_EQ(nat::conv_family_of(p.src, p.wei, f), p.any);
        if (p.any) { EXPECT_EQ(f, p.f); }
    }
}

// The dump lists every family and route in the tables' order, in the names
// of plan lines and tuning entries: the tools read the names a call has from
// it.
TEST(ConvNativeFamilies, SchemaListsTheFamiliesAndRoutes) {
    const nlohmann::json doc
            = nlohmann::json::parse(nat::conv_native_tuning_schema());
    const nlohmann::json &families = doc.at("families");
    ASSERT_EQ(families.size(), nat::kConvFamilyCount);
    const nlohmann::json want_families = nlohmann::json::parse(R"([
        {"name": "bf16", "src": ["bf16"], "wei": "bf16", "acc": "f32",
         "elem_bytes": 2, "k_step": 2, "format": "bf16", "src_zp": false,
         "isa": "avx512bf16", "path": "bf16", "max_k": 0, "wide_nr": 32,
         "engine": "vec", "acc_home": "regs", "a_layout": "rows",
         "accel_ops": []},
        {"name": "int8", "src": ["u8", "s8"], "wei": "s8", "acc": "s32",
         "elem_bytes": 1, "k_step": 4, "format": "s8", "src_zp": true,
         "isa": "avx512vnni", "path": "int8", "wide_nr": 64,
         "engine": "vec", "acc_home": "regs", "a_layout": "rows",
         "accel_ops": []}])");
    for (size_t i = 0; i < families.size(); ++i) {
        SCOPED_TRACE(families[i].dump());
        for (auto it = want_families[i].begin(); it != want_families[i].end();
                ++it)
            EXPECT_EQ(families[i].at(it.key()), it.value()) << it.key();
        EXPECT_EQ(families[i].at("max_k"), nat::kConvFamilies[i].max_k);
    }
    EXPECT_GT(families[1].at("max_k").get<int64_t>(), 0);
    const nlohmann::json want_routes = nlohmann::json::parse(R"([
        {"name": "bf16", "family": "bf16", "dst": ["bf16", "f32"],
         "rows": "f32"},
        {"name": "int8", "family": "int8", "dst": ["u8", "s8", "bf16", "f32"],
         "rows": "i32"}])");
    EXPECT_EQ(doc.at("routes"), want_routes);
    const nlohmann::json want_formats = nlohmann::json::parse(R"([
        {"name": "bf16", "wei": "bf16", "elem_bytes": 2, "k_per_word": 2,
         "cols": 32, "words": "bf16", "sides": []},
        {"name": "s8", "wei": "s8", "elem_bytes": 1, "k_per_word": 4,
         "cols": 32, "words": "s8", "sides": [
            {"kind": "col_sums", "at": "seg_tail", "entry_bytes": 4},
            {"kind": "col_totals", "at": "block_tail", "entry_bytes": 4}]}])");
    EXPECT_EQ(doc.at("formats"), want_formats);
    const nlohmann::json &kernels = doc.at("kernels");
    ASSERT_EQ(kernels.size(), std::size(nat::kConvKernels));
    for (size_t i = 0; i < kernels.size(); ++i) {
        const nat::conv_kernel_caps_t &c = nat::kConvKernels[i];
        EXPECT_EQ(kernels[i],
                nlohmann::json({{"family", nat::conv_family_name(c.family)},
                        {"kind", nat::conv_kernel_name(c.kind)},
                        {"engine", "vec"}, {"nr", c.nr}, {"max_mr", c.max_mr},
                        {"tile_mt", 0}, {"tile_nt", 0}}));
    }
    EXPECT_EQ(doc.at("a_preps"),
            nlohmann::json::parse(
                    R"(["none", "quantize", "stage", "quantize_stage"])"));
    // The hardware block holds each family's instruction set.
    for (const nlohmann::json &f : families)
        EXPECT_TRUE(doc.at("hardware").contains(f.at("isa").get<std::string>()))
                << f.at("isa");
}

// A packed filter's header names its blocks' format: a filter packed by a
// build before the field (format 0) reads as its family's, one of another
// format or of no format does not.  A segment and a block hold the bytes of
// their format's description.
TEST(ConvNativeFamilies, PackedFiltersNameTheirFormat) {
    constexpr int64_t ic = 8, oc = 40, kh = 3, kw = 3;
    for (const nat::conv_family_desc_t &f : nat::kConvFamilies) {
        SCOPED_TRACE(f.name);
        nat::conv_pack_geom_t g;
        ASSERT_TRUE(nat::conv_pack_geom(f.id, ic, oc, kh, kw, g));
        ASSERT_EQ(g.format, f.format);
        const nat::conv_block_desc_t &b = nat::conv_block(f.format);
        EXPECT_EQ(g.tap_bytes,
                g.k_groups * nat::kConvGroupBytes
                        + b.side_bytes(nat::conv_side_place_t::seg_tail)
                                * b.cols);
        EXPECT_EQ(g.block_bytes,
                g.taps * g.tap_bytes
                        + b.side_bytes(nat::conv_side_place_t::block_tail)
                                * b.cols);
        std::vector<uint8_t> filter(
                static_cast<size_t>(nat::conv_format(f.format).elem_bytes * ic
                        * oc * kh * kw),
                1);
        const auto buf = nat::conv_alloc_packed(g);
        ASSERT_NE(buf, nullptr);
        nat::conv_pack_filter(
                filter.data(), lc::conv_weight_layout_t::oihw, g, buf->data, 1);
        nat::conv_pack_header_t h;
        std::memcpy(&h, buf->data, sizeof(h));
        const uint32_t own = 1 + static_cast<uint32_t>(f.format);
        const uint32_t other = own == 1 ? 2 : 1;
        EXPECT_EQ(h.format, own);
        // A header of a build before the field reads as the format the
        // family had then, the only one it had.
        const bool before
                = nat::conv_packed_before_the_field_as(f.id, f.format);
        EXPECT_TRUE(before);
        for (const uint32_t format : {own, 0u, other, 99u}) {
            SCOPED_TRACE(format);
            h.format = format;
            std::memcpy(buf->data, &h, sizeof(h));
            nat::conv_packed_view_t view;
            EXPECT_EQ(nat::conv_packed_view(
                              buf->data, f.id, ic, oc, kh, kw, view),
                    format == own || (format == 0 && before));
        }
        EXPECT_FALSE(nat::conv_packed_before_the_field_as(f.id,
                f.format == nat::conv_format_t::s8 ? nat::conv_format_t::bf16
                                                   : nat::conv_format_t::s8));
    }
}

// Each entry of the kernel caps has a kernel of every row count up to its
// max_mr, over an unsigned and a signed INT8 input; the convolution's own
// kernels have none past it.
TEST(ConvNativeFamilies, KernelCapsMatchTheKernels) {
    namespace mn = zendnnl::lowoha::matmul::native;
    for (const nat::conv_kernel_caps_t &c : nat::kConvKernels) {
        SCOPED_TRACE(std::string(nat::conv_family_name(c.family)) + " "
                + nat::conv_kernel_name(c.kind) + " nr "
                + std::to_string(c.nr));
        const bool int8 = c.family == nat::conv_family_t::int8;
        const bool own = c.kind == nat::conv_kernel_kind_t::brgemm;
        const auto has = [&](int mr, bool sgn) {
            if (own)
                return int8
                        ? nat::select_conv_int8_kernel(mr, c.nr, sgn) != nullptr
                        : nat::select_conv_bf16_kernel(mr, c.nr) != nullptr;
            return int8
                    ? mn::select_native_int8_ukernel(
                              mn::native_format_t::s8, mr, c.nr / 16, sgn)
                            != nullptr
                    : mn::select_bf16_brgemm_tall_kernel(mr, c.nr) != nullptr;
        };
        for (const bool sgn : {false, true}) {
            for (int mr = 1; mr <= c.max_mr; ++mr)
                EXPECT_TRUE(has(mr, sgn)) << mr << " rows, signed " << sgn;
            if (own) { EXPECT_FALSE(has(c.max_mr + 1, sgn)) << sgn; }
        }
    }
}

// A family's input names are its types' as conv_src_name reads them: the
// second is s8's exactly when it takes s8, the first s8's only when s8 is
// its only input type.
TEST(ConvNativeFamilies, InputNamesFollowTheirTypes) {
    for (const nat::conv_family_desc_t &f : nat::kConvFamilies)
        EXPECT_TRUE(nat::conv_src_names_agree(f)) << f.name;
    nat::conv_family_desc_t f = nat::conv_family(nat::conv_family_t::int8);
    std::swap(f.src_names[0], f.src_names[1]);
    EXPECT_FALSE(nat::conv_src_names_agree(f));
    f.src_types = nat::conv_type_bit(dt::s8);
    f.src_names[0] = f.src_names[1] = "s8";
    EXPECT_TRUE(nat::conv_src_names_agree(f));
    f.src_names[1] = "u8";
    EXPECT_FALSE(nat::conv_src_names_agree(f));
    f.src_types = nat::conv_type_bit(dt::u8);
    f.src_names[0] = f.src_names[1] = "u8";
    EXPECT_TRUE(nat::conv_src_names_agree(f));
}

// The routes' rows (kConvRouteRows): a run finished from the exact int32
// sums of its taps gives the INT8 kernel's bits, over a u8 and an s8 input,
// at tiles of one block and of two.
TEST(ConvNativeFamilies, FinishFromRowsMatchesTheInt8Kernels) {
    if (!nat::conv_family_offered(nat::conv_family_t::int8,
                zendnnl::lowoha::matmul::native::native_hw()))
        GTEST_SKIP() << "no AVX512-VNNI";
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> real(-1.0f, 1.0f);
    constexpr int kTaps = 3, kSteps = 5, kM = 7;
    for (const int nr : {32, 64}) {
        SCOPED_TRACE(nr);
        const int nb = nr / 32;
        const int mr = nat::conv_run_mr(kM, nr == 64 ? 3 : 5);
        std::vector<int32_t> cs(64);
        std::vector<float> scale(64), bias(64);
        for (int n = 0; n < 64; ++n) {
            cs[n] = byte(rng) * 37 - 4000;
            scale[n] = real(rng);
            bias[n] = real(rng);
        }
        const int64_t lda = kSteps * 4 + 4, seg = kSteps * 128;
        std::vector<uint8_t> a(kTaps * kM * lda);
        std::vector<int8_t> b(kTaps * nb * seg);
        for (auto &x : a)
            x = static_cast<uint8_t>(byte(rng));
        for (auto &x : b)
            x = static_cast<int8_t>(byte(rng) - 128);
        std::vector<const uint8_t *> ap(kTaps);
        std::vector<const int8_t *> bp(kTaps);
        for (int t = 0; t < kTaps; ++t) {
            ap[t] = a.data() + int64_t {t} * kM * lda;
            bp[t] = b.data() + int64_t {t} * nb * seg;
        }
        for (const bool sgn : {false, true}) {
            SCOPED_TRACE(sgn);
            std::vector<int32_t> rows(kM * nr, 0);
            for (int i = 0; i < kM; ++i)
                for (int n = 0; n < nr; ++n)
                    for (int t = 0; t < kTaps; ++t)
                        for (int q = 0; q < kSteps; ++q)
                            for (int j = 0; j < 4; ++j) {
                                const uint8_t s = ap[t][i * lda + q * 4 + j];
                                const int u = sgn ? static_cast<int8_t>(s) + 128
                                                  : s;
                                rows[i * nr + n] += u
                                        * bp[t][(n / 32) * seg + q * 128
                                                + (n % 32) * 4 + j];
                            }
            nat::conv_int8_kargs_t k;
            k.a = ap.data();
            k.b = bp.data();
            k.ntaps = kTaps;
            k.m = kM;
            k.lda = lda;
            k.k_quads = kSteps;
            k.b_second = seg;
            k.col_sum = cs.data();
            k.col_sum2 = cs.data() + 32;
            k.zp = sgn ? 131 : 3;
            k.scale = scale.data();
            k.bias = bias.data();
            std::vector<float> want(kM * nr), got(kM * nr, -1.0f);
            k.out.C = want.data();
            k.out.ldc = nr;
            nat::select_conv_int8_kernel(mr, nr, sgn)(k);
            k.out.C = got.data();
            ASSERT_TRUE(nat::conv_int8_finish_rows(k, nr, rows.data(), nr));
            std::vector<float> none(want.size(), -1.0f);
            k.out.C = none.data();
            EXPECT_FALSE(nat::conv_int8_finish_rows(k, 16, rows.data(), nr));
            EXPECT_EQ(none, std::vector<float>(none.size(), -1.0f));
            EXPECT_EQ(std::memcmp(want.data(), got.data(),
                              want.size() * sizeof(float)),
                    0);
        }
    }
}

// A run finished from the BF16 kernel's f32 sums with a bias gives the
// kernel's bits with it, at tiles of one block and of two.
TEST(ConvNativeFamilies, FinishFromRowsMatchesTheBf16Kernels) {
    if (!nat::conv_family_offered(nat::conv_family_t::bf16,
                zendnnl::lowoha::matmul::native::native_hw()))
        GTEST_SKIP() << "no AVX512-BF16";
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> real(-1.0f, 1.0f);
    constexpr int kTaps = 3, kSteps = 5, kM = 7;
    for (const int nr : {32, 64}) {
        SCOPED_TRACE(nr);
        const int nb = nr / 32;
        const int mr = nat::conv_run_mr(kM, nr == 64 ? 3 : 5);
        std::vector<float> bias(64);
        for (float &x : bias)
            x = real(rng);
        const int64_t lda = kSteps * 2 + 2, seg = kSteps * 64;
        std::vector<uint16_t> a(kTaps * kM * lda), b(kTaps * nb * seg);
        for (auto *v : {&a, &b})
            for (auto &x : *v) {
                const float f = real(rng);
                uint32_t bits;
                std::memcpy(&bits, &f, sizeof(bits));
                x = static_cast<uint16_t>(bits >> 16);
            }
        std::vector<const uint16_t *> ap(kTaps), bp(kTaps);
        for (int t = 0; t < kTaps; ++t) {
            ap[t] = a.data() + int64_t {t} * kM * lda;
            bp[t] = b.data() + int64_t {t} * nb * seg;
        }
        nat::conv_bf16_kargs_t k;
        k.a = ap.data();
        k.b = bp.data();
        k.ntaps = kTaps;
        k.m = kM;
        k.lda = lda;
        k.k_pairs = kSteps;
        k.b_second = seg;
        std::vector<float> rows(kM * nr), want(kM * nr), got(kM * nr, -1);
        k.out.ldc = nr;
        k.out.C = rows.data();
        nat::select_conv_bf16_kernel(mr, nr)(k);
        k.bias = bias.data();
        k.out.C = want.data();
        nat::select_conv_bf16_kernel(mr, nr)(k);
        k.out.C = got.data();
        ASSERT_TRUE(nat::conv_bf16_finish_rows(k, nr, rows.data(), nr));
        EXPECT_FALSE(nat::conv_bf16_finish_rows(k, 48, rows.data(), nr));
        EXPECT_EQ(std::memcmp(
                          want.data(), got.data(), want.size() * sizeof(float)),
                0);
    }
}

// A call prepares its input as it quantizes it and its plan stages it; a
// panel of an accel engine is its accumulator rows by K groups of what one
// step of the family's op sums, of the family's elements.
TEST(ConvNativeFamilies, InputPreparationsAndPanels) {
    namespace mn = zendnnl::lowoha::matmul::native;
    EXPECT_EQ(nat::conv_a_prep(false, false), nat::conv_a_prep_t::none);
    EXPECT_EQ(nat::conv_a_prep(true, false), nat::conv_a_prep_t::quantize);
    EXPECT_EQ(nat::conv_a_prep(false, true), nat::conv_a_prep_t::stage);
    EXPECT_EQ(nat::conv_a_prep(true, true), nat::conv_a_prep_t::quantize_stage);
    EXPECT_FALSE(nat::kConvHasAccelFamilies);
    mn::native_accel_caps_t caps;
    caps.version = 1;
    caps.tile_rows = 16;
    caps.op_k[static_cast<int>(mn::native_accel_op_t::int8)] = 64;
    caps.op_k[static_cast<int>(mn::native_accel_op_t::bf16)] = 32;
    const mn::native_panel_desc_t i8
            = nat::conv_panel(caps, nat::conv_family(nat::conv_family_t::int8),
                    mn::native_accel_op_t::int8);
    const mn::native_panel_desc_t b16
            = nat::conv_panel(caps, nat::conv_family(nat::conv_family_t::bf16),
                    mn::native_accel_op_t::bf16);
    EXPECT_EQ(std::make_tuple(i8.rows, i8.group_k, i8.group_bytes),
            std::make_tuple(16, 64, 64));
    EXPECT_EQ(std::make_tuple(b16.rows, b16.group_k, b16.group_bytes),
            std::make_tuple(16, 32, 64));
    EXPECT_EQ(nat::conv_panel(caps, nat::conv_family(nat::conv_family_t::int8),
                      mn::native_accel_op_t::fp8)
                      .group_k,
            0);
}

// A plan runs on the engine of its kernels, its family's, on their grid,
// in tiles their caps hold, at one block and at two.
TEST(ConvNativeFamilies, PlansRunOnTheirKernelsEngine) {
    const heuristic_scope_t heuristic;
    for (const nat::conv_family_desc_t &f : nat::kConvFamilies)
        for (const int64_t oc : {32, 64}) {
            SCOPED_TRACE(std::string(f.name) + " oc " + std::to_string(oc));
            nat::conv_problem_t p;
            p.family = f.id;
            p.n = 1;
            p.ih = p.iw = p.oh = p.ow = 8;
            p.ic = p.ic_pad = 16;
            p.oc = oc;
            p.kh = p.kw = 3;
            p.pt = p.pl = p.pb = p.pr = 1;
            p.threads = 4;
            const nat::conv_plan_t plan = nat::conv_native_plan(p);
            const nat::conv_kernel_caps_t *c
                    = nat::conv_kernel_caps(f.id, plan.kernel, plan.nr);
            ASSERT_NE(c, nullptr);
            EXPECT_EQ(plan.engine.id, nat::conv_family_engine(f.id).engine);
            EXPECT_EQ(plan.engine.tile_mt, c->tile_mt);
            EXPECT_EQ(plan.engine.tile_nt, c->tile_nt);
            EXPECT_LE(plan.mr, c->max_mr);
            EXPECT_EQ(plan.nr, oc == 64 ? f.wide_nr : 32);
            EXPECT_EQ(
                    nat::conv_plan_misfit(f.id, plan.kernel, plan.engine,
                            plan.mr, plan.nr,
                            zendnnl::lowoha::matmul::native::native_hw().accel),
                    nullptr);
        }
}

// The machine model carries the accel engine's terms, the native BRGEMM's
// (zero: not priced) under the accel items of ZENDNNL_CONV_NATIVE_UARCH; a
// bad item leaves them, and spaces and tabs around an item are dropped.  The
// dump gives them and the items' bounds.
TEST(ConvNativeFamilies, MachineModelCarriesTheAccelTerms) {
    namespace mn = zendnnl::lowoha::matmul::native;
    const reload_on_exit_t reload;
    const auto uarch_of = [] {
        nat::conv_native_reload_config();
        return nlohmann::json::parse(nat::conv_native_tuning_schema())
                .at("uarch");
    };
    {
        env_scope_t env("ZENDNNL_CONV_NATIVE_UARCH", nullptr);
        const nlohmann::json a = uarch_of().at("accel");
        EXPECT_EQ(
                a.at("rate").size(), static_cast<size_t>(mn::kNativeAccelOps));
        EXPECT_EQ(a.at("latency"), mn::native_plan_accel().latency);
        EXPECT_EQ(a.at("priced"), mn::native_plan_accel().priced());
    }
    // ZENDNNL_MATMUL_NATIVE_UARCH may set the terms the items leave.
    mn::native_accel_terms_t want = mn::native_plan_accel();
    want.latency = 7;
    want.rate[static_cast<int>(mn::native_accel_op_t::int8)] = 2.5;
    for (const char *text : {
                 "accel_lat=7,accel_int8_rate=2.5,accel_drain=0,ghz=3",
                 " accel_lat=7 ,\taccel_int8_rate=2.5, accel_drain=0,ghz=3 "}) {
        env_scope_t env("ZENDNNL_CONV_NATIVE_UARCH", text);
        const nlohmann::json u = uarch_of();
        const nlohmann::json &a = u.at("accel");
        EXPECT_EQ(u.at("ghz"), 3.0) << text;
        EXPECT_EQ(a.at("latency"), want.latency) << text;
        EXPECT_EQ(a.at("rate").at("int8"), 2.5) << text;
        EXPECT_EQ(a.at("drain"), want.drain) << text;
        EXPECT_EQ(a.at("priced"), want.priced()) << text;
    }
    const nlohmann::json keys
            = nlohmann::json::parse(nat::conv_native_tuning_schema())
                      .at("uarch_accel_keys");
    EXPECT_EQ(keys.at("ops").size(), static_cast<size_t>(mn::kNativeAccelOps));
    EXPECT_EQ(keys.at("terms").size(), std::size(mn::kNativeUarchAccelKeys));
}

// The accel items of ZENDNNL_CONV_NATIVE_UARCH are over the native BRGEMM's
// terms, which ZENDNNL_MATMUL_NATIVE_UARCH prices here: an item sets its
// term, a bad one leaves it.  The native BRGEMM's model is read once a
// process: a child reads it.
TEST(ConvNativeFamilies, AccelItemsAreOverTheMatmulMachineModel) {
    testing::FLAGS_gtest_death_test_style = "threadsafe";
    EXPECT_EXIT(
            {
                env_scope_t matmul("ZENDNNL_MATMUL_NATIVE_UARCH",
                        "accel_lat=3,accel_drain=4,accel_panel=5,"
                        "accel_session=6,accel_smt_pct=50,accel_bf16_rate=1.5");
                env_scope_t conv("ZENDNNL_CONV_NATIVE_UARCH",
                        "accel_lat=7,accel_int8_rate=2.5,accel_drain=0,ghz=3");
                nat::conv_native_reload_config();
                const nlohmann::json u = nlohmann::json::parse(
                        nat::conv_native_tuning_schema())["uarch"];
                const nlohmann::json &a = u["accel"];
                std::exit(a["latency"] == 7 && a["rate"]["int8"] == 2.5
                                        && a["rate"]["bf16"] == 1.5
                                        && a["drain"] == 4 && a["panel"] == 5
                                        && a["session"] == 6
                                        && a["smt_pct"] == 50
                                        && a["priced"] == true
                                        && u["ghz"] == 3.0
                                ? 0
                                : 1);
            },
            ::testing::ExitedWithCode(0), "");
}

// Every key concerns every family today: the dump names no families of a
// key, which it does for a key of fewer.
TEST(ConvNativeFamilies, KeysConcernEveryFamily) {
    const nlohmann::json doc
            = nlohmann::json::parse(nat::conv_native_tuning_schema());
    for (auto it = doc.at("config_keys").begin();
            it != doc.at("config_keys").end(); ++it)
        EXPECT_FALSE(it.value().contains("families")) << it.key();
}

// Every route of today is of the vector engine and computes itself; an
// engine's route of it is itself while no route of that engine computes it.
TEST(ConvNativeFamilies, RoutesComputeThemselves) {
    namespace mn = zendnnl::lowoha::matmul::native;
    for (const nat::conv_route_desc_t &r : nat::kConvRoutes) {
        SCOPED_TRACE(r.name);
        EXPECT_EQ(nat::conv_route_base(r.id), r.id);
        EXPECT_EQ(nat::conv_engine_route(r.id, mn::native_engine_t::vec), r.id);
        EXPECT_EQ(
                nat::conv_engine_route(r.id, mn::native_engine_t::accel), r.id);
    }
}

// A plan fits its kernels (conv_plan_misfit); a vec plan with a grid, one
// past its kernels' rows or width, and an accel plan of a vec family's
// kernels do not.  On kernel entries of an accel family (conv_plan_misfit_in),
// an accel plan fits on a machine of the engine whose threads have the grid's
// accumulators, where its rows are the grid's accumulator rows and its
// columns the 32-bit sums of a row's bytes.
TEST(ConvNativeFamilies, PlansFitTheirKernels) {
    namespace mn = zendnnl::lowoha::matmul::native;
    const mn::native_accel_caps_t none {};
    using kind_t = nat::conv_kernel_kind_t;
    const mn::native_plan_engine_t vec {mn::native_engine_t::vec, 0, 0};
    for (const nat::conv_kernel_caps_t &c : nat::kConvKernels) {
        SCOPED_TRACE(std::string(nat::conv_family_name(c.family)) + " "
                + nat::conv_kernel_name(c.kind) + " nr "
                + std::to_string(c.nr));
        EXPECT_EQ(nat::conv_plan_misfit(
                          c.family, c.kind, vec, c.max_mr, c.nr, none),
                nullptr);
        EXPECT_NE(nat::conv_plan_misfit(
                          c.family, c.kind, vec, c.max_mr + 1, c.nr, none),
                nullptr);
        EXPECT_NE(nat::conv_plan_misfit(c.family, c.kind,
                          {mn::native_engine_t::vec, 1, 1}, 1, c.nr, none),
                nullptr);
        EXPECT_NE(nat::conv_plan_misfit(c.family, c.kind,
                          {mn::native_engine_t::accel, 1, 1}, 1, c.nr, none),
                nullptr);
    }
    EXPECT_NE(nat::conv_plan_misfit(nat::conv_family_t::int8, kind_t::per_tap,
                      vec, 1, 64, none),
            nullptr);

    const mn::native_engine_t accel = mn::native_engine_t::accel;
    const nat::conv_kernel_caps_t grid[]
            = {{nat::conv_family_t::int8, kind_t::brgemm, accel, 2, 1, 0, 0}};
    mn::native_accel_caps_t caps;
    caps.version = 1;
    caps.os_ready = true;
    caps.tiles = 2;
    caps.tile_rows = 16;
    caps.row_bytes = 64;
    const auto misfit = [&](const mn::native_plan_engine_t &e, int mr, int nr,
                                const mn::native_accel_caps_t &a) {
        return nat::conv_plan_misfit_in(grid, std::size(grid), accel,
                nat::conv_family_t::int8, kind_t::brgemm, e, mr, nr, a);
    };
    const mn::native_plan_engine_t on {accel, 2, 1};
    EXPECT_EQ(misfit(on, 32, 16, caps), nullptr);
    for (const int tiles : {0, 1}) {
        mn::native_accel_caps_t fewer = caps;
        fewer.tiles = static_cast<uint8_t>(tiles);
        EXPECT_NE(misfit(on, 32, 16, fewer), nullptr) << tiles << " tiles";
    }
    EXPECT_NE(misfit(on, 31, 16, caps), nullptr);
    EXPECT_NE(misfit(on, 32, 64, caps), nullptr);
    EXPECT_NE(misfit(on, 32, 1073741840, caps), nullptr);
    mn::native_accel_caps_t empty = caps;
    empty.tile_rows = 0;
    empty.row_bytes = 0;
    EXPECT_NE(misfit(on, 0, 0, empty), nullptr);
    EXPECT_NE(misfit(on, 32, 16, none), nullptr);
    EXPECT_NE(misfit({accel, 1, 1}, 16, 16, caps), nullptr);
    EXPECT_NE(misfit({accel, 0, 1}, 0, 16, caps), nullptr);
    EXPECT_NE(misfit(vec, 1, 32, caps), nullptr);
}

// The modules' rows of the call: INT8 quantizes the execution's arguments
// from the call's (its input's scale and zero point, its weight scales per
// channel) and takes an f32 bias of no given type; BF16 quantizes nothing and
// takes a bias of the input's type.
TEST(ConvNativeFamilies, CallRowsOfTheModules) {
    conv_case c;
    c.oc = 48;
    conv_data d = make_data(c);
    const zendnnl::lowoha::conv::conv_params params
            = make_params(c, d, conv_algo_t::native_direct);
    const nat::conv_family_call_t i8 = nat::conv_int8_call();
    ASSERT_NE(i8.quantization, nullptr);
    nat::conv_exec_args_t args;
    i8.quantization(params, args);
    EXPECT_EQ(args.src_scale, d.src_scale[0]);
    EXPECT_EQ(args.src_zp, d.src_zp[0]);
    EXPECT_EQ(args.ch.wei_scale, d.wei_scale.data());
    EXPECT_EQ(args.ch.wei_per_channel, d.wei_scale.size() == 48u);
    EXPECT_EQ(i8.bias_dt(params), dt::f32);
    const nat::conv_family_call_t b16 = nat::conv_bf16_call();
    EXPECT_EQ(b16.quantization, nullptr);
    EXPECT_EQ(b16.bias_dt(params), params.dtypes.input);
}

namespace {

// A plan line of each case names its family and input as the tables do.
void expect_plan_lines_name(
        const nat::conv_family_desc_t &f, const std::vector<conv_case> &cases) {
    for (const conv_case &c : cases) {
        const std::string head = std::string("[CONV.NATIVE] ") + f.name
                + " src=" + nat::conv_type_name(c.src) + " ";
        SCOPED_TRACE(head);
        EXPECT_EQ(plan_line(c).rfind(head, 0), 0u) << plan_line(c);
    }
}

} // namespace

TEST(ConvNativeFamilies, PlanLinesNameTheInt8FamilyAndInput) {
    const nat::conv_family_desc_t &f
            = nat::conv_family(nat::conv_family_t::int8);
    if (!nat::conv_family_offered(
                f.id, zendnnl::lowoha::matmul::native::native_hw()))
        GTEST_SKIP() << f.isa.refusal;
    conv_case u, s;
    s.src = dt::s8;
    s.dst = dt::s8;
    expect_plan_lines_name(f, {u, s});
}

TEST(ConvNativeFamilies, PlanLinesNameTheBf16FamilyAndInput) {
    const nat::conv_family_desc_t &f
            = nat::conv_family(nat::conv_family_t::bf16);
    if (!nat::conv_family_offered(
                f.id, zendnnl::lowoha::matmul::native::native_hw()))
        GTEST_SKIP() << f.isa.refusal;
    conv_case b;
    b.src = dt::bf16;
    b.dst = dt::bf16;
    expect_plan_lines_name(f, {b});
}
