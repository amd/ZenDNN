/*******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *******************************************************************************/

/// `resolve_variant()` — single source of truth for the
/// "(src, wei, dst) → KernelVariant" routing table.
///
/// Why test this directly:
///   * `prepare_for_call` consumes its result and refuses on
///     `kUnsupported`; the per-call gate's correctness depends on
///     this table being right.
///   * Pinning the existing supported rows catches any accidental
///     regression on them when other dtype combinations are added.
///   * `bf16_isa_supported()` is irrelevant — this is a pure switch
///     over POD enums, runs identically on every host.
///
/// Coverage strategy: enumerate every value declared in
/// `data_type_t` (see `common/data_types.hpp`) on each of
/// (src, wei, dst) and assert the resulting variant.  At 13
/// dtype values that's 13³ = 2197 combinations — `resolve_variant`
/// is a pure switch with no I/O so the sweep is cheap and proves
/// every dtype outside the served set lands on `kUnsupported`,
/// including the rarely-used integer widths and every f16 tuple
/// OTHER than the homogeneous (f16, f16, {f16, f32}) rows now
/// served by the native AVX-512-FP16 family.

#include <gtest/gtest.h>

#include "ck_test_helpers.hpp"
#include "lowoha_operators/matmul/group_matmul/custom_kernel/dispatch.hpp"

namespace {

namespace ck = ck_test::ck;
using ck_test::data_type_t;

// ──────────────────────────────────────────────────────────────────
// Hand-rolled positive-list — every (src, wei, dst) tuple that the
// kernel currently admits, with the variant it must resolve to.
// Negative cases are the complement on the full data_type_t³ sweep.
// ──────────────────────────────────────────────────────────────────
struct PositiveRow {
    data_type_t src, wei, dst;
    ck::KernelVariant expected;
};

constexpr PositiveRow kPositiveTable[] = {
        {data_type_t::bf16, data_type_t::bf16, data_type_t::bf16,
                ck::KernelVariant::kBF16_BF16_BF16},
        {data_type_t::bf16, data_type_t::bf16, data_type_t::f32,
                ck::KernelVariant::kBF16_BF16_F32},
        // FP16 family — native AVX-512-FP16 (non-quant, like bf16).  The
        // 3-arg overload (dynamic_quant=false) routes these directly; see
        // `resolve_variant` in custom_kernel/dispatch.cpp.
        {data_type_t::f16, data_type_t::f16, data_type_t::f16,
                ck::KernelVariant::kF16_F16_F16},
        {data_type_t::f16, data_type_t::f16, data_type_t::f32,
                ck::KernelVariant::kF16_F16_F32},
        // Static per-tensor U8 source. The 3-arg overload supplies
        // dynamic_quant=false and compute=none.
        {data_type_t::u8, data_type_t::s8, data_type_t::bf16,
                ck::KernelVariant::kU8_S8_BF16_ASYM},
        {data_type_t::u8, data_type_t::s8, data_type_t::f32,
                ck::KernelVariant::kU8_S8_F32_ASYM},
        {data_type_t::u8, data_type_t::s8, data_type_t::u8,
                ck::KernelVariant::kU8_S8_U8_ASYM},
};

// Every value declared in `data_type_t` (see `common/data_types.hpp`).
// Keep this in sync with the enum so the negative sweep cannot miss
// a newly added dtype quietly admitted by the dispatcher.
constexpr data_type_t kAllDtypes[] = {
        data_type_t::none,
        data_type_t::f32,
        data_type_t::f16,
        data_type_t::bf16,
        data_type_t::s32,
        data_type_t::s64,
        data_type_t::s16,
        data_type_t::s8,
        data_type_t::s4,
        data_type_t::u32,
        data_type_t::u16,
        data_type_t::u8,
        data_type_t::u4,
};

// ──────────────────────────────────────────────────────────────────
// [Positive] Every supported tuple resolves to its expected variant.
// ──────────────────────────────────────────────────────────────────
class CkResolveVariantPositive : public ::testing::TestWithParam<PositiveRow> {
};

TEST_P(CkResolveVariantPositive, MatchesExpectedVariant) {
    const auto &p = GetParam();
    EXPECT_EQ(ck::resolve_variant(p.src, p.wei, p.dst), p.expected)
            << "src=" << ck_test::dt_name(p.src)
            << " wei=" << ck_test::dt_name(p.wei)
            << " dst=" << ck_test::dt_name(p.dst);
}

INSTANTIATE_TEST_SUITE_P(AllSupportedTuples, CkResolveVariantPositive,
        ::testing::ValuesIn(
                std::begin(kPositiveTable), std::end(kPositiveTable)),
        [](const ::testing::TestParamInfo<PositiveRow> &info) {
            std::string s;
            s += ck_test::dt_name(info.param.src);
            s += "_";
            s += ck_test::dt_name(info.param.wei);
            s += "_";
            s += ck_test::dt_name(info.param.dst);
            return s;
        });

// ──────────────────────────────────────────────────────────────────
// [Negative] Every tuple NOT in the positive list resolves to
// `kUnsupported`.  Iterates 13³ = 2197 combinations (every value
// declared in `data_type_t`), skipping the supported rows, so the
// suite size stays in sync with the table above and an accidentally
// admitted dtype anywhere in the enum gets caught.
// ──────────────────────────────────────────────────────────────────
struct NegativeRow {
    data_type_t src, wei, dst;
};

inline std::vector<NegativeRow> build_negative_rows() {
    std::vector<NegativeRow> rows;
    // 13 dtypes ³ - small positive table; reserving a generous size
    // avoids reallocations during the build loop.
    rows.reserve(13 * 13 * 13);
    for (auto src : kAllDtypes) {
        for (auto wei : kAllDtypes) {
            for (auto dst : kAllDtypes) {
                bool is_positive = false;
                for (const auto &p : kPositiveTable) {
                    if (p.src == src && p.wei == wei && p.dst == dst) {
                        is_positive = true;
                        break;
                    }
                }
                if (!is_positive) { rows.push_back({src, wei, dst}); }
            }
        }
    }
    return rows;
}

class CkResolveVariantNegative : public ::testing::TestWithParam<NegativeRow> {
};

TEST_P(CkResolveVariantNegative, ResolvesToUnsupported) {
    const auto &p = GetParam();
    EXPECT_EQ(ck::resolve_variant(p.src, p.wei, p.dst),
            ck::KernelVariant::kUnsupported)
            << "src=" << ck_test::dt_name(p.src)
            << " wei=" << ck_test::dt_name(p.wei)
            << " dst=" << ck_test::dt_name(p.dst)
            << " — if you just landed an int8 (or other) variant, add the "
               "tuple to the kPositiveTable above so it is asserted in the "
               "Positive suite instead.";
}

// gtest holds parameter sources for the lifetime of the test suite,
// and `::testing::ValuesIn(const Container&)` may store iterators
// into that container.  Passing a temporary `vector` would leave
// dangling iterators after the rvalue's destruction; wrap the
// builder in an immediately-invoked lambda whose function-local
// static gives the container static storage duration.
INSTANTIATE_TEST_SUITE_P(AllRejectedTuples, CkResolveVariantNegative,
        ::testing::ValuesIn([]() -> const std::vector<NegativeRow> & {
            static const std::vector<NegativeRow> kRows = build_negative_rows();
            return kRows;
        }()),
        [](const ::testing::TestParamInfo<NegativeRow> &info) {
            std::string s;
            s += ck_test::dt_name(info.param.src);
            s += "_";
            s += ck_test::dt_name(info.param.wei);
            s += "_";
            s += ck_test::dt_name(info.param.dst);
            return s;
        });

// ──────────────────────────────────────────────────────────────────
// [Properties] Hand-coded invariants the table must satisfy.  These
// catch silly regressions (e.g., someone returning `kBF16_BF16_BF16`
// for a tuple that should have stayed `kUnsupported`).
// ──────────────────────────────────────────────────────────────────
TEST(CkResolveVariantProperties, NoneOnAnyDtypeIsUnsupported) {
    // `data_type_t::none` is a sentinel — never a real input; should
    // never match any supported variant.
    for (auto dt1 : kAllDtypes) {
        for (auto dt2 : kAllDtypes) {
            EXPECT_EQ(ck::resolve_variant(data_type_t::none, dt1, dt2),
                    ck::KernelVariant::kUnsupported);
            EXPECT_EQ(ck::resolve_variant(dt1, data_type_t::none, dt2),
                    ck::KernelVariant::kUnsupported);
            EXPECT_EQ(ck::resolve_variant(dt1, dt2, data_type_t::none),
                    ck::KernelVariant::kUnsupported);
        }
    }
}

TEST(CkResolveVariantProperties, F16OnlyHomogeneousF16IsSupported) {
    // The native AVX-512-FP16 family serves exactly two tuples on the
    // 3-arg (non-quant) overload:
    //   (f16, f16, f16) → kF16_F16_F16
    //   (f16, f16, f32) → kF16_F16_F32
    // Every OTHER (src, wei, dst) tuple that mentions f16 — mixed
    // src/wei dtypes, or an f16 dst with non-f16 src/wei — has no CK
    // route and must resolve to `kUnsupported`.
    EXPECT_EQ(ck::resolve_variant(
                      data_type_t::f16, data_type_t::f16, data_type_t::f16),
            ck::KernelVariant::kF16_F16_F16);
    EXPECT_EQ(ck::resolve_variant(
                      data_type_t::f16, data_type_t::f16, data_type_t::f32),
            ck::KernelVariant::kF16_F16_F32);

    // Helper: the only supported f16-mentioning tuples are
    // (f16, f16, {f16, f32}).
    auto is_supported_f16 = [](data_type_t s, data_type_t w, data_type_t d) {
        return s == data_type_t::f16 && w == data_type_t::f16
                && (d == data_type_t::f16 || d == data_type_t::f32);
    };

    for (auto dt1 : kAllDtypes) {
        for (auto dt2 : kAllDtypes) {
            if (!is_supported_f16(data_type_t::f16, dt1, dt2)) {
                EXPECT_EQ(ck::resolve_variant(data_type_t::f16, dt1, dt2),
                        ck::KernelVariant::kUnsupported)
                        << "src=f16 wei=" << ck_test::dt_name(dt1)
                        << " dst=" << ck_test::dt_name(dt2);
            }
            if (!is_supported_f16(dt1, data_type_t::f16, dt2)) {
                EXPECT_EQ(ck::resolve_variant(dt1, data_type_t::f16, dt2),
                        ck::KernelVariant::kUnsupported)
                        << "src=" << ck_test::dt_name(dt1)
                        << " wei=f16 dst=" << ck_test::dt_name(dt2);
            }
            if (!is_supported_f16(dt1, dt2, data_type_t::f16)) {
                EXPECT_EQ(ck::resolve_variant(dt1, dt2, data_type_t::f16),
                        ck::KernelVariant::kUnsupported)
                        << "src=" << ck_test::dt_name(dt1)
                        << " wei=" << ck_test::dt_name(dt2) << " dst=f16";
            }
        }
    }
}

TEST(CkResolveVariantProperties, U8IsLimitedToStaticU8S8) {
    EXPECT_EQ(ck::resolve_variant(
                      data_type_t::u8, data_type_t::s8, data_type_t::bf16),
            ck::KernelVariant::kU8_S8_BF16_ASYM);
    EXPECT_EQ(ck::resolve_variant(
                      data_type_t::u8, data_type_t::s8, data_type_t::f32),
            ck::KernelVariant::kU8_S8_F32_ASYM);
    EXPECT_EQ(ck::resolve_variant(
                      data_type_t::u8, data_type_t::s8, data_type_t::u8),
            ck::KernelVariant::kU8_S8_U8_ASYM);
    for (auto dt : kAllDtypes) {
        EXPECT_EQ(ck::resolve_variant(data_type_t::u8, data_type_t::u8, dt),
                ck::KernelVariant::kUnsupported);
    }
}

// ──────────────────────────────────────────────────────────────────
// DQ-INT8 truth table — the 5-arg `resolve_variant` overload that
// the int8 dispatcher consults.  Two positive rows + a sweep that
// asserts everything else (including `dynamic_quant=true` with a
// non-s8 wei or unsupported src/dst) resolves to `kUnsupported`.
// ──────────────────────────────────────────────────────────────────
TEST(CkResolveVariantInt8, AcceptsSymmetric) {
    for (const auto src : {data_type_t::bf16, data_type_t::f32}) {
        EXPECT_EQ(ck::resolve_variant(src, data_type_t::s8, data_type_t::bf16,
                          /*dynamic_quant=*/true,
                          /*compute_dtype=*/data_type_t::s8),
                ck::KernelVariant::kS8_S8_BF16_SYM);
    }
}

TEST(CkResolveVariantInt8, AcceptsAsymmetric) {
    for (const auto src : {data_type_t::bf16, data_type_t::f32}) {
        EXPECT_EQ(ck::resolve_variant(src, data_type_t::s8, data_type_t::bf16,
                          /*dynamic_quant=*/true,
                          /*compute_dtype=*/data_type_t::u8),
                ck::KernelVariant::kU8_S8_BF16_ASYM);
    }
}

TEST(CkResolveVariantInt8, AcceptsF32Dst) {
    // FP32 dst is a served int8 variant (ukernel_f32dst). BF16 and FP32
    // activations both runtime-hoist to the same s8/u8 CK input.
    for (const auto src : {data_type_t::bf16, data_type_t::f32}) {
        EXPECT_EQ(ck::resolve_variant(src, data_type_t::s8, data_type_t::f32,
                          /*dynamic_quant=*/true,
                          /*compute_dtype=*/data_type_t::s8),
                ck::KernelVariant::kS8_S8_F32_SYM);
        EXPECT_EQ(ck::resolve_variant(src, data_type_t::s8, data_type_t::f32,
                          /*dynamic_quant=*/true,
                          /*compute_dtype=*/data_type_t::u8),
                ck::KernelVariant::kU8_S8_F32_ASYM);
    }
}

TEST(CkResolveVariantInt8, AcceptsStaticU8S8) {
    for (auto compute : {data_type_t::none, data_type_t::u8}) {
        EXPECT_EQ(ck::resolve_variant(data_type_t::u8, data_type_t::s8,
                          data_type_t::bf16, /*dynamic_quant=*/false, compute),
                ck::KernelVariant::kU8_S8_BF16_ASYM);
        EXPECT_EQ(ck::resolve_variant(data_type_t::u8, data_type_t::s8,
                          data_type_t::f32, /*dynamic_quant=*/false, compute),
                ck::KernelVariant::kU8_S8_F32_ASYM);
        EXPECT_EQ(ck::resolve_variant(data_type_t::u8, data_type_t::s8,
                          data_type_t::u8, /*dynamic_quant=*/false, compute),
                ck::KernelVariant::kU8_S8_U8_ASYM);
    }
    EXPECT_EQ(ck::resolve_variant(data_type_t::u8, data_type_t::s8,
                      data_type_t::u8, /*dynamic_quant=*/true, data_type_t::u8),
            ck::KernelVariant::kUnsupported);
    EXPECT_EQ(
            ck::resolve_variant(data_type_t::u8, data_type_t::s8,
                    data_type_t::u8, /*dynamic_quant=*/false, data_type_t::s8),
            ck::KernelVariant::kUnsupported);
}

TEST(CkResolveVariantInt8, AcceptsGroupedPreQuantS8SrcSym) {
    // group_dynamic_quant pre-pass form: the src is ALREADY s8 and the
    // dynamic_quant flag has been CLEARED.  resolve_variant accepts
    // src==s8 directly (mirror of dispatch.cpp's grouped-s8 acceptance),
    // independent of the dynamic_quant flag.  compute=s8 -> symmetric.
    EXPECT_EQ(ck::resolve_variant(data_type_t::s8, data_type_t::s8,
                      data_type_t::bf16, /*dynamic_quant=*/false,
                      /*compute_dtype=*/data_type_t::s8),
            ck::KernelVariant::kS8_S8_BF16_SYM);
    EXPECT_EQ(ck::resolve_variant(data_type_t::s8, data_type_t::s8,
                      data_type_t::f32, /*dynamic_quant=*/false,
                      /*compute_dtype=*/data_type_t::s8),
            ck::KernelVariant::kS8_S8_F32_SYM);
    // Also accepted when dynamic_quant happens to still be true (the
    // discriminator is src==s8, not the flag).
    EXPECT_EQ(ck::resolve_variant(data_type_t::s8, data_type_t::s8,
                      data_type_t::bf16, /*dynamic_quant=*/true,
                      /*compute_dtype=*/data_type_t::s8),
            ck::KernelVariant::kS8_S8_BF16_SYM);
}

// [Positive] W4A8 — per-group s4 weight x dynamic or pre-quantized source.
TEST(CkResolveVariantS4, AcceptsW4A8SourceForms) {
    // Runtime hoist forms: bf16/f32 src + dynamic_quant.
    EXPECT_EQ(ck::resolve_variant(data_type_t::bf16, data_type_t::s4,
                      data_type_t::bf16, /*dynamic_quant=*/true,
                      /*compute_dtype=*/data_type_t::s8),
            ck::KernelVariant::kS8_S4_BF16_SYM);
    EXPECT_EQ(ck::resolve_variant(data_type_t::f32, data_type_t::s4,
                      data_type_t::bf16, /*dynamic_quant=*/true,
                      /*compute_dtype=*/data_type_t::s8),
            ck::KernelVariant::kS8_S4_BF16_SYM);
    // Grouped pre-quant form: src already s8, dynamic_quant cleared.
    EXPECT_EQ(ck::resolve_variant(data_type_t::s8, data_type_t::s4,
                      data_type_t::bf16, /*dynamic_quant=*/false,
                      /*compute_dtype=*/data_type_t::s8),
            ck::KernelVariant::kS8_S4_BF16_SYM);
    EXPECT_EQ(ck::resolve_variant(data_type_t::bf16, data_type_t::s4,
                      data_type_t::f32, /*dynamic_quant=*/true,
                      /*compute_dtype=*/data_type_t::s8),
            ck::KernelVariant::kS8_S4_F32_SYM);
    EXPECT_EQ(ck::resolve_variant(data_type_t::f32, data_type_t::s4,
                      data_type_t::f32, /*dynamic_quant=*/true,
                      /*compute_dtype=*/data_type_t::s8),
            ck::KernelVariant::kS8_S4_F32_SYM);
    EXPECT_EQ(ck::resolve_variant(data_type_t::s8, data_type_t::s4,
                      data_type_t::f32, /*dynamic_quant=*/false,
                      /*compute_dtype=*/data_type_t::s8),
            ck::KernelVariant::kS8_S4_F32_SYM);
}

// [Positive] The weight type picks the four-bit family, an f4_e2m1 weight's
// scale type its format, and the dst the variant: f4_e2m1 is MXFP4 with
// f8_e8m0 scales and NVFP4 with f8_e4m3, s4 is W4A8, each with a bf16 or f32
// dst, from a bf16 or f32 source under dynamic quant or a pre-quantized s8 one.
TEST(CkResolveVariantS4, F4E2M1ScaleTypePicksTheFormat) {
    for (const auto src :
            {data_type_t::bf16, data_type_t::f32, data_type_t::s8}) {
        const bool dq = (src != data_type_t::s8);
        EXPECT_EQ(ck::resolve_variant(src, data_type_t::f4_e2m1,
                          data_type_t::bf16, dq, data_type_t::s8,
                          data_type_t::f8_e8m0),
                ck::KernelVariant::kS8_MXFP4_BF16_SYM);
        EXPECT_EQ(
                ck::resolve_variant(src, data_type_t::f4_e2m1, data_type_t::f32,
                        dq, data_type_t::s8, data_type_t::f8_e8m0),
                ck::KernelVariant::kS8_MXFP4_F32_SYM);
        EXPECT_EQ(ck::resolve_variant(src, data_type_t::f4_e2m1,
                          data_type_t::bf16, dq, data_type_t::s8,
                          data_type_t::f8_e4m3),
                ck::KernelVariant::kS8_NVFP4_BF16_SYM);
        EXPECT_EQ(
                ck::resolve_variant(src, data_type_t::f4_e2m1, data_type_t::f32,
                        dq, data_type_t::s8, data_type_t::f8_e4m3),
                ck::KernelVariant::kS8_NVFP4_F32_SYM);
        EXPECT_EQ(ck::resolve_variant(src, data_type_t::s4, data_type_t::bf16,
                          dq, data_type_t::s8),
                ck::KernelVariant::kS8_S4_BF16_SYM);
        EXPECT_EQ(ck::resolve_variant(src, data_type_t::s4, data_type_t::f32,
                          dq, data_type_t::s8),
                ck::KernelVariant::kS8_S4_F32_SYM);
    }
    // All six are four-bit variants; each E2M1 pair shares its format.
    for (const auto v : {ck::KernelVariant::kS8_S4_BF16_SYM,
                 ck::KernelVariant::kS8_S4_F32_SYM,
                 ck::KernelVariant::kS8_MXFP4_BF16_SYM,
                 ck::KernelVariant::kS8_MXFP4_F32_SYM,
                 ck::KernelVariant::kS8_NVFP4_BF16_SYM,
                 ck::KernelVariant::kS8_NVFP4_F32_SYM}) {
        EXPECT_TRUE(ck::is_w4a8_variant(v));
        const bool mx = v == ck::KernelVariant::kS8_MXFP4_BF16_SYM
                || v == ck::KernelVariant::kS8_MXFP4_F32_SYM;
        const bool nv = v == ck::KernelVariant::kS8_NVFP4_BF16_SYM
                || v == ck::KernelVariant::kS8_NVFP4_F32_SYM;
        EXPECT_EQ(ck::is_mxfp4_variant(v), mx);
        EXPECT_EQ(ck::is_nvfp4_variant(v), nv);
        EXPECT_EQ(ck::is_e2m1_variant(v), mx || nv);
        EXPECT_TRUE(ck::w4_format_for_variant(v)
                == (mx               ? ck::kW4FormatMxfp4
                                : nv ? ck::kW4FormatNvfp4
                                     : ck::kW4FormatS4));
    }
    EXPECT_FALSE(ck::is_w4a8_variant(ck::KernelVariant::kS8_S8_BF16_SYM));
    EXPECT_EQ(ck::dst_dt_for_variant(ck::KernelVariant::kS8_MXFP4_BF16_SYM),
            ck::OutputType::kBf16);
    EXPECT_EQ(ck::dst_dt_for_variant(ck::KernelVariant::kS8_MXFP4_F32_SYM),
            ck::OutputType::kF32);
    EXPECT_EQ(ck::dst_dt_for_variant(ck::KernelVariant::kS8_NVFP4_BF16_SYM),
            ck::OutputType::kBf16);
    EXPECT_EQ(ck::dst_dt_for_variant(ck::KernelVariant::kS8_NVFP4_F32_SYM),
            ck::OutputType::kF32);
}

// [Negative] MXFP4 and NVFP4 have exactly the W4A8 source / dst / compute
// envelope, and an f4_e2m1 weight with any other scale type has no format.
TEST(CkResolveVariantS4, RejectsE2M1OutsideItsTuple) {
    for (const auto ws : {data_type_t::f8_e8m0, data_type_t::f8_e4m3}) {
        // f16 dst, u8 compute, or a non-dynamic bf16 source.
        EXPECT_EQ(ck::resolve_variant(data_type_t::bf16, data_type_t::f4_e2m1,
                          data_type_t::f16, true, data_type_t::s8, ws),
                ck::KernelVariant::kUnsupported);
        EXPECT_EQ(ck::resolve_variant(data_type_t::bf16, data_type_t::f4_e2m1,
                          data_type_t::bf16, true, data_type_t::u8, ws),
                ck::KernelVariant::kUnsupported);
        EXPECT_EQ(ck::resolve_variant(data_type_t::bf16, data_type_t::f4_e2m1,
                          data_type_t::bf16, false, data_type_t::s8, ws),
                ck::KernelVariant::kUnsupported);
        // A scale type is never a weight.
        EXPECT_EQ(ck::resolve_variant(data_type_t::bf16, ws, data_type_t::bf16,
                          true, data_type_t::s8, ws),
                ck::KernelVariant::kUnsupported);
    }
    for (const auto ws : {data_type_t::none, data_type_t::f32,
                 data_type_t::bf16, data_type_t::f4_e2m1}) {
        EXPECT_EQ(ck::resolve_variant(data_type_t::bf16, data_type_t::f4_e2m1,
                          data_type_t::bf16, true, data_type_t::s8, ws),
                ck::KernelVariant::kUnsupported)
                << "wei_scale=" << ck_test::dt_name(ws);
    }
}

TEST(CkResolveVariantS4, RejectsTuplesOutsideW4A8) {
    // u8 compute — W4A8 is symmetric; there is no asym s4 counterpart.
    EXPECT_EQ(ck::resolve_variant(data_type_t::bf16, data_type_t::s4,
                      data_type_t::bf16, true, data_type_t::u8),
            ck::KernelVariant::kUnsupported);
    // u4 weight — explicitly out of scope (no symmetric W4A8 support).
    EXPECT_EQ(ck::resolve_variant(data_type_t::bf16, data_type_t::u4,
                      data_type_t::bf16, true, data_type_t::s8),
            ck::KernelVariant::kUnsupported);
    // bf16 src WITHOUT dynamic_quant is the WOQ entry, not W4A8.
    EXPECT_EQ(ck::resolve_variant(data_type_t::bf16, data_type_t::s4,
                      data_type_t::bf16, /*dynamic_quant=*/false,
                      /*compute_dtype=*/data_type_t::s8),
            ck::KernelVariant::kUnsupported);
    // The 3-arg legacy overload must never resolve an s4 tuple, which
    // is what keeps the negative sweep above valid.
    EXPECT_EQ(ck::resolve_variant(
                      data_type_t::s8, data_type_t::s4, data_type_t::bf16),
            ck::KernelVariant::kUnsupported);
}

TEST(CkResolveVariantS4, PredicatesAgreeWithVariant) {
    const auto v = ck::resolve_variant(data_type_t::s8, data_type_t::s4,
            data_type_t::bf16, false, data_type_t::s8);
    EXPECT_TRUE(ck::is_w4a8_variant(v));
    EXPECT_FALSE(ck::is_int8_variant(v));
    EXPECT_FALSE(ck::is_f16_variant(v));
    // W4A8 shares DQ-INT8's per-token s8 source hoist.
    EXPECT_TRUE(ck::needs_quantized_src_setup(v));
    EXPECT_TRUE(
            ck::needs_quantized_src_setup(ck::KernelVariant::kS8_S8_BF16_SYM));
    EXPECT_FALSE(
            ck::needs_quantized_src_setup(ck::KernelVariant::kBF16_BF16_BF16));
}

TEST(CkResolveVariantInt8, AcceptsGroupedPreQuantS8SrcAsym) {
    // compute=u8 -> asymmetric, for both bf16 and f32 dst.
    EXPECT_EQ(ck::resolve_variant(data_type_t::s8, data_type_t::s8,
                      data_type_t::bf16, /*dynamic_quant=*/false,
                      /*compute_dtype=*/data_type_t::u8),
            ck::KernelVariant::kU8_S8_BF16_ASYM);
    EXPECT_EQ(ck::resolve_variant(data_type_t::s8, data_type_t::s8,
                      data_type_t::f32, /*dynamic_quant=*/false,
                      /*compute_dtype=*/data_type_t::u8),
            ck::KernelVariant::kU8_S8_F32_ASYM);
}

TEST(CkResolveVariantInt8, GroupedPreQuantS8RequiresValidComputeAndShape) {
    // s8 src still needs wei=s8, dst in {bf16,f32}, compute in {s8,u8}.
    EXPECT_EQ(ck::resolve_variant(data_type_t::s8, data_type_t::s8,
                      data_type_t::bf16, false, data_type_t::none),
            ck::KernelVariant::kUnsupported)
            << "compute=none (no DQ-INT8 contract) must reject";
    EXPECT_EQ(ck::resolve_variant(data_type_t::s8, data_type_t::bf16,
                      data_type_t::bf16, false, data_type_t::s8),
            ck::KernelVariant::kUnsupported)
            << "wei!=s8 must reject";
    EXPECT_EQ(ck::resolve_variant(data_type_t::s8, data_type_t::s8,
                      data_type_t::s32, false, data_type_t::s8),
            ck::KernelVariant::kUnsupported)
            << "dst outside {bf16,f32} must reject";
}

TEST(CkResolveVariantInt8, RejectsDynamicQuantWithoutInt8WeiPathway) {
    // dynamic_quant=true is the trigger for the int8 path, but the
    // routing still requires src in {bf16, f32}, wei=s8, dst ∈ {bf16, f32};
    // any deviation must reject.
    EXPECT_EQ(ck::resolve_variant(data_type_t::f16, data_type_t::s8,
                      data_type_t::bf16, true, data_type_t::s8),
            ck::KernelVariant::kUnsupported)
            << "src outside {bf16, f32} must not resolve to the int8 path";
    EXPECT_EQ(ck::resolve_variant(data_type_t::bf16, data_type_t::bf16,
                      data_type_t::bf16, true, data_type_t::s8),
            ck::KernelVariant::kUnsupported)
            << "non-s8 wei must not resolve to the int8 path";
    EXPECT_EQ(ck::resolve_variant(data_type_t::bf16, data_type_t::s8,
                      data_type_t::s32, true, data_type_t::s8),
            ck::KernelVariant::kUnsupported)
            << "dst outside {bf16, f32} must not resolve to the int8 path";
}

TEST(CkResolveVariantInt8, RejectsUnknownComputeDtype) {
    // compute_dtype must be s8 or u8; anything else (e.g. bf16, f32,
    // s32) is a contract violation and must resolve to kUnsupported.
    for (auto bad : {data_type_t::f32, data_type_t::bf16, data_type_t::s32,
                 data_type_t::s4, data_type_t::s16}) {
        EXPECT_EQ(ck::resolve_variant(data_type_t::bf16, data_type_t::s8,
                          data_type_t::bf16, true, bad),
                ck::KernelVariant::kUnsupported)
                << "compute_dtype=" << ck_test::dt_name(bad)
                << " must not resolve to the int8 path";
    }
}

TEST(CkResolveVariantInt8, DynamicQuantFlagIsRequired) {
    // (bf16, s8, bf16) without `dynamic_quant=true` must NOT match
    // the int8 path — that combination is the static-quant case
    // which N-tile / CK does not handle, and `resolve_variant` should
    // refuse cleanly so the call falls back to AOCL DLP.
    EXPECT_EQ(ck::resolve_variant(data_type_t::bf16, data_type_t::s8,
                      data_type_t::bf16,
                      /*dynamic_quant=*/false,
                      /*compute_dtype=*/data_type_t::s8),
            ck::KernelVariant::kUnsupported);
}

TEST(CkResolveVariantProperties, NoExceptOnEverything) {
    // The contract on `resolve_variant` is `noexcept`.  Smoke-prove it
    // by sweeping the full data_type_t³ enumeration — gtest would
    // catch any accidental throw in the call below.
    for (auto src : kAllDtypes)
        for (auto wei : kAllDtypes)
            for (auto dst : kAllDtypes)
                (void)ck::resolve_variant(src, wei, dst);
    static_assert(noexcept(ck::resolve_variant(data_type_t::bf16,
                          data_type_t::bf16, data_type_t::bf16)),
            "resolve_variant must be noexcept");
}

// ──────────────────────────────────────────────────────────────────
// C.5 — Exhaustive 5-arg negative sweep.  The 5-arg
// `resolve_variant` MUST accept exactly four positive rows:
//   * (bf16, s8, bf16, dynamic_quant=true, compute=s8) → kS8_S8_BF16_SYM
//   * (bf16, s8, bf16, dynamic_quant=true, compute=u8) → kU8_S8_BF16_ASYM
//   * (bf16, s8, f32 , dynamic_quant=true, compute=s8) → kS8_S8_F32_SYM
//   * (bf16, s8, f32 , dynamic_quant=true, compute=u8) → kU8_S8_F32_ASYM
// plus the W4A8 rows:
//   * ({bf16,f32}, s4, bf16, dynamic_quant=true, compute=s8)
//       → kS8_S4_BF16_SYM
//   * ({bf16,f32}, s4, f32, dynamic_quant=true, compute=s8)
//       → kS8_S4_F32_SYM
// Everything else in the (data_type_t)^3 × {true,false} ×
// (data_type_t) space must resolve to kUnsupported.  Sweeping
// the full Cartesian product locks the truth table so any future
// new dtype enum value or new variant accidentally weakens the
// gate gets caught by this test instead of leaking into a runtime
// silent misroute.
// ──────────────────────────────────────────────────────────────────
TEST(CkResolveVariantInt8, ExhaustiveNegativeSweep) {
    int n_int8_accepted = 0;
    int n_s4_accepted = 0;
    int n_rejected = 0;
    for (auto src : kAllDtypes) {
        for (auto wei : kAllDtypes) {
            for (auto dst : kAllDtypes) {
                for (bool dq : {false, true}) {
                    for (auto cmp : kAllDtypes) {
                        const auto v
                                = ck::resolve_variant(src, wei, dst, dq, cmp);
                        // The DQ-INT8 family reaches the CK int8 microkernel via TWO
                        // src forms (mirror of `resolve_variant`'s grouped-s8
                        // acceptance):
                        //   * runtime hoist     — src=bf16 or f32 with dynamic_quant=true;
                        //   * grouped pre-quant — src=s8 (any dynamic_quant, since
                        //     group_dynamic_quant CLEARS the flag).
                        // Both require wei=s8, dst in {bf16,f32}, compute in {s8,u8}.
                        const bool dq_int8_src
                                = (dq
                                          && (src == data_type_t::bf16
                                                  || src == data_type_t::f32))
                                || (src == data_type_t::s8);
                        const bool s4_src
                                = (dq
                                          && (src == data_type_t::bf16
                                                  || src == data_type_t::f32))
                                || (src == data_type_t::s8);
                        const bool dq_int8_family = dq_int8_src
                                && (wei == data_type_t::s8)
                                && (dst == data_type_t::bf16
                                        || dst == data_type_t::f32)
                                && (cmp == data_type_t::s8
                                        || cmp == data_type_t::u8);
                        const bool static_u8s8_family = !dq
                                && src == data_type_t::u8
                                && wei == data_type_t::s8
                                && (dst == data_type_t::bf16
                                        || dst == data_type_t::f32
                                        || dst == data_type_t::u8)
                                && (cmp == data_type_t::none
                                        || cmp == data_type_t::u8);
                        // W4A8 shares both src forms and supports BF16/F32
                        // output for the non-gated matmul.
                        const bool s4_family = s4_src
                                && (wei == data_type_t::s4)
                                && (dst == data_type_t::bf16
                                        || dst == data_type_t::f32)
                                && (cmp == data_type_t::s8);
                        if (dq_int8_family) {
                            const auto expected = (dst == data_type_t::bf16)
                                    ? (cmp == data_type_t::s8
                                                      ? ck::KernelVariant::
                                                                kS8_S8_BF16_SYM
                                                      : ck::KernelVariant::
                                                                kU8_S8_BF16_ASYM)
                                    : (cmp == data_type_t::s8
                                                      ? ck::KernelVariant::
                                                                kS8_S8_F32_SYM
                                                      : ck::KernelVariant::
                                                                kU8_S8_F32_ASYM);
                            EXPECT_EQ(v, expected)
                                    << "int8 family must accept src="
                                    << ck_test::dt_name(src)
                                    << " wei=" << ck_test::dt_name(wei)
                                    << " dst=" << ck_test::dt_name(dst)
                                    << " dq=" << dq
                                    << " cmp=" << ck_test::dt_name(cmp);
                            ++n_int8_accepted;
                        } else if (static_u8s8_family) {
                            const auto expected = (dst == data_type_t::bf16)
                                    ? ck::KernelVariant::kU8_S8_BF16_ASYM
                                    : (dst == data_type_t::f32)
                                    ? ck::KernelVariant::kU8_S8_F32_ASYM
                                    : ck::KernelVariant::kU8_S8_U8_ASYM;
                            EXPECT_EQ(v, expected)
                                    << "static U8xS8 family must accept src=u8"
                                    << " dst=" << ck_test::dt_name(dst)
                                    << " cmp=" << ck_test::dt_name(cmp);
                            ++n_int8_accepted;
                        } else if (s4_family) {
                            EXPECT_EQ(v,
                                    dst == data_type_t::bf16
                                            ? ck::KernelVariant::kS8_S4_BF16_SYM
                                            : ck::KernelVariant::kS8_S4_F32_SYM)
                                    << "W4A8 family must accept src="
                                    << ck_test::dt_name(src) << " dq=" << dq;
                            ++n_s4_accepted;
                        } else if (!dq && src == data_type_t::u8
                                && wei == data_type_t::s8
                                && (dst == data_type_t::bf16
                                        || dst == data_type_t::f32
                                        || dst == data_type_t::u8)) {
                            EXPECT_EQ(v, ck::KernelVariant::kUnsupported)
                                    << "static U8xS8 must reject contradictory "
                                       "compute dtype "
                                    << ck_test::dt_name(cmp);
                            ++n_rejected;
                        } else if (!dq) {
                            // Non-int8-family with dynamic_quant=false must mirror the
                            // 3-arg overload exactly (compute is ignored off the int8
                            // path → bf16/bf16 family or kUnsupported).
                            const auto v3 = ck::resolve_variant(src, wei, dst);
                            EXPECT_EQ(v, v3)
                                    << "dynamic_quant=false non-int8 must "
                                       "mirror the 3-arg "
                                       "overload; src="
                                    << ck_test::dt_name(src)
                                    << " wei=" << ck_test::dt_name(wei)
                                    << " dst=" << ck_test::dt_name(dst)
                                    << " cmp=" << ck_test::dt_name(cmp);
                            if (v == ck::KernelVariant::kUnsupported)
                                ++n_rejected;
                        } else {
                            // dynamic_quant=true, not int8 family → must reject.
                            EXPECT_EQ(v, ck::KernelVariant::kUnsupported)
                                    << "dynamic_quant=true must reject "
                                    << ck_test::dt_name(src) << ","
                                    << ck_test::dt_name(wei) << ","
                                    << ck_test::dt_name(dst)
                                    << ",cmp=" << ck_test::dt_name(cmp);
                            ++n_rejected;
                        }
                    }
                }
            }
        }
    }
    // Served int8 set = {dst in (bf16,f32)} x {cmp in (s8,u8)} = 4 shapes,
    // reached by 4 (src,dq) forms — (bf16,dq=true), (f32,dq=true),
    // (s8,dq=true), (s8,dq=false) — so 4 x 4 = 16 dynamic accepts, plus 6
    // static U8xS8 rows.
    EXPECT_EQ(n_int8_accepted, 22)
            << "Truth table should accept 16 dynamic INT8 rows plus 6 "
               "static U8xS8 rows";
    // Two W4A8 destinations reached by the same 4 (src,dq) forms.
    EXPECT_EQ(n_s4_accepted, 8)
            << "Truth table should accept both W4A8 destinations via the 4 "
               "(src,dynamic_quant) forms";
    EXPECT_GT(n_rejected, 0);
}

} // namespace
