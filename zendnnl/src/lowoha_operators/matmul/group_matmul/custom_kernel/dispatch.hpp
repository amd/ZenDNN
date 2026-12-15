/*******************************************************************************
 * Copyright (c) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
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

/// Group-matmul custom kernel — public dispatcher.
///
/// Serves three per-tile microkernel families through one surface:
/// BF16 (`bf16×bf16→{bf16,f32}`), DQ/static INT8
/// (`{s8,u8}×s8→{bf16,f32,u8}`), and
/// FP16 (native AVX-512-FP16 `f16×f16→{f16,f32}`).  `resolve_variant`
/// is the single source of truth for which (src, wei, dst, …) tuples
/// each family serves.
///
/// Consumed through a single caller: `n_tile_execute` (ALGO 3).  That
/// executor serves both non-fused group_matmul (act=none) and the
/// fused-MoE Op1 (act=swiglu_oai_mul) / Op2 (act=none) paths — the
/// fused-MoE entry routes through the parallel dispatcher, which
/// forwards to n_tile_execute when ALGO 3 is selected, so the dispatcher
/// below sees only one consumer.
///
/// The caller sees just two entry points and one opaque context:
///
///   1.  `prepare_for_call()` — runs once in the caller's single-
///       threaded entry section.  Internally:
///         * runs CPUID + dtype + activation + per-expert contract
///           validation,
///         * picks the pack-NR (`plan_pack_nr`),
///         * builds the per-MR microkernel function-pointer table,
///         * pre-packs every active expert's weight via the LRU pack
///           cache (so the per-tile path never touches the mutex),
///         * computes the L2-friendly sub-tile width.
///       Returns success ⇒ `out.enabled` is true.  Returns failure ⇒
///       `out.enabled` is false; the caller must take the standard
///       path (e.g. `execute_expert_slice` or the standard fused-MoE
///       two-pass path).
///
///   2.  `dispatch_tile()` — runs once per (expert, per-thread N
///       range) inside the caller's OMP region.  Internally chunks the
///       N range into L2-friendly sub-tiles and drives the microkernel
///       through the pre-resolved function-pointer table.  No
///       validation, no mutex, no kernel-table switch in this path.
///
/// Callers only read `ctx.enabled` and `ctx.pack_nr` from the context
/// (the latter for column-split alignment); everything else is owned
/// by the dispatcher and the microkernel.
///
/// The dispatcher surface is intentionally narrow so the underlying
/// kernel implementation (MR/NV specialisations, pack format, ISA
/// targeting) can evolve without breaking callers.
///
/// ── Support matrix (act × dst_dtype) ───────────────────────────────
/// `prepare_for_call` accepts four activation values directly:
/// `none`, `swiglu_oai_mul`, `silu_and_mul`, and `gelu_and_mul`.
/// All three gated kinds use an in-register fused epilogue that
/// halves the output to `[M, N/2]`.  The split-halves variants
/// (silu_and_mul, gelu_and_mul) take caller-side canonical
/// `[gate_cols | up_cols]` W13; the prepack module permutes source
/// columns at pack time so the CK arena physically matches the
/// swiglu_oai_mul interleaved layout — only the kernel-side
/// activation math (silu vs gelu_tanh vs swiglu_oai) differs.
///
/// For BF16 src + BF16 wei — one of the served src/wei families (the
/// FP16 family serves f16 src + f16 wei with the SAME act × dst
/// structure as the BF16 cells below, substituting f16 for bf16: the
/// gated acts are f16-dst ONLY, and f32 dst is served for `act = none`
/// only — gated-act + f32-dst is refused just as it is for BF16; the
/// DQ-INT8 family serves s8 wei; see `resolve_variant` for the full
/// truth table) — the directly-served cells are:
///
///   * (act = none,           dst = bf16) — CK serves via
///       `kBF16_BF16_BF16` matmul-only; epilogue stores BF16.
///   * (act = none,           dst = f32 ) — CK serves via
///       `kBF16_BF16_F32` matmul-only; epilogue stores FP32.
///   * (act = swiglu_oai_mul, dst = bf16) — CK serves via
///       `kBF16_BF16_BF16` with the activation fused in the per-tile
///       epilogue.  Output is the half-width [M, N/2] BF16 tile.
///   * (act = silu_and_mul,   dst = bf16) — CK serves via
///       `kBF16_BF16_BF16` with `silu_and_mul_store_pair` fused in
///       the per-tile epilogue.  Half-width output.  No bias.
///   * (act = gelu_and_mul,   dst = bf16) — CK serves via
///       `kBF16_BF16_BF16` with `gelu_and_mul_store_pair` fused
///       (gelu_tanh polynomial form, within BF16 tolerance of
///       `gelu_erf`).  Half-width output.  No bias.
///   * (gated-act, dst = f32 ) — CK refuses (every gated-act
///       pair-pack store helper writes BF16 only).  Caller falls
///       back to AOCL DLP + a separate FP32 activation pass.
///   * (silu_and_mul / gelu_and_mul, +bias) — CK refuses
///       (`split_halves_act_with_bias_not_fused`).  Bias-into-init
///       under the prepack-permuted layout is a planned follow-up.
///
/// For cells the CK fused path doesn't serve, the production call
/// sequence falls back to a two-pass route (matmul then separate
/// activation):
///
///   * (act = silu_and_mul,   dst = f32) — `dst_dtype = f32`
///       refuses CK fusion (gated-store helpers write BF16 only).
///       Caller passes `act = none` to `prepare_for_call` (CK
///       serves the matmul via `kBF16_BF16_F32`), then runs
///       `group_matmul_moe_act_execute` over the wide
///       `[gate_cols | up_cols]` output.
///   * (act = gelu_and_mul,   dst = f32) — same as `silu_and_mul`.
///   * (silu/gelu, dst = bf16, +bias) — CK refuses
///       (`split_halves_act_with_bias_not_fused`).  Caller falls
///       back through `n_tile_execute`'s tight_split_halves Sequential
///       path (wide [M, N] scratch + apply_gated_act_inplace +
///       memcpy into the tight [M, I] dst).
///
/// The bf16-dst, no-bias silu/gelu cells DO take the direct CK
/// fused path — see the support matrix above for the cells the
/// kernel serves natively.
///
/// Cells the kernel does not serve fall back to AOCL DLP via the
/// caller's standard path (`execute_expert_slice` for non-fused,
/// the two-pass route for fused MoE).  The fallback is always
/// behaviourally equivalent — the distinction is only which
/// implementation runs the matmul and (for swiglu+f32) the
/// activation.
///
/// `bias_dtype` ∈ {none, bf16, f32, f16} for ALL families.  The FP16
/// microkernel seeds its f16 accumulator with an f16 bias directly; the
/// BF16 / DQ-INT8 microkernels widen an f16 bias to fp32 via
/// `_mm512_cvtph_ps` (VCVTPH2PS, part of AVX-512F — no native
/// AVX-512-FP16 ISA required).  `act_dtype` (when `act != none`) must
/// equal `bf16` for the BF16 / DQ-INT8 families, or `f16` for the FP16
/// family, for fused activation; the non-fused activation pass handles
/// its own dtype routing.

#ifndef ZENDNNL_GROUP_MATMUL_CUSTOM_KERNEL_DISPATCH_HPP
#define ZENDNNL_GROUP_MATMUL_CUSTOM_KERNEL_DISPATCH_HPP

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>

#include "common/bfloat16.hpp"
#include "common/data_types.hpp"
#include "common/error_status.hpp"
#include "common/zendnnl_api.hpp"
#include "lowoha_operators/matmul/group_matmul/group_matmul_direct.hpp"
#include "ukernel/bf16_microkernel.hpp"
#include "ukernel/f16_microkernel.hpp"
#include "ukernel/int8_microkernel.hpp"
#include "ukernel/mxfp4_microkernel.hpp"
#include "ukernel/s4_microkernel.hpp"
#include "ukernel/s8_group_sums.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace test_api {
/// Forces `custom_kernel::u8_src_pays()` for the lifetime of a test: 0 off,
/// 1 on; `-1` keeps the CPU check.
ZENDNNL_INLINE_DATA std::atomic<int> s_ck_u8_src_override ZENDNNL_INLINE_INIT(
        {-1});
} // namespace test_api

namespace custom_kernel {

using zendnnl::common::bfloat16_t;
using zendnnl::common::data_type_t;
using zendnnl::common::float16_t;
using zendnnl::error_handling::status_t;
using zendnnl::lowoha::matmul::grp_matmul_gated_act_t;

/// Quick CPUID gate (cached after first call).  Cheap; callers can
/// use this to early-out before building any inputs to
/// `prepare_for_call`.
///
/// NOTE: this is the BF16/INT8 ISA gate ONLY (it returns
/// `avx512bf16_available()`, which the DQ-INT8 VNNI parts are a
/// superset of on our targets).  It is NOT a gate for the FP16
/// family: a pure-FP16 host (AVX-512-FP16 present, AVX-512-BF16
/// absent) can still serve the `kF16_F16_F16` / `kF16_F16_F32`
/// variants even though this returns false.  FP16 callers must
/// early-out on `avx512f16_available()` directly instead; the real
/// per-variant ISA gate lives in `prepare_for_call` (bf16 → BF16,
/// int8 → VNNI, f16 → FP16), so a false here does not preclude the
/// FP16 fast path.
bool bf16_isa_supported();

// ────────────────────────────────────────────────────────────────────
// Kernel variant — which (src, wei, dst) tuple the dispatcher routes to
// ────────────────────────────────────────────────────────────────────
//
// Single per-call discriminator that selects the concrete microkernel
// instantiation `dispatch_tile()` calls.  Set by `prepare_for_call()`
// from the dtype tuple via `resolve_variant()`; read by
// `dispatch_tile()` to switch between kernel paths.
//
// `kBF16_BF16_BF16` and `kBF16_BF16_F32` are the bf16-family
// variants; `kS8_S8_BF16_SYM` / `kU8_S8_BF16_ASYM` (bf16 dst),
// `kS8_S8_F32_SYM` / `kU8_S8_F32_ASYM` (f32 dst), and
// `kU8_S8_U8_ASYM` (static per-tensor U8 source; act=none only) are the INT8
// variants.  The FP16 family adds `kF16_F16_F16` and
// `kF16_F16_F32` (native AVX-512-FP16).  Any tuple outside these
// ten resolves to `kUnsupported` and the caller falls back to DLP.
enum class KernelVariant : uint8_t {
    kUnsupported
    = 0, ///< Not supported by the custom kernel; caller falls back to DLP.
    kBF16_BF16_BF16 = 1, ///< `bf16:bf16:bf16`.
    kBF16_BF16_F32 = 2, ///< `bf16:bf16:f32`.
    kS8_S8_BF16_SYM
    = 3, ///< DQ-INT8 symmetric: src(hoisted s8) × wei(s8) → bf16.
    kU8_S8_BF16_ASYM
    = 4, ///< DQ-INT8 asymmetric: src(hoisted u8) × wei(s8) → bf16.
    kS8_S8_F32_SYM = 5, ///< DQ-INT8 symmetric: src(hoisted s8) × wei(s8) → f32.
    kU8_S8_F32_ASYM
    = 6, ///< DQ-INT8 asymmetric: src(hoisted u8) × wei(s8) → f32.
    kF16_F16_F16 = 7, ///< `f16:f16:f16` (native AVX-512-FP16).
    kF16_F16_F32 = 8, ///< `f16:f16:f32` (native AVX-512-FP16, act=none only).
    kS8_S4_BF16_SYM
    = 9, ///< W4A8: src(s8, per-token) × wei(s4, per-group) → bf16.
    kU8_S8_U8_ASYM = 10, ///< Static per-tensor U8 × symmetric S8 → U8.
    kS8_S4_F32_SYM
    = 11, ///< W4A8: src(s8, per-token) × wei(s4, per-group) → f32.
    /// MXFP4: src(s8, per-token or per-block) × wei(f4_e2m1, f8_e8m0 per
    /// 32) → bf16.
    kS8_MXFP4_BF16_SYM = 12,
    /// MXFP4 as above → f32 (act = none only).
    kS8_MXFP4_F32_SYM = 13,
    /// NVFP4: src(s8, per-token or per-block) × wei(f4_e2m1, f8_e4m3 per
    /// 16, f32 global per expert) → bf16.
    kS8_NVFP4_BF16_SYM = 14,
    /// NVFP4 as above → f32 (act = none only).
    kS8_NVFP4_F32_SYM = 15,
};

/// Is this variant one of MXFP4's (bf16 or f32 dst)?
inline bool is_mxfp4_variant(KernelVariant v) noexcept {
    return v == KernelVariant::kS8_MXFP4_BF16_SYM
            || v == KernelVariant::kS8_MXFP4_F32_SYM;
}

/// Is this variant one of NVFP4's (bf16 or f32 dst)?
inline bool is_nvfp4_variant(KernelVariant v) noexcept {
    return v == KernelVariant::kS8_NVFP4_BF16_SYM
            || v == KernelVariant::kS8_NVFP4_F32_SYM;
}

/// Does this variant run the E2M1 microkernel (MXFP4 or NVFP4)?
inline bool is_e2m1_variant(KernelVariant v) noexcept {
    return is_mxfp4_variant(v) || is_nvfp4_variant(v);
}

/// Is this variant in the W4A8 family?  Its members (s4, MXFP4 and NVFP4
/// weights, each with a bf16 or f32 dst, all with compute s8) share the
/// nibble slab and the shape gates; each has its own `W4Format`.
inline bool is_w4a8_variant(KernelVariant v) noexcept {
    return v == KernelVariant::kS8_S4_BF16_SYM
            || v == KernelVariant::kS8_S4_F32_SYM || is_e2m1_variant(v);
}

/// The pack and microkernel format of a four-bit variant.  Meaningless
/// for the other families, which never read it.
inline W4Format w4_format_for_variant(KernelVariant v) noexcept {
    return is_mxfp4_variant(v)    ? kW4FormatMxfp4
            : is_nvfp4_variant(v) ? kW4FormatNvfp4
                                  : kW4FormatS4;
}

/// Predicate: is this variant in the INT8 family?
///
/// Useful at call sites that branch on bf16 vs DQ-INT8 ahead of the
/// `dispatch_tile()` call (e.g. the N-tile `execute_tile()` body in
/// `group_matmul_n_tile.cpp` that builds the per-tile `src_scale` /
/// `src_zp` / `wei_scale` pointer triple only for the int8 path,
/// leaving them `nullptr` on the bf16 path).  Kept `noexcept` so the
/// optimiser folds it into a single `cmp + or` at every callsite.
inline bool is_int8_variant(KernelVariant v) noexcept {
    return v == KernelVariant::kS8_S8_BF16_SYM
            || v == KernelVariant::kU8_S8_BF16_ASYM
            || v == KernelVariant::kS8_S8_F32_SYM
            || v == KernelVariant::kU8_S8_F32_ASYM
            || v == KernelVariant::kU8_S8_U8_ASYM;
}

/// Predicate: is this variant in the FP16 family?
///
/// Sibling of `is_int8_variant` — call sites that branch on bf16 vs
/// DQ-INT8 vs FP16 ahead of the `dispatch_tile()` call use this to
/// route the FP16 variants to the native-AVX-512-FP16 path.  The FP16
/// family is non-quant (like bf16), so the per-tile call passes null
/// `src_scale` / `src_zp` / `wei_scale` exactly like the bf16 path.
/// Kept `noexcept` so the optimiser folds it into a `cmp + or`.
inline bool is_f16_variant(KernelVariant v) noexcept {
    return v == KernelVariant::kF16_F16_F16 || v == KernelVariant::kF16_F16_F32;
}

/// Does this variant require quantized-source metadata setup? True for every
/// INT8 and W4A8 variant, including static U8 input that needs scalar metadata
/// but no source conversion.
inline bool needs_quantized_src_setup(KernelVariant v) noexcept {
    return is_int8_variant(v) || is_w4a8_variant(v);
}

/// Kernel-store dtype of a resolved variant.  `fill_kernel_table`,
/// `dispatch_tile` and the prompt tile executor share this table, so they
/// agree with `resolve_variant` on the variant → OutputType mapping.
inline OutputType dst_dt_for_variant(KernelVariant v) noexcept {
    switch (v) {
        case KernelVariant::kBF16_BF16_BF16: return OutputType::kBf16;
        case KernelVariant::kBF16_BF16_F32: return OutputType::kF32;
        case KernelVariant::kS8_S8_BF16_SYM: return OutputType::kBf16;
        case KernelVariant::kU8_S8_BF16_ASYM: return OutputType::kBf16;
        case KernelVariant::kS8_S8_F32_SYM: return OutputType::kF32;
        case KernelVariant::kU8_S8_F32_ASYM: return OutputType::kF32;
        case KernelVariant::kU8_S8_U8_ASYM: return OutputType::kU8;
        case KernelVariant::kF16_F16_F16: return OutputType::kF16;
        case KernelVariant::kF16_F16_F32: return OutputType::kF32;
        case KernelVariant::kS8_S4_BF16_SYM: return OutputType::kBf16;
        case KernelVariant::kS8_S4_F32_SYM: return OutputType::kF32;
        case KernelVariant::kS8_MXFP4_BF16_SYM: return OutputType::kBf16;
        case KernelVariant::kS8_MXFP4_F32_SYM: return OutputType::kF32;
        case KernelVariant::kS8_NVFP4_BF16_SYM: return OutputType::kBf16;
        case KernelVariant::kS8_NVFP4_F32_SYM: return OutputType::kF32;
        default: return OutputType::kBf16; // unreachable on the success path
    }
}

/// Bytes per destination element of a resolved variant.
inline size_t dst_elem_bytes(KernelVariant v) noexcept {
    switch (dst_dt_for_variant(v)) {
        case OutputType::kF32: return 4;
        case OutputType::kU8: return 1;
        default: return 2;
    }
}

/// Map a (src, wei, dst, dynamic_quant, compute_dtype) tuple to a
/// `KernelVariant`.  Returns `kUnsupported` for any combination the
/// custom kernel cannot handle (caller then falls back to DLP).
///
/// Truth table:
///
///   * BF16 family (`dynamic_quant == false`):
///     `(bf16, bf16, bf16, _, _)`            → `kBF16_BF16_BF16`
///     `(bf16, bf16, f32 , _, _)`            → `kBF16_BF16_F32`
///
///   * DQ-INT8 family — accepted in TWO equivalent src forms:
///       1. Runtime hoist (legacy): `src ∈ {bf16, f32} && dynamic_quant ==
///          true`; the N-tile executor reorder-quantises it → s8/u8
///          (per-token src_scale) before `dispatch_tile`.
///       2. Grouped pre-quant (`ZENDNNL_ENABLE_GROUP_DQ`, default on):
///          the `group_dynamic_quant` pre-pass already produced an s8
///          src and CLEARED `dynamic_quant`, so `src == s8` arrives
///          directly (dynamic_quant may be false here).
///     `wei` is always `s8`; `compute_dtype` discriminates sym (s8, no
///     src_zp) vs asym (u8, with src_zp); `dst` selects the store dtype.
///     Writing `s8*` for "s8 (pre-quant) or {bf16,f32}+dynamic_quant
///     (runtime hoist)":
///       bf16 dst:
///         `(s8*, s8, bf16, _, s8)`           → `kS8_S8_BF16_SYM`
///         `(s8*, s8, bf16, _, u8)`           → `kU8_S8_BF16_ASYM`
///       f32 dst (Act = none only):
///         `(s8*, s8, f32 , _, s8)`           → `kS8_S8_F32_SYM`
///         `(s8*, s8, f32 , _, u8)`           → `kU8_S8_F32_ASYM`
///
///   * Static per-tensor U8 source (`dynamic_quant == false`):
///     `(u8, s8, bf16, false, {none,u8})`      → `kU8_S8_BF16_ASYM`
///     `(u8, s8, f32 , false, {none,u8})`      → `kU8_S8_F32_ASYM`
///     `(u8, s8, u8  , false, {none,u8})`      → `kU8_S8_U8_ASYM`
///
///   * FP16 family (`dynamic_quant == false`):
///     `(f16, f16, f16, _, _)`               → `kF16_F16_F16`
///     `(f16, f16, f32, _, _)`               → `kF16_F16_F32`  (Act = none only)
///     Both require `avx512f16_available()` at runtime (native
///     AVX-512-FP16); `resolve_variant` maps the tuple regardless, and
///     `prepare_for_call` refuses → DLP when the ISA is absent.
///
///   * Four-bit weights, `s8*` as above:
///     `(s8*, s4     , bf16, _, s8)`        → `kS8_S4_BF16_SYM`
///     `(s8*, s4     , f32 , _, s8)`        → `kS8_S4_F32_SYM`
///     `(s8*, f4_e2m1, bf16, _, s8, f8_e8m0)` → `kS8_MXFP4_BF16_SYM`
///     `(s8*, f4_e2m1, f32 , _, s8, f8_e8m0)` → `kS8_MXFP4_F32_SYM`
///     `(s8*, f4_e2m1, bf16, _, s8, f8_e4m3)` → `kS8_NVFP4_BF16_SYM`
///     `(s8*, f4_e2m1, f32 , _, s8, f8_e4m3)` → `kS8_NVFP4_F32_SYM`
///     with `s8*` here also an f32 source under dynamic quant; an f32 dst
///     takes act = none only.
///     The (weight, scale) pair picks the format (`w4_format_entry`); an
///     f4_e2m1 weight with any other scale type, `none` included, is
///     unsupported.  s4 takes any scale type here; only `matmul_direct`
///     checks it (`validate_w4a8_inputs`, diagnostics on).
///
///   * any other tuple                        → `kUnsupported`
///
/// `noexcept` because it's a pure switch over POD enums — no
/// allocation, no I/O.
KernelVariant resolve_variant(data_type_t src, data_type_t wei, data_type_t dst,
        bool dynamic_quant, data_type_t compute_dtype,
        data_type_t wei_scale_dtype = data_type_t::none) noexcept;

/// BF16-only legacy overload — kept for callers that have not been
/// updated to thread the `dynamic_quant` / `compute_dtype`
/// discriminators yet.  Internally calls the 5-arg form with
/// `dynamic_quant = false` and `compute_dtype = none`, which
/// reduces to the original two-row truth table.
inline KernelVariant resolve_variant(
        data_type_t src, data_type_t wei, data_type_t dst) noexcept {
    return resolve_variant(src, wei, dst,
            /*dynamic_quant=*/false,
            /*compute_dtype=*/data_type_t::none);
}

/// Pick the pack/microkernel NR for one (K, N) shape.  Returns either
/// `kNRMin` (32), `kNRMax` (64), or `0` when no supported NR divides N.
/// Honours the `ZENDNNL_GRP_MATMUL_CUSTOM_KERNEL_NR` env override
/// (parsed via `get_grp_matmul_custom_kernel_nr()` in
/// `group_matmul_parallel_common.hpp`).  Public so `prepack/` and any
/// other auxiliary code can compute the same NR the dispatcher will
/// later pack/dispatch under, ensuring the cache key matches.
int plan_pack_nr(int K, int N);

/// Per-core L2 bytes a custom-kernel tile's working set may fill: 4/5 of
/// the detected L2 (256 KiB when detection reports less than 64 KiB).
/// Cached after the first call.
int64_t ck_l2_budget_bytes();

/// Per-call invariants the per-tile path needs, resolved once.
/// The caller stack-allocates one of these and passes it to every
/// dispatch inside its OMP region.
struct CallContext {
    /// True only if `prepare_for_call()` succeeded — the caller reads
    /// this to decide whether to call `dispatch_tile()` or fall back.
    bool enabled = false;

    /// Resolved kernel variant for this call.  Set by
    /// `prepare_for_call()` via `resolve_variant()`.  On the success
    /// path it is one of the served variants: the two BF16 family variants,
    /// the DQ/static-INT8 variants (including static u8×s8→u8), or one of
    /// the two FP16 family variants (`kF16_F16_F16` / `kF16_F16_F32`).
    /// `dispatch_tile()` reads this
    /// to route to the correct kernel instantiation.
    KernelVariant variant = KernelVariant::kUnsupported;

    /// Pack/microkernel NR (32 or 64).  The caller reads this for the
    /// `aligned_n_split()` column-split alignment so each per-thread
    /// N-tile is a whole number of NR-blocks.
    int pack_nr = 0;

    /// True when this call may pack in place (WEIGHT_CACHE=2, not mixed
    /// mode, `allow_in_place`), so the caller's prepack of the call's other
    /// experts must as well.  Set before the refusal gates; whether a buffer
    /// holds an image is `weight_packed_in_place()`.
    bool pack_in_place = false;

    // ── Internal — fields below are written by `prepare_for_call()`
    // and read only by `dispatch_tile()`.  Callers should not touch.
    int NV = 0; // = pack_nr / 16
    int max_mr = 0; // = max_mr_for_nv(NV), or a prompt kernel's bound
    /// `max_mr` before the prompt kernels raised it, 0 when they did not;
    /// restored when the prompt tile executor does not take the call
    /// (`se_leave_prompt_tile`).
    int base_max_mr = 0;
    /// AUTO deep-K K-blocking engage flag. Set by `prepare_for_call()` only
    /// for a single-expert (`num_ops == 1`) decode-class call and resolved by
    /// `dispatch_tile()` against the shared K-block policy (plus the narrower
    /// INT8-only benchmark override). The remaining dtype-specific,
    /// act=none, bias-free, deep-K, and `M > max_mr` conditions are still
    /// enforced by the per-tile gate.
    bool kblock_auto = false;
    /// Single-expert BF16 / FP16 prompt K chunk (0: the full K): a tile of the
    /// call taller than one MR call accumulates in chunks of this depth.  Set
    /// by `prepare_for_call()` (`se_prompt_kc`) and refitted by the prompt
    /// tile executor (`se_prompt_tile_kc`) before its tiles run.
    int prompt_kc = 0;
    /// Whether the call's prompt tiles may chunk K (`se_prompt_kc_eligible`).
    bool prompt_kc_eligible = false;
    /// True when this call has exactly one expert (`num_ops == 1`).
    /// Gates the o-block-outer loop nesting in `dispatch_tile()`: that
    /// reordering was characterised only on dense single-expert FFN
    /// shapes, so multi-expert MoE frames keep the original MR-call-outer
    /// order until they are measured.  The two orders are numerically
    /// equivalent, so this is a performance-scope guard, not a
    /// correctness one.
    bool single_expert = false;
    // Representative L2-friendly N-chunk width (worst case, sized from
    // the call's m_max).  Kept as a single value for APILOG / debug
    // output; the actual per-expert values live in `subtile_cols_per_expert`
    // below.  Dispatch reads per-expert, not this field.
    int subtile_cols = 0;
    ActivationKind act_kind = ActivationKind::none;
    BiasKind bias_kind = BiasKind::none; // resolved from bias_dtype
    /// DQ-INT8 quant flavour — set by `prepare_for_call()` to
    /// `kU8_Asym` for the asymmetric variants (bf16- or f32-dst) and
    /// `kS8_Sym` otherwise; ignored on the bf16 path.  Baked into the
    /// single `kernel_table_int8` per-MR table by `fill_kernel_table_int8`
    /// (there is one table, not separate sym/asym tables), so the
    /// inner loop does not re-touch the variant discriminator.
    IntCompute compute_int = IntCompute::kS8_Sym;
    /// Dtype of the src/wei scale buffers the microkernel will read.
    /// Set by the N-tile hoist (the dispatcher cannot see the scale
    /// dtype): `kBf16` when the raw bf16 scales are passed straight
    /// through (swiglu_oai_mul / none — the common non-interleaved path,
    /// kernel converts on load), `kF32` when the scales are already f32 OR were
    /// converted+permuted to f32 by the silu/gelu interleave pre-pass.
    /// Ignored on the bf16 (non-quant) path.
    ScaleKind scale_kind = ScaleKind::kF32;
    /// `kernel_table_int8` / `kernel_table_s4` and the deep-K accumulators
    /// read source bytes already XOR-ed with 0x80 (s8 to u8), so every source
    /// pointer passed to `dispatch_tile` / `accumulate_block` must hold such
    /// bytes.  Set by `use_u8_src()`.
    bool src_u8 = false;
    // Per-MR microkernel function pointers.  Slot 0 is unused (MR=0
    // would be a no-op); slots 1..kMaxMR hold the selected specializations.
    // Sized via `kMaxMR` so any future max_mr bump only needs a constant
    // update in `ukernel/bf16_microkernel.hpp`.
    //
    // Three per-family tables, one per served ISA family:
    //   * BF16 family    → `kernel_table`.
    //   * DQ-INT8 family → `kernel_table_int8` (one entry per MR, already
    //       specialised on `compute_int` + `act_kind` at
    //       `prepare_for_call` time).
    //   * FP16 family    → `kernel_table_f16`.
    // Only ONE of the three tables is populated per call (the other two
    // stay zero-initialised); `dispatch_tile()` reads the right table
    // off `variant`.
    bf16_ukernel_fn_t kernel_table[kMaxMR + 1] = {};
    int8_ukernel_fn_t kernel_table_int8[kMaxMR + 1] = {};
    /// FP16 family per-MR table.  Populated only when the variant is
    /// `kF16_F16_F16` / `kF16_F16_F32`; stays zero otherwise.
    /// `dispatch_tile()` reads it off `is_f16_variant(variant)`.
    f16_ukernel_fn_t kernel_table_f16[kMaxMR + 1] = {};
    /// Bias-free act-none FP16 partial-K kernels. Used only by the native
    /// deep-K blocking path; zero for every other family.
    f16_kblock_ukernel_fn_t kernel_table_f16_kblock[kMaxMR + 1] = {};
    /// Single-expert FP16 prompt call: `dispatch_tile()` runs it on
    /// `kernel_table_f16_prompt` (`[NB - 1][MR]`, MR up to `max_mr`) and
    /// leaves `kernel_table_f16` unused.
    bool f16_prompt = false;
    f16_prompt_ukernel_fn_t kernel_table_f16_prompt[kF16PromptNb]
                                                   [kMaxF16PromptMr + 1]
            = {};
    /// FP32-destination act=none prompt kernels an F16-destination call's K
    /// chunks accumulate with (`prompt_kc_eligible` F16 variant only).
    f16_prompt_ukernel_fn_t kernel_table_f16_prompt_f32[kF16PromptNb]
                                                       [kMaxF16PromptMr + 1]
            = {};
    /// W4A8 per-MR table; zero for every other variant.  Valid MR
    /// range is `1..max_mr_for_nv_s4(NV)`, tighter than the int8
    /// table's.
    w4a8_ukernel_fn_t kernel_table_s4[kMaxMR + 1] = {};
    /// Q4_K specialization of the same table. Used when the tile has an
    /// offset buffer. The plain table is the Q4_0 kernel.
    w4a8_ukernel_fn_t kernel_table_s4_offset[kMaxMR + 1] = {};
    /// The MXFP4 variant's per-MR table, filled instead of
    /// `kernel_table_s4`; zero for every other variant.  Valid MR range is
    /// `1..max_mr_for_nv_mxfp4(NV)`.
    mxfp4_ukernel_fn_t kernel_table_mxfp4[kMaxMR + 1] = {};

    /// CK execution K-group size: W4A8's scale group or 32 for Q8. Zero for
    /// ordinary INT8 and floating-point variants.
    int group_size = 0;
    /// Group stride in the caller's `{G, N}` weight-scale buffer: the
    /// expert's FULL N, not the tile width, because an N-tile slices
    /// columns out of that buffer without repacking it.
    int wei_scale_grp_stride = 0;
    /// Number of activation scales per row. One preserves the existing
    /// per-token `{M,1}` path; values greater than one select `{M,G}` and must
    /// match `K / group_size`.
    int src_scale_groups = 1;

    /// Maximum experts per call we cache packed pointers for.  Must
    /// match (or exceed) each caller's own expert-count cap.
    static constexpr int kMaxExperts = 256;
    /// Call-scoped leases for final BF16, FP16, INT8, or W4A8 CK packs derived
    /// from AOCL-DLP blocked inputs. AOCL unreorders into temporary raw storage
    /// and CK packs directly into the cached final arena. Keeping the leases
    /// here prevents eviction or explicit clear from freeing a pack while a CK
    /// tile uses it.
    std::array<std::shared_ptr<void>, kMaxExperts>
            aocl_custom_kernel_weight_leases {};
    /// Each expert's f32 weight global (`wei_global_scale`), which only the
    /// E4M3-scale kernel reads.
    std::array<float, kMaxExperts> wei_globals {};
    std::array<const bfloat16_t *, kMaxExperts> packed_ptrs {};
    /// DQ-INT8 packed-weight pointers (signed `int8_t *`).  Populated
    /// when the variant is `kS8_S8_BF16_SYM` / `kU8_S8_BF16_ASYM`;
    /// stays all-null on the bf16 path.  Layout per o-block is
    /// `[K_pad/4][pack_nr][4]` weight bytes followed by `[pack_nr]
    /// int32` per-column compensation (see pack.hpp); `dispatch_tile()`
    /// passes the raw `int8_t *` to the microkernel which reads the
    /// compensation row by byte arithmetic.
    std::array<const int8_t *, kMaxExperts> packed_ptrs_int8 {};
    /// FP16 packed-weight pointers (`float16_t *`).  Populated when the
    /// variant is `kF16_F16_F16` / `kF16_F16_F32`; stays all-null on the
    /// bf16 / int8 paths.  Layout per o-block is the plain
    /// `[K][pack_nr]` FP16 slab (no K-interleave / compensation; see
    /// pack.hpp).  `dispatch_tile()` passes the raw `float16_t *` to the
    /// FP16 microkernel.
    std::array<const float16_t *, kMaxExperts> packed_ptrs_f16 {};
    /// W4A8 packed-weight pointers (nibble slab, layout in pack.hpp);
    /// all-null for every other variant.
    std::array<const int8_t *, kMaxExperts> packed_ptrs_w4 {};

    /// Per-expert L2-friendly N-chunk width (cols).  Sized individually
    /// so small-M experts (low A footprint) get a wider subtile with
    /// better B reuse, while large-M experts (higher A footprint) stay
    /// conservative.  Formula: same L2-budget arithmetic as the global
    /// `subtile_cols`, but using the expert's own M.  Populated in
    /// `prepare_for_call`; read directly in `dispatch_tile` via
    /// `packed_ptrs`-indexed `expert_idx`.  Zero for inactive experts.
    std::array<int, kMaxExperts> subtile_cols_per_expert {};

    /// Caller-owned packed-weight pointers — populated only when the
    /// library-wide weight-cache toggle is OFF
    /// (`matmul_config_t::get_weight_cache() == 0`, i.e. `cache_off`).  In
    /// that mode `prepare_for_call()` routes each per-expert pack through
    /// `get_or_pack_weight_bf16(..., disable_cache=true)`, which
    /// allocates a fresh aligned buffer per call and skips the LRU
    /// singleton; the resulting raw pointer is stored here AND
    /// aliased into `packed_ptrs[i]` so `dispatch_tile()` reads it
    /// transparently (the dispatcher cannot distinguish a cache-
    /// served pointer from a caller-owned one — that's by design).
    ///
    /// Lifetime: owned by this `CallContext` instance.
    /// `release_owned_buffers()` frees every non-null slot via
    /// `free_owned_packed_weight()` and zeroes the array; the
    /// destructor calls it unconditionally, and `prepare_for_call()`
    /// calls it before its `out = CallContext{}` reset so a context
    /// reused across calls does not leak the previous call's
    /// buffers.  In the cache-enabled mode (the default) every slot
    /// stays `nullptr` and `release_owned_buffers()` is a cheap no-op.
    std::array<const bfloat16_t *, kMaxExperts> owned_packed_ptrs {};
    /// DQ-INT8 sibling of `owned_packed_ptrs` — caller-owned int8
    /// packed-weight pointers, used in the `weight_cache_type == 0`
    /// (cache-off) branch.  Freed via `free_owned_packed_weight_int8()`.  Same
    /// lifetime contract as the bf16 array; the destructor /
    /// `release_owned_buffers()` zero both on exit.
    std::array<const int8_t *, kMaxExperts> owned_packed_ptrs_int8 {};
    /// FP16 sibling of `owned_packed_ptrs` — caller-owned FP16 packed-
    /// weight pointers, used in the `weight_cache_type == 0` (cache-off
    /// mode) branch only. Under WC=2 an eligible FP16 pack may alias the
    /// caller's weight through `packed_ptrs_f16`; that caller memory is
    /// recorded as an in-place cache entry and this owned slot stays null.
    /// Freed via `free_owned_packed_weight_f16()`. Same lifetime contract as
    /// the bf16 array; the destructor / `release_owned_buffers()` zero it.
    std::array<const float16_t *, kMaxExperts> owned_packed_ptrs_f16 {};
    /// W4A8 sibling of `owned_packed_ptrs`: cache-off branch only,
    /// freed via `free_owned_packed_weight_w4()`.
    std::array<const int8_t *, kMaxExperts> owned_packed_ptrs_w4 {};

    /// Free every caller-owned packed buffer this context holds and
    /// zero the `owned_packed_ptrs` array.  Idempotent and safe to
    /// call at any time (frees only non-null slots).  Does NOT touch
    /// `packed_ptrs` — when a slot in `owned_packed_ptrs` is non-null
    /// the matching `packed_ptrs[i]` aliases it and becomes dangling
    /// after this call, which is the expected post-condition: the
    /// dispatcher must not read `packed_ptrs` after a successful
    /// `release_owned_buffers()` unless `prepare_for_call()` has
    /// repopulated the context.
    void release_owned_buffers();

    /// Reset every field to its post-construction default WITHOUT
    /// leaking caller-owned packed buffers from a previous use of
    /// the same context.  Order is important: free first (via
    /// `release_owned_buffers()`), THEN zero the rest of the state.
    /// Used by `prepare_for_call()` to start each call from a clean
    /// slate when a single `CallContext` is reused across multiple
    /// `group_matmul_direct(...)` invocations.  Replaces the
    /// previous `out = CallContext{}` idiom that relied on a default
    /// move-assignment operator — that operator is now deleted to
    /// prevent silent double-frees on the owning pointer array.
    void reset();

    /// Non-copyable / non-movable.  `release_owned_buffers()` runs in
    /// the destructor and freeing the same pointer twice would crash
    /// the process; defaulting copy/move would silently duplicate
    /// the owning pointers.  Callers stack-allocate a single
    /// `CallContext` per `prepare_for_call() + dispatch_tile()`
    /// scope (the typical idiom for both `group_matmul_direct` and
    /// `group_matmul_fused_moe`); state reuse across calls goes
    /// through `reset()` above.
    CallContext() = default;
    ~CallContext() { release_owned_buffers(); }
    CallContext(const CallContext &) = delete;
    CallContext &operator=(const CallContext &) = delete;
    CallContext(CallContext &&) = delete;
    CallContext &operator=(CallContext &&) = delete;
};

/// One-shot per-call prep (single-threaded).  See header doc for what
/// this function owns.  Caller passes the per-expert vectors it
/// already has on hand; the dispatcher reads what it needs.
///
/// SCOPE NOTE — the dtype contract (single source of truth).
///   `src_dtype` / `wei_dtype` / `dst_dtype` are the matmul A / B / C
///   dtypes (typically read from `params[0].dtypes.{src,wei,dst}`).
///   The dispatcher trusts the caller has already validated cross-
///   expert uniformity (every expert in the call shares these dtypes).
///
///   The (src, wei, dst) tuple is routed through `resolve_variant()`,
///   which is the SINGLE source of truth for what the custom kernel
///   can serve.  Its current truth table:
///
///     SUPPORTED (returns `out.enabled = true`):
///       (bf16, bf16, bf16)  -> kBF16_BF16_BF16
///       (bf16, bf16, f32 )  -> kBF16_BF16_F32
///       (f16 , f16 , f16 )  -> kF16_F16_F16   (native AVX-512-FP16;
///                              additionally gated on avx512f16_available())
///       (f16 , f16 , f32 )  -> kF16_F16_F32   (act=none only)
///       DQ-INT8 family (dynamic_quant=true, or s8 src, with wei=s8):
///         (s8*, s8, {bf16,f32}) + compute_dtype ∈ {s8, u8}
///                             -> kS8/U8_S8_{BF16,F32}_{SYM,ASYM}
///                              (see the DQ-INT8 truth table on
///                              `resolve_variant` above)
///       Static per-tensor U8 source:
///         (u8, s8, {bf16,f32,u8}) + dynamic_quant=false
///                             -> kU8_S8_{BF16,F32,U8}_ASYM
///
///     REJECTED (returns failure -> caller falls back to DLP):
///       Anything else, including:
///         (f32 , f32 , *   )  -- no FP32-src GEMM in this kernel
///         (f32 , bf16, *   )  -- mixed-precision src
///         (bf16, bf16, f16 )  -- f16 dst requires f16 src+wei (the
///                                FP16 family is homogeneous f16 only;
///                                mixed bf16-src/f16-dst is not served)
///         any other mixed / unsupported dtype tuple
///
///   On a rejected tuple the caller is expected to take its standard
///   path (e.g., AOCL DLP via `execute_expert_slice`) — failure to
///   do so will trip the `ctx.variant != kUnsupported` debug assert
///   in `dispatch_tile()`.
///
/// `act_dtype` is consulted only when `act != ActivationKind::none`; for
/// `act = none` the dispatcher skips the act-dtype check so callers
/// that pass `act_dtype = none` (plain GEMM, no activation) are
/// accepted transparently.  When a fused activation IS present the
/// required `act_dtype` is family-dependent: `bf16` for the BF16 /
/// DQ-INT8 families, `f16` for the FP16 family (their fused gated
/// store helpers write bf16 and f16 respectively).
///
/// `bias_dtype` must be one of `{none, bf16, f32, f16}` for the BF16,
/// DQ-INT8, and FP16 families. An f16 bias is loaded by the FP16 microkernel
/// and widened via `_mm512_cvtph_ps` (AVX-512F, no native AVX-512-FP16
/// ISA) by the BF16 / DQ-INT8 microkernels.  `none` means
/// no bias at all (per-expert bias pointers are expected to be null).
/// Any other value (e.g. s8) causes `out.enabled` to be left false and
/// the caller falls back to its standard path.  The dispatcher resolves
/// this into `out.bias_kind` which the microkernel branches on once
/// per tile (no specialisation explosion).
///
/// Activation contract:
///   * `none` — plain matmul. Family dst (BF16 or FP16) and F32 admitted.
///   * `swiglu_oai_mul` — fused in the per-tile epilogue (caller-
///     side interleaved [g0,u0,g1,u1,...] layout puts (gate, up)
///     pairs on every 32-col tile).  Halved output width.
///     Family dst ONLY (BF16 or FP16); gated F32 dst is rejected by
///     the family microkernel selector.
///   * `silu_and_mul` / `gelu_and_mul` — ALSO fused in the per-tile
///     epilogue (via `silu_and_mul_store_pair` and
///     `gelu_and_mul_store_pair` respectively).  Caller passes
///     canonical split-halves `[gate_cols | up_cols]` W13; the
///     prepack module re-permutes source columns so the CK arena
///     physically matches the swiglu_oai_mul interleaved layout —
///     silu and gelu only differ in the kernel-side activation
///     math, not in the pack layout.  Halved output width.
///     Refusal conditions, both routed back through the caller's
///     fallback path:
///       * `dst_dtype = f32` (gated-store helpers write the family
///         dtype only) → caller takes the two-pass route described in
///         the file header (act = none + `group_matmul_moe_act_
///         execute`).
///       * `bias_dtype != none` (bias-into-init under the
///         prepack-permuted layout is a planned follow-up) →
///         `n_tile_execute` routes to the Sequential tight_split_
///         halves fallback.
///
/// `is_weights_const` is the framework's per-expert constancy hint
/// (matches the public API contract on `group_matmul_direct`).  The
/// custom kernel uses a process-wide pack cache keyed on the source
/// weight pointer; if a caller flags expert `i` as variable
/// (`is_weights_const[i] == false`) the cache may serve a stale pack
/// when the underlying weight buffer is mutated in-place between
/// calls.  The CK runtime has no per-expert "skip cache" branch
/// (unlike AOCL DLP's `run_dlp(...)`), so we conservatively REFUSE
/// the entire call when any active expert is non-const, falling
/// back to the standard AOCL DLP path which honours the flag at
/// runtime.  Empty `is_weights_const` means "treat every entry as
/// const" (legacy behaviour for callers that don't pass it).
///
/// On failure `out.enabled` is left false and the caller takes its
/// standard path (e.g. `execute_expert_slice` + separate activation).
/// `dynamic_quant` + `compute_dtype` discriminate the DQ-INT8
/// family from the BF16 family.  Both default to "off / none" so
/// existing callers that haven't been ported to the int8 path
/// continue to engage the bf16 microkernel unchanged.
///
/// DQ-INT8 acceptance (mirrored from `resolve_variant`):
///   * `(src=bf16, wei=s8, dst=bf16, dynamic_quant=true,
///      compute_dtype=s8)` → `kS8_S8_BF16_SYM` (per-token
///      symmetric — no src_zp expected at dispatch time).
///   * `(src=bf16, wei=s8, dst=bf16, dynamic_quant=true,
///      compute_dtype=u8)` → `kU8_S8_BF16_ASYM` (per-token
///      asymmetric — caller will pass a non-null `src_zp` to
///      `dispatch_tile()`).
/// Any other (dynamic_quant=true) tuple falls through to
/// `kUnsupported` and the caller's standard path takes over.
status_t prepare_for_call(grp_matmul_gated_act_t act, data_type_t src_dtype,
        data_type_t wei_dtype, data_type_t dst_dtype, data_type_t act_dtype,
        data_type_t bias_dtype, const std::vector<bool> &transA,
        const std::vector<bool> &transB, const std::vector<int> &M,
        const std::vector<int> &N, const std::vector<int> &K,
        const std::vector<int> &ldb, const std::vector<float> &alpha,
        const std::vector<float> &beta, const std::vector<const void *> &weight,
        const std::vector<bool> &is_weights_const, CallContext &out,
        bool dynamic_quant = false,
        data_type_t compute_dtype = data_type_t::none,
        // Per-expert "weight is already CK-VNNI-packed" signal (from the
        // matmul caller's `mem_format_b == 'r'`).  When non-empty and
        // `weights_prepacked[i] == true`, `weight[i]` is NOT a raw weight
        // but the exact VNNI-packed buffer the microkernel consumes (as
        // produced by the moe_custom_kernel weight-prepack, e.g. via
        // `group_reorder` -> `prepack_weight_into_*`).  Those experts skip
        // the pack entirely: `packed_ptrs[i]` (or `packed_ptrs_int8[i]`) is
        // aliased to the caller's buffer and the LRU cache is NOT touched
        // (caller owns the buffer lifetime).  Empty vector ⇒ no expert is
        // prepacked (the default — every weight is packed as before).
        const std::vector<bool> &weights_prepacked = {},
        // CK execution group size: required by W4A8 and set to 32 for the
        // Q8 per-group kernel. Zero for ordinary INT8 families.
        int group_size = 0, int wei_scale_grp_stride = 0,
        // Per-expert AOCL-DLP-blocked provenance. Unlike
        // `weights_prepacked`, these buffers are NOT CK-ready. A true slot is
        // unreordered and cached only after CK validation succeeds; AOCL
        // fallbacks continue to own and consume the original blocked pointer.
        const std::vector<bool> &weights_aocl_prepacked = {},
        int32_t num_threads = 0, int32_t weight_cache_mode = -1,
        // False when the caller already knows it will not run the kernel
        // on this context (e.g. a wide fused epilogue the kernel cannot
        // write).  The packs then stay out of place under WEIGHT_CACHE=2,
        // since the caller's fallback reads the raw weight.
        bool allow_in_place = true,
        const std::vector<size_t> &wei_capacities = {},
        // W4A8 only: 1 for `{M,1}`, G for matching `{M,G}` / `{G,N}`.
        int src_scale_groups = 1,
        // Subset of weights_aocl_prepacked whose physical image was produced
        // by the symmetric-S8 reorder rather than the plain S8 reorder.
        const std::vector<bool> &weights_aocl_sym_prepacked = {},
        // Group metadata for that symmetric AOCL inverse. Separate from
        // group_size, which selects the CK Q8/S4 execution layout.
        int aocl_unreorder_group_size = 0,
        // Per-expert weight scales and their row strides, read only for a
        // format that stores them in its pack (MXFP4's f8_e8m0 or NVFP4's
        // f8_e4m3 `{G, N}` bytes, each expert with its own N).
        const std::vector<const void *> &pack_scales = {},
        const std::vector<int> &pack_scale_ld = {},
        // Per-expert native-BRGEMM-packed provenance. These buffers are
        // unreordered and converted to the CK layout after validation.
        const std::vector<bool> &weights_native_prepacked = {},
        // Concrete width carried by caller-prepacked CK tags. Zero keeps the
        // ordinary planner/env selection used for raw/AOCL/native weights.
        int caller_prepacked_pack_nr = 0,
        // Tells MXFP4 from NVFP4 (`resolve_variant`).
        data_type_t wei_scale_dtype = data_type_t::none,
        // Per-expert f32 weight globals, which NVFP4 requires.
        const std::vector<float> &wei_globals = {});

// (`PackProbeStats` and `warm_pack_all_custom_kernel_experts` moved
// to `group_matmul/prepack/prepack_custom_kernel.{hpp,cpp}` so the
// dispatcher header keeps only the per-call public surface.  See
// that header for the warm-pack contract; the per-ALGO entries in
// `prepack/prepack.{hpp,cpp}` decide when to call it.)

/// Per-tile dispatch.  Runs inside the caller's OMP region.  Trusts
/// every input (the caller already vetted them through
/// `prepare_for_call()`), pulls the pre-resolved packed weight pointer
/// from `ctx.packed_ptrs[expert_idx]` and chunks the per-thread N
/// range into `ctx.subtile_cols` blocks before calling the microkernel.
///
/// Arguments mirror the per-tile call site in the caller:
///   * `expert_idx` — raw expert index (caller's `e`; per-expert order
///                    is independent of this API as long as
///                    `packed_ptrs[expert_idx]` was set during prep).
///   * `n_tile`     — width of this thread's N range (multiple of
///                    `ctx.pack_nr`, from `aligned_n_split`).
///   * `col_start`  — wide-N column offset of this thread's range
///                    within the expert's full N (multiple of
///                    `ctx.pack_nr`).
///   * `tight_dst`  — caller's output base for this expert.  When the
///                    context was prepared with act=swiglu_oai_mul
///                    this is the halved [M, N/2] tight arena;
///                    otherwise it is the wide [M, N] destination.
/// `src_scale` / `src_zp` / `wei_scale` are consumed only on the INT8 and
/// W4 paths.  On the BF16/FP16 path the caller must pass `nullptr`
/// explicitly.  `src_group_sums` is for a format that needs them
/// (`w4_needs_src_group_sums`): `s8_group_sums` of the `M` rows of `src`, or
/// nullptr to compute them per row chunk.
/// Layout contract (INT8 only):
///   * `src_scale` — `M` row values or one scalar.
///                   The dispatcher slices only the vector form.
///   * `src_zp`    — `M` row values, one scalar, or nullptr for symmetric calls.
///                   Required when variant is `kU8_S8_BF16_ASYM`,
///                   ignored when variant is `kS8_S8_BF16_SYM`.
///   * `wei_scale` — `N` values (one per output column), or one scalar.
///                   Static U8xS8 supports both forms; the dispatcher slices
///                   only the vector form.
///   * `int8_epilogue` — mandatory granularity/requantization descriptor.
///                   Legacy per-token/per-channel callers pass a default-
///                   constructed value.
void dispatch_tile(const CallContext &ctx, int expert_idx, int M, int K,
        int n_tile, int col_start, const void *src, int lda,
        const void *bias, // per `ctx.bias_kind`; nullptr when BiasKind::none
        void *tight_dst, int tight_ldc, const void *src_scale,
        const int32_t *src_zp, const void *wei_scale,
        const Int8EpilogueConfig &int8_epilogue,
        const int32_t *src_group_sums = nullptr,
        // Q4_K per-group offset, same layout and dtype as wei_scale.
        // Null for every other kernel.
        const void *wei_zp = nullptr);

/// Whether the u8-source DQ-INT8 kernels repay their source copy on this
/// CPU: the group matmul machine view's rule (`grp_machine::dot_rates_t::
/// u8_src_pays`).  The per-broadcast XOR they drop measured ~15% of the NR32
/// K-loop on AMD family 1Ah models 50h-5Fh (Zen 6 server, Venice) and nothing
/// on Zen 4 or Zen 5 (which includes family 1Ah models 60h-7Fh), where the
/// copy costs 1-3%.
bool u8_src_pays();

/// Whether `use_u8_src()` can switch this prepared call, on a CPU where it
/// pays: DQ-INT8 NV=2 `kS8_Sym` outside the group-32 kernels, or W4A8 at pack
/// NR 32 (whose prompt tiles sum on those DQ-INT8 kernels).
inline bool u8_src_eligible(const CallContext &ctx) noexcept {
    if (!ctx.enabled) return false;
    const bool int8 = is_int8_variant(ctx.variant) && ctx.NV == 2
            && ctx.compute_int == IntCompute::kS8_Sym && ctx.group_size != 32;
    // The u8-source and unpacked kernels read INT4 nibbles.
    const bool w4a8 = is_w4a8_variant(ctx.variant)
            && w4_format_for_variant(ctx.variant) == kW4FormatS4
            && ctx.pack_nr == 32;
    return (int8 || w4a8) && u8_src_pays();
}

/// Switches a `u8_src_eligible()` call to the kernels that read source bytes
/// already XOR-ed with 0x80, whose K-loop then skips that XOR on every
/// broadcast.  Returns false and leaves `ctx` unchanged for any other call.
bool use_u8_src(CallContext &ctx);

/// Undoes `use_u8_src()`: back to the kernels that read s8 source bytes.
void use_s8_src(CallContext &ctx);

/// Writes `rows` rows of `cols` s8 bytes from `src` (row stride `lda`) to
/// `dst` (row stride `ldd`), each byte XOR-ed with 0x80: the source bytes a
/// `use_u8_src()` call reads.
void copy_s8_rows_as_u8(const int8_t *src, int64_t lda, uint8_t *dst,
        int64_t ldd, int rows, int cols);

/// Block-level pieces for executors that partition a call themselves
/// (`single_expert/single_expert_executor`).  A block is one `ctx.pack_nr`
/// wide column block of the expert's packed weight.
///   * `accumulate_block` writes the partial sums of K range [`k_begin`, `k_end`)
///     of `block` for `M` rows (`src` points at the first row) to `acc`
///     (`M` x `ctx.pack_nr`, row stride `ctx.pack_nr`): s32 for DQ-INT8, f32
///     for BF16.  `add` accumulates onto `acc`.  `mr_cap` (0: the context's
///     `max_mr`) bounds the rows per microkernel call.  The range bounds are
///     multiples of `block_k_step`.
///   * `finish_block` turns full-K sums into the destination block at column
///     `block * pack_nr` of `dst` (`dst` and `src_scale` point at the first
///     row; `wei_scale` at column 0).
/// Supported: symmetric DQ-INT8 (s8 compute, BF16 dst, per-token src and
/// per-channel wei scales, no post-ops) and BF16 weights (BF16 or F32 dst),
/// act=none, bias-free.  DQ-INT8 sums are exact; BF16 sums are f32, so
/// splitting K can change the last bit of the f32 result.
bool block_api_supported(const CallContext &ctx, const void *bias,
        const void *src_zp, const Int8EpilogueConfig &int8_epilogue);
int block_k_step(const CallContext &ctx);
size_t block_dst_elem_bytes(const CallContext &ctx);
size_t block_scale_elem_bytes(const CallContext &ctx);
void accumulate_block(const CallContext &ctx, int expert_idx, int M, int K,
        int block, int k_begin, int k_end, const void *src, int lda, void *acc,
        bool add, int mr_cap);
void finish_block(const CallContext &ctx, int expert_idx, int M, int K,
        int block, const void *acc, const void *src_scale,
        const void *wei_scale, void *dst, int ldc);

} // namespace custom_kernel
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // ZENDNNL_GROUP_MATMUL_CUSTOM_KERNEL_DISPATCH_HPP
