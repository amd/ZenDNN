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

#include "lowoha_operators/matmul/matmul_native/brgemm/looper/native_brgemm_looper.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <optional>
#include <string>

#include "common/zendnnl_compat.hpp"
#include "common/zendnnl_global.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/gemv/native_gemv_ukernel.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/native_kernel_registry.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/looper/native_exec.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/looper/native_family_exec.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/looper/native_partition.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_plan_line.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_planner.hpp"
#include "lowoha_operators/matmul/matmul_native/common/cost_model.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_epilogue.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_format.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_pack.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_utils.hpp"
#include "lowoha_operators/matmul/matmul_native/native_layout_policy.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

using zendnnl::common::dtype_info;
using zendnnl::common::size_of;
using zendnnl::error_handling::apilog_verbose;
using zendnnl::error_handling::apilog_verbose_enabled;
using zendnnl::error_handling::log_error;
using zendnnl::error_handling::log_info;

namespace {

/// native_copy_transposed of a source of T.
template <typename T>
void copy_transposed(const T *src, int lda, int M, int K, T *dst, int side,
        int threads, int64_t par_min) {
    const int m_blocks = ceil_div(M, side);
    const bool parallel = static_cast<int64_t>(M) * K >= par_min;
    native_for(m_blocks, threads, parallel, [=](int mbk) {
        // A block ends at its start plus what is left, at most side: the
        // start plus side may pass the int bound.
        const int m0 = mbk * side;
        const int m_end = m0 + std::min(side, M - m0);
        for (int k0 = 0; k0 < K;) {
            const int k_end = k0 + std::min(side, K - k0);
            for (int m = m0; m < m_end; ++m)
                for (int k = k0; k < k_end; ++k)
                    dst[static_cast<size_t>(m) * K + k]
                            = src[static_cast<size_t>(k) * lda + m];
            k0 = k_end;
        }
    });
}

} // namespace

ZENDNNL_NOINLINE void native_copy_transposed(const uint16_t *src, int lda,
        int M, int K, uint16_t *dst, int side, int threads, int64_t par_min) {
    copy_transposed(src, lda, M, K, dst, side, threads, par_min);
}

ZENDNNL_NOINLINE void native_copy_transposed(const float *src, int lda, int M,
        int K, float *dst, int side, int threads, int64_t par_min) {
    copy_transposed(src, lda, M, K, dst, side, threads, par_min);
}

namespace {

/// Slabs of the widest tile of kind's kernels (native_slab_cols).
constexpr int max_slabs(native_kernel_kind_t kind) {
    return kNativeMaxTileCols / native_slab_cols(kind);
}

/// Runs of 16 columns of a slab of kind's kernels.
constexpr int slab_runs(native_kernel_kind_t kind) {
    return native_slab_cols(kind) / 16;
}

/// rows rows of cols floats (1 .. 32), ld_src apart at src, to rows ld_dst
/// apart at dst: the columns of a tile of fewer columns than its kernel,
/// from the kernel's sums to an f32 destination.
ZENDNNL_TARGET("avx512f")
void copy_f32_columns(const float *src, size_t ld_src, float *dst,
        size_t ld_dst, int rows, int cols) {
    const __mmask16 lo = cols >= 16 ? static_cast<__mmask16>(0xFFFF)
                                    : static_cast<__mmask16>((1u << cols) - 1);
    const __mmask16 hi = cols > 16
            ? static_cast<__mmask16>((1u << (cols - 16)) - 1)
            : static_cast<__mmask16>(0);
    for (int r = 0; r < rows; ++r, src += ld_src, dst += ld_dst) {
        _mm512_mask_storeu_ps(dst, lo, _mm512_maskz_loadu_ps(lo, src));
        if (hi != 0)
            _mm512_mask_storeu_ps(
                    dst + 16, hi, _mm512_maskz_loadu_ps(hi, src + 16));
    }
}

/// The row calls of a one-pass tile of full columns of a direct-store route
/// (native_block_traits::direct_store, operands op) whose kernels store a
/// bf16 dst: mb rows from m0, the tile's slabs at slab_b, nr columns from n,
/// scratch the tile's unused f32 accumulators.  A loop of its own, which
/// keeps the call's operands in registers: the general loop reads them again
/// after every kernel call.
template <typename Op>
ZENDNNL_NOINLINE void direct_rows(const Op &op, const native_epilogue_t &ep,
        const uint16_t *const *slab_b, int slabs, int slab, int b_stride,
        int mr_max, int nr, int mb, int m0, int n, int K, float *scratch) {
    const auto *const kern = op.kern;
    const int lda = op.lda, ldc = ep.ldc;
    const fused_postop_t post = ep.direct_op;
    const float *bias
            = op.direct_bias != nullptr ? op.direct_bias + n : nullptr;
    const uint16_t *a = op.A + static_cast<size_t>(m0) * lda;
    uint16_t *d = static_cast<uint16_t *>(ep.dst)
            + static_cast<size_t>(m0) * ldc + n;
    const size_t a_step = static_cast<size_t>(mr_max) * lda;
    const size_t d_step = static_cast<size_t>(mr_max) * ldc;
    if (slabs == 1) {
        const uint16_t *const b = slab_b[0];
        const auto full = kern[mr_max];
        int ir = 0;
        for (; ir + mr_max <= mb; ir += mr_max, a += a_step, d += d_step)
            full(a, lda, b, b_stride, scratch, nr, K, K, 0.0f, bias, post, d,
                    ldc);
        if (ir < mb)
            kern[mb - ir](a, lda, b, b_stride, scratch, nr, K, K, 0.0f, bias,
                    post, d, ldc);
        return;
    }
    for (int ir = 0; ir < mb; ir += mr_max, a += a_step, d += d_step) {
        const auto f = kern[std::min(mr_max, mb - ir)];
        for (int s = 0; s < slabs; ++s)
            f(a, lda, slab_b[s], b_stride, scratch, nr, K, K, 0.0f,
                    bias != nullptr ? bias + s * slab : nullptr, post,
                    d + s * slab, ldc);
    }
}

/// The kernel calls of tiles column tiles from n0 on the kernels of float
/// route R (native_block_traits<R>, ops its operands): per K pass, per tile,
/// per row call, the slabs of the tile (one slab, or nr / slab slabs, each
/// inside one block at the weight columns the tile holds), so a row call's
/// source rows serve every slab of the tile in turn and a pass's source rows
/// serve every tile.  A paired tile runs each slab over all its rows
/// instead, as a tile of one slab, and keeps the mb * nr accumulators of its
/// rows until the epilogue pairs them; a slab of a paired tile takes its
/// runs of 16 columns where the pairing puts them (call.paired), so the slab
/// of a tile of 32 columns reads its second 16 from the up run.  Across K
/// passes each tile keeps its own mb * nr accumulators, in acc or, with
/// op.dst, in the destination; a tile of fewer columns than nr accumulates
/// in acc.  Tail (a weight of padded columns, which never pairs): the
/// epilogue of a tile takes only its columns below N, and a tile past N is
/// skipped.
template <native_route_t R, bool Tail>
void route_block(const native_plan_t &p, const void *ops,
        const native_weight_view_t &w, const native_epilogue_t &ep, int mb,
        int K, int m0, int n0, int tiles, float *acc) {
    using tiles_t = native_block_traits<R>;
    constexpr native_kernel_kind_t kind = native_route(R).family;
    constexpr int k_step = native_family(kind).k_step;
    const typename tiles_t::operands_t &op
            = *static_cast<const typename tiles_t::operands_t *>(ops);
    const int b_stride = w.group_stride();
    const typename tiles_t::calls_t call = tiles_t::calls(op, w, b_stride);
    const int slab = native_tile_slab_cols(kind, p.nr);
    const int slabs = p.nr / slab;
    assert(slabs <= max_slabs(kind));
    const bool one_pass = p.kc >= K;
    for (native_k_passes_t pass {K, p.kc}; pass.next();) {
        const int k0 = pass.k0, kl = pass.kl;
        const float beta = k0 == 0 ? 0.0f : 1.0f;
        const size_t k_off = static_cast<size_t>(k0 / k_step) * b_stride;
        for (int t = 0; t < tiles; ++t) {
            const int n = n0 + t * p.nr;
            const int cols = Tail ? std::min(p.nr, w.N - n) : p.nr;
            if (Tail && cols <= 0) continue;
            float *tile_acc
                    = one_pass ? acc : acc + static_cast<size_t>(t) * mb * p.nr;
            if (!Tail && w.paired) {
                assert(static_cast<size_t>(one_pass ? 1 : tiles) * mb * p.nr
                        <= p.scratch_floats);
                for (int s = 0; s < slabs; ++s) {
                    const typename tiles_t::b_t *run[slab_runs(kind)];
                    const int runs = slab / 16;
                    bool whole = true;
                    for (int r = 0; r < runs; ++r) {
                        run[r] = tiles_t::column(w,
                                         w.tile_col(n, p.nr, s * slab + 16 * r))
                                + k_off;
                        if (r % 2 == 1)
                            whole = whole && run[r] == run[r - 1] + 16 * k_step;
                    }
                    for (int ir = 0; ir < mb; ir += p.mr) {
                        const int mr = std::min(p.mr, mb - ir);
                        const auto *a = op.A
                                + static_cast<size_t>(m0 + ir) * op.lda + k0;
                        float *c = tile_acc + static_cast<size_t>(ir) * p.nr
                                + s * slab;
                        call.paired(mr, a, run, runs, whole, c, p.nr, kl, beta);
                    }
                }
                if (k0 + kl == K)
                    for (int ir = 0; ir < mb; ir += p.mr)
                        apply_epilogue_tile(ep,
                                tile_acc + static_cast<size_t>(ir) * p.nr, p.nr,
                                m0 + ir, std::min(p.mr, mb - ir), n, p.nr);
                continue;
            }
            const typename tiles_t::b_t *slab_b[max_slabs(kind)];
            for (int s = 0; s < slabs; ++s)
                slab_b[s] = tiles_t::column(w, n + s * slab) + k_off;
            if constexpr (tiles_t::direct_store) {
                if (op.direct && ep.dst_dt == data_type_t::bf16
                        && (!Tail || cols == p.nr)) {
                    direct_rows(op, ep, slab_b, slabs, slab, b_stride, p.mr,
                            p.nr, mb, m0, n, K, tile_acc);
                    continue;
                }
            }
            for (int ir = 0; ir < mb; ir += p.mr) {
                const int mr = std::min(p.mr, mb - ir);
                const auto *a
                        = op.A + static_cast<size_t>(m0 + ir) * op.lda + k0;
                if (op.dst != nullptr && (!Tail || cols == p.nr)) {
                    float *d = op.dst + static_cast<size_t>(m0 + ir) * op.ldc
                            + n;
                    for (int s = 0; s < slabs; ++s)
                        call(mr, a, slab_b[s], d + s * slab, op.ldc, kl, beta);
                    continue;
                }
                if constexpr (tiles_t::tail_from_sums) {
                    // The last tile of a weight of padded columns, of a
                    // call whose f32 dst the kernels write themselves (the
                    // store alone, in one pass): its sums go to acc, by the
                    // kernels of 16 columns when it has no more, and its
                    // columns from there to dst as they are.
                    if (op.dst != nullptr && Tail && cols < p.nr && one_pass
                            && slabs == 1) {
                        if (cols <= 16 && op.runs != nullptr)
                            op.runs[mr](a, op.lda, slab_b[0], b_stride,
                                    tile_acc, p.nr, kl, kl, beta);
                        else
                            call(mr, a, slab_b[0], tile_acc, p.nr, kl, beta);
                        copy_f32_columns(tile_acc, p.nr,
                                op.dst + static_cast<size_t>(m0 + ir) * op.ldc
                                        + n,
                                op.ldc, mr, cols);
                        continue;
                    }
                }
                if constexpr (tiles_t::direct_store) {
                    if (op.direct && Tail && cols < p.nr
                            && op.masked != nullptr) {
                        const size_t at
                                = static_cast<size_t>(m0 + ir) * ep.ldc + n;
                        const float *bias = op.direct_bias != nullptr
                                ? op.direct_bias + n
                                : nullptr;
                        const auto masked = cols == op.last_cols
                                ? op.masked_last[mr]
                                : op.masked[mr];
                        if (ep.dst_dt == data_type_t::bf16)
                            masked(a, op.lda, slab_b[0], b_stride, tile_acc,
                                    p.nr, kl, kl, beta, bias, ep.direct_op,
                                    static_cast<uint16_t *>(ep.dst) + at,
                                    ep.ldc, cols);
                        else
                            masked(a, op.lda, slab_b[0], b_stride,
                                    static_cast<float *>(ep.dst) + at, ep.ldc,
                                    kl, kl, beta, bias, ep.direct_op, nullptr,
                                    0, cols);
                        continue;
                    }
                    // An f32 dst: a bf16 one took direct_rows.
                    if (op.direct && (!Tail || cols == p.nr)) {
                        assert(ep.dst_dt == data_type_t::f32);
                        const size_t at
                                = static_cast<size_t>(m0 + ir) * ep.ldc + n;
                        for (int s = 0; s < slabs; ++s) {
                            const float *bias = op.direct_bias != nullptr
                                    ? op.direct_bias + n + s * slab
                                    : nullptr;
                            op.kern[mr](a, op.lda, slab_b[s], b_stride,
                                    static_cast<float *>(ep.dst) + at
                                            + s * slab,
                                    ep.ldc, kl, kl, beta, bias, ep.direct_op,
                                    nullptr, 0);
                        }
                        continue;
                    }
                }
                float *c = one_pass ? tile_acc
                                    : tile_acc + static_cast<size_t>(ir) * p.nr;
                for (int s = 0; s < slabs; ++s)
                    call(mr, a, slab_b[s], c + s * slab, p.nr, kl, beta);
                if (k0 + kl == K)
                    apply_epilogue_tile(
                            ep, c, p.nr, m0 + ir, mr, n, Tail ? cols : p.nr);
            }
        }
    }
}

/// The INT8 tiles of tiles column tiles from n0, each over all of K, stored
/// by the epilogue unless the call stores them directly (ops: its
/// native_int8_operands_t).  Tail as route_block; a tile of fewer columns
/// than nr computes them into acc (compute_int8_tail_tile) and the epilogue
/// stores them, whatever direct.
template <bool Tail>
void int8_block(const native_plan_t &p, const void *ops,
        const native_weight_view_t &w, const native_epilogue_t &ep, int mb, int,
        int m0, int n0, int tiles, float *acc) {
    const native_int8_operands_t &op
            = *static_cast<const native_int8_operands_t *>(ops);
    const native_int8_call_t &call = op.call;
    const native_int8_out_t *direct = op.direct ? &op.store : nullptr;
    for (int t = 0; t < tiles; ++t) {
        const int n = n0 + t * p.nr;
        if constexpr (Tail) {
            const int cols = w.N - n;
            if (cols <= 0) continue;
            if (cols < p.nr) {
                compute_int8_tail_tile(p, call, w, m0, mb, n, cols, acc, p.nr);
                apply_epilogue_tile(ep, acc, p.nr, m0, mb, n, cols);
                continue;
            }
        }
        compute_int8_tile(p, call, w, m0, mb, n, p.nr, acc, p.nr, direct);
        if (direct == nullptr)
            apply_epilogue_tile(ep, acc, p.nr, m0, mb, n, p.nr);
    }
}

/// The kernel calls of a work unit of rows m0 .. m0 + mb by tiles column
/// tiles from n0, over all of K, from the route's operands ops: route_block
/// of a float route, int8_block of an INT8 one.
using unit_block_t = void (*)(const native_plan_t &p, const void *ops,
        const native_weight_view_t &w, const native_epilogue_t &ep, int mb,
        int K, int m0, int n0, int tiles, float *acc);

ZENDNNL_ALWAYS_INLINE inline native_execute_call_t make_call(
        const GemmDescriptor &desc, const native_weight_ref_t &weight,
        const void *src, void *dst, const void *bias,
        const matmul_params &params) {
    const bool bf16 = desc.src_dt == data_type_t::bf16
            && desc.wei_dt == data_type_t::bf16;
    const bool dynamic_src = params.dynamic_quant
            && (desc.src_dt == data_type_t::bf16
                    || desc.src_dt == data_type_t::f32);
    const bool int8
            = (native_type_bit(desc.wei_dt) & kNativeQuantizedTypes) != 0
            && (desc.src_dt == data_type_t::u8 || desc.src_dt == data_type_t::s8
                    || dynamic_src);
    const bool f32 = desc.src_dt == data_type_t::f32
            && desc.wei_dt == data_type_t::f32;
    const bool f16 = desc.src_dt == data_type_t::f16
            && desc.wei_dt == data_type_t::f16;
    return {desc, weight, src, dst, bias, params, bf16, int8, f32, f16};
}

/// The shape, the leading dimensions and the buffers of the call.
ZENDNNL_ALWAYS_INLINE inline status_t check_call_operands(
        const native_execute_call_t &c, const char **why) {
    const GemmDescriptor &desc = c.desc;
    const int M = desc.M, N = desc.N, K = desc.K;
    const int n_out = desc.gated_act != matmul_gated_act_t::none ? N / 2 : N;
    const int min_lda = desc.transA ? M : K;
    if (M < 0 || N < 1 || K < 1 || desc.ldc < n_out
            || ((c.bf16 || c.f32 || c.f16) && desc.lda < min_lda))
        return turned_away(
                status_t::failure, "a bad shape or leading dimension", why);
    if (M > 0
            && (c.src == nullptr || c.weight.weight == nullptr
                    || c.dst == nullptr))
        return turned_away(status_t::failure, "a null src, weight or dst", why);
    // The bf16 kernels offset the source rows of their calls, up to 12, in
    // an int; a transposed source is copied into rows K apart.
    if (c.bf16 && !desc.transA && M > 1
            && static_cast<int64_t>(std::min(M, 12) - 1) * desc.lda + K
                    > std::numeric_limits<int32_t>::max())
        return turned_away(status_t::unimplemented,
                "a bf16 source of rows past the bf16 kernels' int offsets",
                why);
    return status_t::success;
}

/// The dtypes, the CPU's ISA, the shape and the buffers of the call.
ZENDNNL_ALWAYS_INLINE inline status_t check_call(
        const native_execute_call_t &c, const char **why) {
    const GemmDescriptor &desc = c.desc;
    if (!c.bf16 && !c.int8 && !c.f32 && !c.f16)
        return turned_away(status_t::unimplemented,
                "data types other than bf16 x bf16, u8 / s8 x s8, s8 x s4, "
                "f32 x f32 and f16 x f16",
                why);
    const UarchParams &uarch = detect_uarch();
    const bool kernel_isa
            = c.f32 || c.f16 || (c.bf16 ? uarch.avx512bf16 : uarch.avx512vnni);
    if (!kernel_isa || !native_base_isa())
        return turned_away(status_t::isa_unsupported,
                c.f32 || c.f16 ? "no AVX-512 F / BW / VL / DQ or FMA"
                               : (c.bf16 ? "no AVX512-BF16 or AVX-512 F / BW / "
                                           "VL / DQ or FMA"
                                         : "no AVX512-VNNI or AVX-512 F / BW / "
                                           "VL / DQ or FMA"),
                why);
    if (c.f32 && desc.dst_dt != data_type_t::f32
            && desc.dst_dt != data_type_t::bf16)
        return turned_away(status_t::unimplemented,
                "an f32 call into a dst other than f32 or bf16", why);
    if (c.f16 && desc.dst_dt != data_type_t::f16
            && desc.dst_dt != data_type_t::f32)
        return turned_away(status_t::unimplemented,
                "an f16 call into a dst other than f16 or f32", why);
    return check_call_operands(c, why);
}

/// The INT8 decision of the call, and the check of the call against it.
status_t decide_int8(const native_execute_call_t &c,
        native_int8_decision_t &decision, const char **why) {
    decision = decide_int8_call(c.desc, c.params, c.bias);
    return check_int8_call(c.desc, c.params, decision, why);
}

/// The epilogue of the call over paired tiles or not, of alpha 1 and beta 0
/// where the INT8 tile applies them (native_int8_tile_alpha_beta); with
/// bias_in_dequant the INT8 dequantization takes the bias instead; buffers
/// as prepare_epilogue.
status_t prepare_call_epilogue(const native_execute_call_t &c,
        const native_int8_decision_t &decision, bool bias_in_dequant,
        bool paired, bool buffers, native_epilogue_t &ep, const char **why) {
    GemmDescriptor ep_desc = c.desc;
    if (c.int8 && native_int8_tile_alpha_beta(decision)) {
        ep_desc.alpha = 1.0f;
        ep_desc.beta = 0.0f;
    }
    return prepare_epilogue(ep_desc, c.params,
            bias_in_dequant ? nullptr : c.bias, c.dst, paired, ep, why,
            buffers);
}

/// copy = the N pre-activation columns of the call's dst, rows N apart, in
/// blocks of the plan's copy_block rows, on threads threads when M * N >=
/// its copy_par_min.  Out of line: its loop would otherwise sit in
/// run_tiles, which every call enters.
ZENDNNL_NOINLINE status_t copy_pre_activation(const native_execute_call_t &c,
        const native_plan_t &p, int threads, std::unique_ptr<uint8_t[]> &copy) {
    const GemmDescriptor &desc = c.desc;
    const size_t esz = size_of(desc.dst_dt);
    const size_t row_bytes = static_cast<size_t>(desc.N) * esz;
    const size_t ld_bytes = static_cast<size_t>(desc.ldc) * esz;
    copy.reset(new (std::nothrow)
                    uint8_t[static_cast<size_t>(desc.M) * row_bytes]);
    if (!copy) {
        log_error("native BRGEMM: no buffer for the pre-activation of beta (",
                static_cast<size_t>(desc.M) * row_bytes, " bytes)");
        return status_t::failure;
    }
    const uint8_t *src = static_cast<const uint8_t *>(c.dst);
    uint8_t *out = copy.get();
    const int M = desc.M, block = p.copy_block;
    const bool parallel = static_cast<int64_t>(M) * desc.N >= p.copy_par_min;
    native_for(ceil_div(M, block), threads, parallel, [=](int b) {
        const int m0 = b * block;
        const int m_end = m0 + std::min(block, M - m0);
        for (int m = m0; m < m_end; ++m)
            std::memcpy(out + static_cast<size_t>(m) * row_bytes,
                    src + static_cast<size_t>(m) * ld_bytes, row_bytes);
    });
    return status_t::success;
}

/// Runs the plan's work units on a team of up to threads threads, each by
/// block over ops; team receives the threads of the region.  before, when
/// set, runs in the region before the units (native_run_cpu_team).  Staged
/// gated rows pair on the same team once every unit is done, or, too few of
/// them for the barrier that takes to pay, on the calling thread after it.
status_t run_units(const native_execute_call_t &c, const native_plan_t &p,
        int threads, const native_weight_view_t &view,
        const native_epilogue_t &ep, unit_block_t block, const void *ops,
        int &team, const native_entry_step_t *before = nullptr) {
    const int K = c.desc.K;
    // Every unit covers all of K and tiles column tiles of nr columns.
    auto tile = [&](const native_work_unit_t &u, float *acc) {
        block(p, ops, view, ep, u.rows, K, u.m0, u.n0, u.tiles, acc);
    };
    // Workers past the units have nothing to do.
    const native_partition_t part(p, c.desc.M, 0, p.n_tiles);
    struct pairing_t {
        const native_epilogue_t *ep;
        int M;
    };
    const pairing_t pairing {&ep, c.desc.M};
    const native_team_step_t pair {[](const void *ctx, int i, int n) {
        const pairing_t &q = *static_cast<const pairing_t *>(ctx);
        pair_staged_halves(*q.ep, q.M, i, n);
    }, &pairing};
    const bool pair_in_team = ep.staged_halves
            && staged_pair_units(ep, c.desc.M)
                    >= 4 * static_cast<int64_t>(threads);
    // An M = 1 call of a small layout runs its units on the calling thread
    // (native_one_thread): a region of fewer threads would make the runtime
    // end and start the others again.
    const bool one_thread = c.desc.M == 1
            && native_one_thread(p,
                    native_packed_bytes(
                            view.wei_dt, view.K, view.N, view.pack_nr),
                    static_cast<size_t>(detect_uarch().l2_bytes));
    const status_t st = native_run_cpu_team(part,
            one_thread ? 1
                       : static_cast<int>(
                                 std::min<int64_t>(p.threads, part.units())),
            threads, p.scratch_floats, tile, &team,
            pair_in_team ? &pair : nullptr, before);
    // After work no status may let the call fall back to another route.
    if (st != status_t::success) {
        log_error("native BRGEMM: no accumulator scratch of ", p.scratch_floats,
                " floats");
        return status_t::failure;
    }
    if (ep.staged_halves && !pair_in_team)
        pair_staged_halves(ep, c.desc.M, 0, 1);
    return status_t::success;
}

/// run_units on the tiles of float route R over its own operands, of a
/// weight of padded columns (tail) or not.
template <native_route_t R>
status_t run_route(const native_execute_call_t &c, const native_plan_t &p,
        int threads, const native_weight_view_t &view,
        const native_epilogue_t &ep, bool tail,
        const typename native_block_traits<R>::operands_t &op, int &team) {
    return run_units(c, p, threads, view, ep,
            tail ? &route_block<R, true> : &route_block<R, false>, &op, team);
}

/// run_units on the INT8 tiles over the INT8 call's operands; a source the
/// tile region quantizes (native_int8_call_t::dq) is quantized first in it,
/// by each worker, or by every thread of the region before a barrier
/// (quantize_int8_source).
status_t run_int8(const native_execute_call_t &c, const native_plan_t &p,
        int threads, const native_weight_view_t &view,
        const native_epilogue_t &ep, bool tail,
        const native_int8_operands_t &op, int &team) {
    const native_entry_step_t quantize {[](const void *ctx, int i, int n) {
        quantize_int8_source(
                *static_cast<const native_int8_call_t *>(ctx), i, n);
    }, &op.call, op.call.dq == native_int8_dq_t::shared};
    return run_units(c, p, threads, view, ep,
            tail ? &int8_block<true> : &int8_block<false>, &op, team,
            op.call.dq != native_int8_dq_t::separate ? &quantize : nullptr);
}

/// run_units of the call on the tiles of its route, chosen once: the tiles
/// of a weight of N not a multiple of its blocks run on its padded width and
/// store only the columns below N.  int8_op is the INT8 call's operands,
/// null for any other call.
status_t run_team(const native_execute_call_t &c, native_route_t route,
        const native_plan_t &p, int threads, const native_weight_view_t &view,
        const native_epilogue_t &ep, const native_bf16_operands_t &bf16_op,
        const native_int8_operands_t *int8_op,
        const native_f32_operands_t &f32_op,
        const native_f16_operands_t &f16_op,
        const native_f16_ph_operands_t &f16_ph_op, int &team) {
    const bool tail = view.N % kNativeLayoutPackNr != 0;
    switch (route) {
        case native_route_t::bf16:
            return run_route<native_route_t::bf16>(
                    c, p, threads, view, ep, tail, bf16_op, team);
        case native_route_t::f32:
            return run_route<native_route_t::f32>(
                    c, p, threads, view, ep, tail, f32_op, team);
        case native_route_t::f16:
            return run_route<native_route_t::f16>(
                    c, p, threads, view, ep, tail, f16_op, team);
        case native_route_t::f16_ph:
            return run_route<native_route_t::f16_ph>(
                    c, p, threads, view, ep, tail, f16_ph_op, team);
        case native_route_t::s8_channel:
        case native_route_t::s8_group:
        case native_route_t::s4_group:
        case native_route_t::s4_one_group: break;
    }
    return run_int8(c, p, threads, view, ep, tail, *int8_op, team);
}

/// The threads that took the units of an M = 1 call on the GEMV kernels, at
/// most those of its region, the blocks of one kernel call, and the units
/// of the call's columns and the blocks of one.
struct gemv_schedule_t {
    int threads = 0;
    int call_blocks = 0;
    int units = 0;
    int unit_blocks = 1;
};

/// An M = 1 call on the GEMV kernels of its plan's route (native_plan_t::
/// gemv) and what its workers share.  Its columns come in units a worker
/// takes whole: blocks of 32 columns; for a gated call whose tiles pair the
/// halves (the view is paired), a gate block and the up block paired with
/// it, or where the halves are not whole blocks, a run of 16 gate columns
/// and its up run.
struct gemv_call_t {
    const native_execute_call_t &c;
    const native_plan_t &p;
    const native_weight_view_t &view;
    const native_epilogue_t &ep;
    const native_bf16_operands_t &bf16_op;
    const native_int8_operands_t *int8_op;
    const native_f32_operands_t &f32_op;
    const native_f16_operands_t &f16_op;
    const native_f16_ph_operands_t &f16_ph_op;
    /// Units: 32 columns each, plain; paired: 64 (whole blocks) or 32 (runs).
    int units = 0;
    bool runs = false;
};

/// The units of the call's columns.
void gemv_units(gemv_call_t &g) {
    const int N = g.view.N;
    if (!g.view.paired) {
        g.units = ceil_div(N, kNativeLayoutPackNr);
    } else if ((N / 2) % kNativeLayoutPackNr == 0) {
        g.units = N / (2 * kNativeLayoutPackNr);
    } else {
        g.units = N / kNativeLayoutPackNr;
        g.runs = true;
    }
}

/// The tile (native_weight_view_t) unit u of the call forms: pack columns
/// n0 .. n0 + nr, of which cols lie below N.
struct gemv_tile_t {
    int n0 = 0;
    int nr = 0;
    int cols = 0;
};

gemv_tile_t gemv_tile(const gemv_call_t &g, int u) {
    gemv_tile_t t;
    t.nr = g.view.paired && !g.runs ? 2 * kNativeLayoutPackNr
                                    : kNativeLayoutPackNr;
    t.n0 = u * t.nr;
    t.cols = std::min(t.nr, g.view.N - t.n0);
    return t;
}

/// Units units[0 .. nu) of the call (at most kNativeGemvMaxBlocks blocks)
/// into acc, which holds 32 * kNativeGemvMaxBlocks floats, unit i's tile at
/// the sum of the earlier tiles' widths, then the epilogue of each tile: the
/// bits the tiles give the same columns.
void gemv_units_call(
        const gemv_call_t &g, const int *units, int nu, float *acc) {
    const native_weight_view_t &w = g.view;
    const int N = w.N;
    const bool whole_pairs = w.paired && !g.runs;
    // The kernel's blocks: a unit's block; a gate block then its up block;
    // or a gate run of 16 columns and its up run.
    native_gemv_cols_t cols;
    cols.runs = g.runs;
    gemv_tile_t tiles[kNativeGemvMaxBlocks];
    for (int i = 0; i < nu; ++i) {
        const int u = units[i];
        tiles[i] = gemv_tile(g, u);
        if (whole_pairs) {
            const int gate = u * kNativeLayoutPackNr;
            cols.lo[cols.nb++] = w.layout_column(gate);
            cols.lo[cols.nb++] = w.layout_column(N / 2 + gate);
        } else if (g.runs) {
            cols.lo[cols.nb] = w.layout_column(u * 16);
            cols.hi[cols.nb++] = w.layout_column(N / 2 + u * 16);
        } else {
            cols.lo[cols.nb++] = w.layout_column(u * kNativeLayoutPackNr);
        }
    }
    // The epilogue of each tile.
    const auto epilogue = [&]() {
        float *c = acc;
        for (int i = 0; i < nu; c += tiles[i++].nr)
            apply_epilogue_tile(
                    g.ep, c, tiles[i].nr, 0, 1, tiles[i].n0, tiles[i].cols);
    };
    const int K = w.K;
    switch (native_route(g.p.route).family) {
        case native_kernel_kind_t::bf16:
            native_bf16_gemv_kernel(cols)(g.bf16_op.A, K, cols, acc);
            epilogue();
            return;
        case native_kernel_kind_t::f32:
            native_f32_gemv_kernel(cols)(g.f32_op.A, K, cols, acc);
            epilogue();
            return;
        case native_kernel_kind_t::f16:
            native_f16_gemv_kernel(cols)(g.f16_op.A, K, cols, acc);
            epilogue();
            return;
        case native_kernel_kind_t::f16_ph:
            native_f16_ph_gemv_kernel(cols)(g.f16_ph_op.A, K, cols, acc);
            epilogue();
            return;
        case native_kernel_kind_t::int8:
        case native_kernel_kind_t::int4: break;
    }
    const native_int8_call_t &call = g.int8_op->call;
    if (native_of_class<native_route_class_t::channel>(call.route)) {
        // The fused order finishes in the kernel; the reference order, and
        // the last tile of a weight of padded columns, through the tiles'
        // finish over the kernel's sums of all of K.
        const bool tail = tiles[nu - 1].cols < tiles[nu - 1].nr;
        if (call.order == native_int8_order_t::fused && !tail) {
            native_s8_gemv_args_t a;
            a.a = call.A;
            a.k_quads = w.k_groups;
            a.cols = cols;
            for (int i = 0, b = 0; i < nu; ++i) {
                const gemv_tile_t &t = tiles[i];
                for (int h = 0; h < t.nr; h += kNativeLayoutPackNr, ++b) {
                    a.col_lo[b] = w.tile_col(t.n0, t.nr, h);
                    a.col_hi[b] = w.tile_col(t.n0, t.nr, h + 16);
                    a.cs_lo[b] = w.layout_col_sum(a.col_lo[b]);
                    a.cs_hi[b] = w.layout_col_sum(a.col_hi[b]);
                }
            }
            a.zp = call.src_zp != nullptr ? call.src_zp[0] : 0;
            a.wide_zp = call.wide_zp;
            a.src_scale = call.src_scale[0];
            a.wei_scale = call.wei_scale;
            a.wei_scale_type = call.wei_scale_type;
            a.wei_scale_per_column = call.wei_scale_stride != 0;
            a.bias = call.bias;
            a.bias_dt = call.bias_dt;
            a.c = acc;
            select_native_s8_fused_gemv(cols.nb, cols.runs,
                    native_route(call.route).format, call.src_signed)(a);
            epilogue();
            return;
        }
        select_native_s8_gemv(cols.nb, cols.runs,
                native_route(call.route).format, call.src_signed)(
                call.A, w.k_groups, cols, reinterpret_cast<int32_t *>(acc));
        float *c = acc;
        for (int i = 0; i < nu; c += tiles[i++].nr) {
            const gemv_tile_t &t = tiles[i];
            finish_int8_channel_tile(
                    g.p, call, w, 0, 1, t.n0, t.nr, t.cols, c, t.nr);
            apply_epilogue_tile(g.ep, c, t.nr, 0, 1, t.n0, t.cols);
        }
        return;
    }
    // Per-group weight scales, or a weight of the INT4 kernels: the last
    // block of a weight of padded columns runs on the tiles' tail tile, which
    // reads no scale past N.  The INT4 group kernel finds each group's octets
    // from its first K quad, without a step of B.
    const bool int4 = native_on_family<native_kernel_kind_t::int4>(call.route);
    const int full
            = !w.paired && tiles[nu - 1].cols < tiles[nu - 1].nr ? nu - 1 : nu;
    if (full > 0) {
        native_gemv_group_args_t a;
        a.cols = cols;
        a.cols.nb = whole_pairs ? 2 * full : full;
        a.a = call.A;
        a.a_step = static_cast<size_t>(call.group_quads) * 4;
        a.src_u8 = !call.src_signed;
        a.shift = call.group_shift;
        a.src_zp = !call.src_signed && call.src_zp != nullptr ? call.src_zp[0]
                                                              : 0;
        a.wide_zp = call.wide_zp;
        a.k_quads = call.group_quads;
        a.b_step = int4
                ? 0
                : static_cast<size_t>(call.group_quads) * w.group_stride();
        a.groups = call.groups;
        a.src_scale = call.src_scale;
        a.src_scale_step = call.src_scale_group_stride;
        a.unit_scales = call.scales_after_groups;
        a.wei_scale = call.wei_scale;
        a.wei_scale_type = call.wei_scale_type;
        a.wei_scale_ld = static_cast<size_t>(N);
        a.wei_offset = call.wei_offset;
        // The weight columns of each kernel block's two runs of 16, as its
        // tile holds them.
        for (int i = 0, b = 0; i < full; ++i) {
            const gemv_tile_t &t = tiles[i];
            for (int h = 0; h < t.nr; h += kNativeLayoutPackNr, ++b) {
                a.col_lo[b] = w.tile_col(t.n0, t.nr, h);
                a.col_hi[b] = w.tile_col(t.n0, t.nr, h + 16);
            }
        }
        a.order = call.order;
        a.src_groups = call.src_scale_group_stride != 0;
        a.finish = !a.src_groups;
        a.c = acc;
        select_native_group_gemv(a.cols.nb, cols.runs,
                native_route(call.route).format, a.src_u8)(a);
        if (a.unit_scales) {
            float *c = acc;
            for (int i = 0; i < full; c += tiles[i++].nr)
                finish_int8_tile_after_groups(g.p, call, w, 0, 1, tiles[i].n0,
                        tiles[i].nr, c, tiles[i].nr);
        }
    }
    if (full < nu) {
        const gemv_tile_t &t = tiles[nu - 1];
        compute_int8_tail_tile(g.p, call, w, 0, 1, t.n0, t.cols,
                acc + full * kNativeLayoutPackNr, t.nr);
    }
    epilogue();
}

/// Runs the call's units on the GEMV kernels: each worker its share of whole
/// units, all of K each, in kernel calls of at most native_gemv_call_blocks
/// blocks, on native_gemv_threads workers (packed the layout's bytes, l2 the
/// L2's); one worker inline, else a region of the caller's team as
/// native_run_cpu_team opens it, the workers spread over its threads.
/// Staged gated rows pair as run_units pairs them.
status_t run_gemv(gemv_call_t &g, int threads, size_t packed, size_t l2,
        int &team, gemv_schedule_t &sched) {
    gemv_units(g);
    const int units = g.units;
    const int workers = native_gemv_threads(g.p, packed, l2, units);
    // Blocks a unit reads.
    const int unit_blocks = g.view.paired && !g.runs ? 2 : 1;
    const int call_blocks
            = native_gemv_call_blocks(g.p, packed, l2, workers, unit_blocks);
    sched.call_blocks = call_blocks;
    sched.units = units;
    sched.unit_blocks = unit_blocks;
    const int per_call = call_blocks / unit_blocks;
    // A worker splits its units into fronts, as many as a kernel call
    // takes, and each call takes the next unit of every front: a front
    // walks its units in memory order, so each of a call's streams goes on
    // from the block it read last.
    const auto run = [&](int w, int n) {
        alignas(64) float acc[kNativeGemvMaxBlocks * kNativeLayoutPackNr];
        if (g.c.int8 && g.int8_op->call.group_shift != nullptr)
            ready_group_shifts(g.int8_op->call, 0, 1);
        const int u0 = n == 1
                ? 0
                : static_cast<int>(static_cast<int64_t>(units) * w / n);
        const int u1 = n == 1
                ? units
                : static_cast<int>(static_cast<int64_t>(units) * (w + 1) / n);
        const int count = u1 - u0;
        if (count <= 0) return;
        const int fronts = std::min(per_call, count);
        int first[kNativeGemvMaxBlocks], last[kNativeGemvMaxBlocks];
        for (int f = 0; f < fronts; ++f) {
            first[f] = u0 + (fronts == count ? f : count * f / fronts);
            last[f] = u0 + (fronts == count ? f + 1 : count * (f + 1) / fronts);
        }
        const int steps = fronts == count ? 1 : ceil_div(count, fronts);
        for (int step = 0; step < steps; ++step) {
            int list[kNativeGemvMaxBlocks];
            int nu = 0;
            for (int f = 0; f < fronts; ++f)
                if (first[f] + step < last[f]) list[nu++] = first[f] + step;
            gemv_units_call(g, list, nu, acc);
        }
    };
    const native_epilogue_t &ep = g.ep;
    const int M = g.c.desc.M;
    const bool pair_in_team = ep.staged_halves
            && staged_pair_units(ep, M) >= 4 * static_cast<int64_t>(threads);
    if (workers <= 1 || threads <= 1) {
        run(0, 1);
        team = 1;
        sched.threads = 1;
    } else {
        const int region = std::max(workers, threads);
#pragma omp parallel num_threads(region)
        {
            const int given = omp_get_num_threads();
            const int n = std::min(workers, given);
            const int tid = omp_get_thread_num();
            // Fewer workers than threads spread evenly over the team, and so
            // over the L3 domains of its cores, each domain's memory
            // bandwidth serving its share of the columns.
            const int64_t at = static_cast<int64_t>(tid) * n;
            if (at % given < n) run(static_cast<int>(at / given), n);
            if (tid == 0) {
                team = given;
                sched.threads = n;
            }
            if (pair_in_team) {
#pragma omp barrier
                pair_staged_halves(ep, M, tid, given);
            }
        }
    }
    if (ep.staged_halves && !(pair_in_team && workers > 1 && threads > 1))
        pair_staged_halves(ep, M, 0, 1);
    return status_t::success;
}

} // namespace

native_plan_t native_paired_plan(const native_plan_t &planned,
        const native_problem_t &problem, int width) {
    native_plan_t p = planned;
    if (width > planned.nr) {
        p.nr = width;
        p.int8.paired_wider = true;
        p.n_tiles = problem.N / p.nr;
        if (p.unit_tiles > 0)
            p.unit_tiles = std::max(1, p.unit_tiles * planned.nr / width);
        const int64_t units
                = static_cast<int64_t>(planned.n_tiles) * planned.m_blocks;
        if (p.unit_tiles == 0 && p.col_groups == 0
                && static_cast<int64_t>(p.n_tiles) * p.m_blocks < p.threads
                && units > static_cast<int64_t>(p.n_tiles) * p.m_blocks) {
            const int want
                    = static_cast<int>(std::min<int64_t>(units, p.threads));
            const int m_blocks = std::min(problem.M, ceil_div(want, p.n_tiles));
            p.mb = ceil_div(problem.M, m_blocks);
            p.m_blocks = ceil_div(problem.M, p.mb);
        }
        p.scratch_floats = native_plan_scratch_floats(p, problem);
    }
    // A paired tile keeps the accumulators of all its rows.
    p.scratch_floats
            = std::max(p.scratch_floats, static_cast<size_t>(p.mb) * p.nr);
    return p;
}

namespace {

/// The [MATMUL.NATIVE_BRGEMM] line of a call that ran; paired: its tiles
/// paired the halves of a gated call; gemv: the schedule of a call on the
/// GEMV kernels, null for a call on the tiles; dq: where an INT8 call
/// quantized a source it quantizes.
ZENDNNL_NOINLINE void log_plan_line(const native_execute_call_t &c,
        const native_plan_t &p, const native_int8_decision_t &decision,
        bool bias_in_dequant, bool direct, native_int8_dq_t dq, int pack_nr,
        int team, bool paired, const gemv_schedule_t *gemv) {
    const GemmDescriptor &desc = c.desc;
    // The fields of the family of the plan's kernels: a BF16, FP32 or F16
    // call's K pass, an INT8 call's shapes, passes, stores and source.
    native_plan_line_t l;
    l.K = desc.K;
    l.wei_dt = desc.wei_dt;
    l.decision = decision;
    l.direct = direct;
    l.bias_in_dequant = bias_in_dequant;
    l.quantizes = c.int8 && dynamic_source(c.params);
    l.dq = dq;
    const std::string pass_fields = c.bf16 || c.f32 || c.f16
            ? native_plan_line_pass_fields(l, p)
            : std::string();
    // The blocks schedule names the fields its deal reads: the unit width,
    // in tiles and in columns, and the threads of a domain.
    const std::string blocks_field = p.unit_tiles > 0
            ? " unit_tiles=" + std::to_string(p.unit_tiles)
                    + " nb=" + std::to_string(p.nr * p.unit_tiles)
                    + " domain_threads=" + std::to_string(p.domain_threads)
            : "";
    const std::string tile_fields
            = c.int8 ? native_plan_line_tile_fields(l, p) : std::string();
    // A call of padded columns names the width its plan, the tuning file
    // and ZENDNNL_MATMUL_NATIVE_CONFIG match (make_native_problem).
    const std::string padded_field = desc.N % kNativeLayoutPackNr != 0
            ? " padded_n=" + std::to_string(native_padded_n(desc.N, pack_nr))
            : std::string();
    // A gated call over [gate | up] halves names the width at which its
    // tiles paired them, or that it staged its rows; a call on the GEMV
    // kernels their threads and the most blocks one kernel call read (a
    // worker's whole share where that is fewer than the call's blocks) where
    // a layer sets gemv_blocks or gemv_one_thread_pct.
    std::string last_fields = native_gated_halves(desc.gated_act)
            ? " pairing="
                    + (paired ? std::to_string(p.nr) : std::string("staged"))
            : std::string();
    if (gemv != nullptr) {
        const native_config_t cfg = native_plan_config(p);
        if (cfg.gemv_blocks || cfg.gemv_one_thread_pct) {
            const int read = std::min(gemv->call_blocks,
                    ceil_div(gemv->units, gemv->threads) * gemv->unit_blocks);
            last_fields += " gemv_threads=" + std::to_string(gemv->threads)
                    + " gemv_blocks=" + std::to_string(read);
        }
    }
    apilog_verbose("[MATMUL.NATIVE_BRGEMM] M=", desc.M, " N=", desc.N,
            " K=", desc.K, " pack_nr=", pack_nr, " nr=", p.nr, " mb=", p.mb,
            pass_fields, " tiles=", p.tiles(), " threads=", p.threads,
            " col_groups=", p.col_groups, blocks_field,
            " transA=", desc.transA ? 1 : 0,
            " gemv=", gemv != nullptr ? native_route(p.route).gemv : "none",
            " mr=", p.mr, " row_unit=", p.row_unit, " traversal=",
            p.traversal == native_traversal_t::m_inner ? "m_inner" : "n_inner",
            p.sb_blocks > 0 ? " sb_blocks=" + std::to_string(p.sb_blocks)
                            : std::string(),
            tile_fields, " copy_block=", p.copy_block,
            " source=", native_plan_source_names(p),
            " cfg=", native_plan_config_text(p), " team=", team, padded_field,
            last_fields);
}

/// The storage run_tiles may take from its caller, and whether the call
/// runs on the tiles only.
struct run_options_t {
    bool tiles_only = false;
    native_int8_shift_store_t *shift_store = nullptr;
};

constexpr run_options_t kTilesOnly {true, nullptr};

/// The native tiles of the call: every step up to the acquisition of the
/// weight's layout, which is the first that may change the weight, then
/// (without CheckOnly) the run, a call whose plan takes the GEMV kernels
/// (an M = 1 call unless gemv is off) on them unless opt->tiles_only.
/// opt->shift_store, when given, holds the group shifts of a per-group call
/// and outlives the run.  A null opt is neither.
template <bool CheckOnly>
status_t run_tiles(const GemmDescriptor &desc,
        const native_weight_ref_t &weight, const void *src, void *dst,
        const void *bias, const matmul_params &params, const char **why,
        const run_options_t *opt, bool quiet) {
    const bool tiles_only = opt != nullptr && opt->tiles_only;
    native_int8_shift_store_t *const shift_store
            = opt != nullptr ? opt->shift_store : nullptr;
    static const bool s_log = apilog_verbose_enabled();
    const native_execute_call_t c
            = make_call(desc, weight, src, dst, bias, params);
    status_t st = check_call(c, why);
    if (st != status_t::success) return st;
    if (desc.M == 0) return status_t::success;
    // The layout rule checked the shape; the planner and the tile grid take
    // a weight of N not a multiple of its blocks at its padded width.
    assert(native_layout_fits(desc.wei_dt, desc.K, desc.N, weight.pack_nr));

    // Every check that can turn the call away runs before any work: a call
    // turned away leaves the source and the weight as they were.
    native_int8_decision_t decision;
    if (c.int8) {
        st = decide_int8(c, decision, why);
        if (st != status_t::success) return st;
    }
    const native_problem_t problem
            = make_native_problem(desc, params, bias, weight.pack_nr, decision);
    native_plan_t p = native_planner().plan(problem);
    const bool gemv = p.gemv && !tiles_only;
    // The gate and up halves of a gated weight pair up in its tiles, from
    // the weight's plain layout, in whole blocks or in runs of 16 columns.
    int paired_width = 0;
    if (native_gated_halves(desc.gated_act)) {
        // A call on the GEMV kernels of FP32 or F16, which read a block's
        // second 16 columns right after its first, pairs whole blocks only.
        const bool float_gemv = gemv
                && (p.kind == native_kernel_kind_t::f32
                        || p.kind == native_kernel_kind_t::f16
                        || p.kind == native_kernel_kind_t::f16_ph);
        if (!float_gemv || (desc.N / 2) % kNativeLayoutPackNr == 0)
            paired_width
                    = native_paired_width(desc.N, p.nr, p.m_blocks, p.threads);
        // An accel plan keeps the columns of its grid: it pairs at its own
        // width, else stages its rows.
        if constexpr (kNativeHasAccelFamilies)
            if (p.engine.id == native_engine_t::accel && paired_width != p.nr)
                paired_width = 0;
    }
    const bool paired = paired_width > 0;
    if (paired) p = native_paired_plan(p, problem, paired_width);
    const bool bias_in_dequant
            = c.int8 && native_int8_bias_in_dequant(p, decision);
    native_epilogue_t ep;
    st = prepare_call_epilogue(
            c, decision, bias_in_dequant, paired, !CheckOnly, ep, why);
    if (st != status_t::success) return st;
    std::optional<native_int8_operands_t> int8_op;
    if (c.int8) {
        native_int8_operands_t &op = int8_op.emplace();
        if (!CheckOnly && !gemv && !quiet)
            op.call.dq = native_int8_dq(c, decision, p);
        st = native_int8_prepare(
                c, decision, p, bias_in_dequant, ep, shift_store, op, why);
        if (st != status_t::success) return st;
    }
    if (CheckOnly) return status_t::success;
    native_bf16_operands_t bf16_op;
    if (c.bf16) {
        st = native_bf16_prepare(c, p, problem.threads, ep, gemv, bf16_op);
        if (st != status_t::success) return st;
    }
    native_f32_operands_t f32_op;
    if (c.f32) {
        st = native_f32_prepare(c, p, problem.threads, ep, f32_op);
        if (st != status_t::success) return st;
    }
    native_f16_operands_t f16_op;
    native_f16_ph_operands_t f16_ph_op;
    if (c.f16 && p.kind == native_kernel_kind_t::f16_ph) {
        st = native_f16_ph_prepare(c, p, problem.threads, ep, f16_ph_op);
        if (st != status_t::success) return st;
    } else if (c.f16) {
        st = native_f16_prepare(c, p, problem.threads, ep, f16_op);
        if (st != status_t::success) return st;
    }
    // A swiglu output column i takes the place of pre-activation column i,
    // which a tile of other columns may still read for beta: beta reads a
    // copy of the pre-activation columns instead.
    std::unique_ptr<uint8_t[]> beta_copy;
    if (desc.gated_act == matmul_gated_act_t::swiglu_oai_mul
            && desc.beta != 0.0f) {
        st = copy_pre_activation(c, p, problem.threads, beta_copy);
        if (st != status_t::success) return st;
        ep.beta_src = beta_copy.get();
        ep.beta_ld = desc.N;
        if (int8_op) {
            int8_op->call.dst = beta_copy.get();
            int8_op->call.ldc = desc.N;
        }
    }

    // Last: a first call at weight cache mode 2 may rewrite the weight in
    // place, so nothing after it may turn the call away.
    native_weight_view_t view;
    native_weight_lease_t lease;
    st = acquire_native_weight(weight, desc.wei_dt, desc.K, desc.N, desc.ldb,
            desc.transB, view, lease, problem.threads);
    if (st != status_t::success) return st;
    view.paired = paired;

    int team = 1;
    const native_int8_operands_t *int8_ops = int8_op ? &*int8_op : nullptr;
    gemv_schedule_t sched;
    if (gemv) {
        gemv_call_t g {
                c, p, view, ep, bf16_op, int8_ops, f32_op, f16_op, f16_ph_op};
        const size_t packed = native_packed_bytes(
                view.wei_dt, view.K, view.N, view.pack_nr);
        const size_t l2 = static_cast<size_t>(detect_uarch().l2_bytes);
        st = run_gemv(g, problem.threads, packed, l2, team, sched);
    } else {
        st = run_team(c, p.route, p, problem.threads, view, ep, bf16_op,
                int8_ops, f32_op, f16_op, f16_ph_op, team);
    }
    if (st != status_t::success) return st;

    if (s_log && !quiet)
        log_plan_line(c, p, decision, bias_in_dequant,
                int8_op && int8_op->direct,
                int8_op ? int8_op->call.dq : native_int8_dq_t::separate,
                view.pack_nr, team, paired, gemv ? &sched : nullptr);
    return status_t::success;
}

/// run_tiles of an INT8 call that may need group shifts
/// (int8_may_need_group_shifts), with the storage of the shifts in this
/// frame, which no other call enters.
template <bool CheckOnly>
ZENDNNL_NOINLINE status_t run_tiles_per_group(const GemmDescriptor &desc,
        const native_weight_ref_t &weight, const void *src, void *dst,
        const void *bias, const matmul_params &params, const char **why,
        bool quiet) {
    native_int8_shift_store_t shift_store;
    const run_options_t opt {false, &shift_store};
    return run_tiles<CheckOnly>(
            desc, weight, src, dst, bias, params, why, &opt, quiet);
}

/// run_tiles, with the storage of the group shifts of a per-group INT8 call
/// over an s8 source in a frame only those calls enter.  Its checks make no
/// call, so a call that needs no such storage holds no more stack than
/// run_tiles'.
template <bool CheckOnly>
ZENDNNL_ALWAYS_INLINE inline status_t run_call(const GemmDescriptor &desc,
        const native_weight_ref_t &weight, const void *src, void *dst,
        const void *bias, const matmul_params &params, const char **why,
        bool quiet) {
    if (int8_may_need_group_shifts(desc, params))
        return run_tiles_per_group<CheckOnly>(
                desc, weight, src, dst, bias, params, why, quiet);
    return run_tiles<CheckOnly>(
            desc, weight, src, dst, bias, params, why, nullptr, quiet);
}

} // namespace

status_t native_brgemm_execute(const GemmDescriptor &desc,
        const native_weight_ref_t &weight, const void *src, void *dst,
        const void *bias, const matmul_params &params, const char **why,
        bool quiet) {
    return run_call<false>(desc, weight, src, dst, bias, params, why, quiet);
}

status_t native_brgemm_check(const GemmDescriptor &desc,
        const native_weight_ref_t &weight, const void *src, void *dst,
        const void *bias, const matmul_params &params, const char **why) {
    return run_call<true>(desc, weight, src, dst, bias, params, why, false);
}

status_t native_brgemm_execute_on_tiles(const GemmDescriptor &desc,
        const native_weight_ref_t &weight, const void *src, void *dst,
        const void *bias, const matmul_params &params, const char **why) {
    return run_tiles<false>(
            desc, weight, src, dst, bias, params, why, &kTilesOnly, false);
}

/// The units of a prepared call at most: a plan of more is not prepared.
constexpr int64_t kMaxPreparedUnits = int64_t {1} << 20;

/// What prepare() made of the call: the plan, the epilogue, the operands of
/// its route and the view of the weight, which run() points at each matrix,
/// and what the two ways to run it make at their first use: run_rows() the
/// units of the plan on one thread, in their order, and reads_raw() the
/// block of the last columns of a raw weight.  A thread whose rows all run
/// one way makes nothing for the other.
struct native_matrix_tiles_t::state_t {
    GemmDescriptor desc;
    native_weight_ref_t weight;
    native_plan_t plan;
    native_epilogue_t ep;
    native_bf16_operands_t bf16_op;
    native_f32_operands_t f32_op;
    native_weight_view_t view;
    unit_block_t block = nullptr;
    const void *ops = nullptr;
    /// Null until make_units().
    std::unique_ptr<native_work_unit_t[]> units;
    int unit_count = 0;
    /// reads_raw(): the call's f32 kernels read a raw weight.
    bool raw = false;
    /// The columns of the raw weight past its last whole block, K rows of
    /// kNativeLayoutPackNr floats, zero past them: of the weight at tail_of.
    /// Null until reads_raw() when N has such columns.
    std::unique_ptr<float[]> tail;
    const void *tail_of = nullptr;

    bool make_units();
};

/// The units native_run_cpu_team gives the one worker of the call, in the
/// order run_rows() takes them; false without memory for them.  prepare()
/// checked their count.
bool native_matrix_tiles_t::state_t::make_units() {
    const native_partition_t part(plan, desc.M, 0, plan.n_tiles);
    const int64_t bound = part.units();
    if (bound < 1 || bound > kMaxPreparedUnits) return false;
    std::unique_ptr<native_work_unit_t[]> made(
            new (std::nothrow) native_work_unit_t[static_cast<size_t>(bound)]);
    if (!made) return false;
    native_unit_deal_t deal;
    if (part.kind(1) == native_partition_kind_t::blocks) part.deal(1, deal);
    int64_t count = 0;
    part.for_each(0, 1, [&](const native_work_unit_t &u) {
        if (count < bound) made[static_cast<size_t>(count)] = u;
        ++count;
    }, &deal);
    if (count > bound) return false;
    // The units of a row block one after the other, whatever the plan's
    // order: the threads of a batched call each read their own matrices,
    // from memory, and a matrix of source rows past L2 is then read once,
    // not once per column tile.  The weight's layout, which every row block
    // reads again, stays in L2 when it fits half of it; a larger one keeps
    // the plan's order.
    if (view.bytes() <= static_cast<size_t>(detect_uarch().l2_bytes) / 2)
        std::sort(made.get(), made.get() + count,
                [](const native_work_unit_t &a, const native_work_unit_t &b) {
            return a.m0 != b.m0 ? a.m0 < b.m0 : a.n0 < b.n0;
        });
    units = std::move(made);
    unit_count = static_cast<int>(count);
    return true;
}

native_matrix_tiles_t::native_matrix_tiles_t() = default;

native_matrix_tiles_t::~native_matrix_tiles_t() {
    delete state_;
}

status_t native_matrix_tiles_t::prepare(const GemmDescriptor &desc_in,
        const native_weight_ref_t &weight_in, const void *src, void *dst,
        const void *bias, const matmul_params &params, const char **why) {
    delete state_;
    state_ = nullptr;
    std::unique_ptr<state_t> s(new (std::nothrow) state_t);
    if (!s) return status_t::unimplemented;
    s->desc = desc_in;
    s->weight = weight_in;
    const GemmDescriptor &desc = s->desc;
    // The steps of run_tiles, in its order, up to the run.
    const native_execute_call_t c
            = make_call(desc, s->weight, src, dst, bias, params);
    status_t st = check_call(c, why);
    if (st != status_t::success) return st;
    if (!(c.bf16 || c.f32) || !s->weight.prepacked || desc.transA || desc.M < 2
            || desc.gated_act != matmul_gated_act_t::none)
        return status_t::unimplemented;
    const native_int8_decision_t decision;
    const native_problem_t problem = make_native_problem(
            desc, params, bias, s->weight.pack_nr, decision);
    if (problem.threads != 1) return status_t::unimplemented;
    s->plan = native_planner().plan(problem);
    const native_plan_t &p = s->plan;
    if (p.gemv) return status_t::unimplemented;
    // The epilogue without the rows of a softmax or of staged halves
    // (buffers false): a call with either is turned away here, by what the
    // epilogue says of its post-ops, before any such buffer is made.  A
    // softmax counts the columns of its rows as the tiles of one call store
    // them.
    st = prepare_call_epilogue(c, decision, false, false, false, s->ep, why);
    if (st != status_t::success) return st;
    if (s->ep.softmax_at < s->ep.ops.size() || s->ep.staged_halves)
        return status_t::unimplemented;
    if (c.bf16) {
        st = native_bf16_prepare(c, p, 1, s->ep, false, s->bf16_op);
        s->ops = &s->bf16_op;
    } else {
        st = native_f32_prepare(c, p, 1, s->ep, s->f32_op);
        s->ops = &s->f32_op;
    }
    if (st != status_t::success) return st;
    // The weight is a prepack of the caller's (checked above), so the lease
    // holds nothing of the view's and the view may outlive it: run_rows()
    // points the view at the pack of each matrix.
    native_weight_lease_t lease;
    st = acquire_native_weight(s->weight, desc.wei_dt, desc.K, desc.N, desc.ldb,
            desc.transB, s->view, lease, 1);
    if (st != status_t::success) return st;
    s->view.paired = false;
    const bool tail = s->view.N % kNativeLayoutPackNr != 0;
    if (c.bf16)
        s->block = tail ? &route_block<native_route_t::bf16, true>
                        : &route_block<native_route_t::bf16, false>;
    else
        s->block = tail ? &route_block<native_route_t::f32, true>
                        : &route_block<native_route_t::f32, false>;
    // The units of the plan are made by the first run_rows() (make_units):
    // their count is checked here, so that a plan of too many is turned
    // away before a row is run.
    const int64_t units = native_partition_t(p, desc.M, 0, p.n_tiles).units();
    if (units < 1 || units > kMaxPreparedUnits) return status_t::unimplemented;
    if (native_thread_scratch(p.scratch_floats) == nullptr)
        return status_t::unimplemented;
    // A call the f32 kernels store themselves, in one pass, reads a raw
    // weight as well as its layout (reads_raw).
    s->raw = c.f32 && s->f32_op.dst != nullptr && p.kc >= desc.K
            && native_tile_slab_cols(native_kernel_kind_t::f32, p.nr)
                    == kNativeLayoutPackNr;
    // No plan line: the tiles of a batched call log none, its call logs one.
    state_ = s.release();
    return status_t::success;
}

bool native_matrix_tiles_t::reads_raw() {
    if (state_ == nullptr || !state_->raw) return false;
    state_t &s = *state_;
    // The block of the last columns when N is no whole blocks, zero past
    // them, made once: without memory for it the call reads no raw weight.
    if (s.desc.N % kNativeLayoutPackNr != 0 && !s.tail) {
        const size_t floats
                = static_cast<size_t>(s.desc.K) * kNativeLayoutPackNr;
        s.tail.reset(new (std::nothrow) float[floats]());
        s.raw = s.tail != nullptr;
    }
    return s.raw;
}

status_t native_matrix_tiles_t::run_rows_raw(const void *src,
        const void *weight, int ldb, void *dst, int m0, int rows) {
    state_t &s = *state_;
    const native_plan_t &p = s.plan;
    constexpr int kBlock = kNativeLayoutPackNr;
    const int N = s.desc.N, K = s.desc.K;
    const int lda = s.f32_op.lda, ldc = s.f32_op.ldc;
    const int tail_cols = N % kBlock, whole = N - tail_cols;
    // The block of the last columns is reads_raw()'s: none, no row.
    if (tail_cols != 0 && !s.tail) return status_t::failure;
    // The sums of the last columns, before they are stored: one row call.
    float *acc = native_thread_scratch(p.scratch_floats);
    if (acc == nullptr) return status_t::failure;
    const float *A = static_cast<const float *>(src);
    const float *B = static_cast<const float *>(weight);
    float *C = static_cast<float *>(dst);
    if (tail_cols != 0 && s.tail_of != weight) {
        copy_f32_columns(B + whole, ldb, s.tail.get(), kBlock, K, tail_cols);
        s.tail_of = weight;
    }
    // Row block by row block, each over every 32 columns in turn: the
    // order of run_rows(), and its row calls.
    const int m1 = m0 + rows;
    for (int r0 = m0; r0 < m1; r0 += p.mb) {
        const int r1 = std::min(m1, r0 + p.mb);
        for (int n = 0; n < N; n += kBlock) {
            const bool last = n >= whole;
            const float *b = last ? s.tail.get() : B + n;
            const int b_stride = last ? kBlock : ldb;
            for (int ir = r0; ir < r1; ir += p.mr) {
                const int mr = std::min(p.mr, r1 - ir);
                const float *a = A + static_cast<size_t>(ir) * lda;
                float *d = C + static_cast<size_t>(ir) * ldc + n;
                if (!last) {
                    s.f32_op.kern[mr](a, lda, b, b_stride, d, ldc, K, K, 0.0f);
                    continue;
                }
                if (tail_cols <= 16 && s.f32_op.runs != nullptr)
                    s.f32_op.runs[mr](
                            a, lda, b, b_stride, acc, kBlock, K, K, 0.0f);
                else
                    s.f32_op.kern[mr](
                            a, lda, b, b_stride, acc, kBlock, K, K, 0.0f);
                copy_f32_columns(acc, kBlock, d, ldc, mr, tail_cols);
            }
        }
    }
    return status_t::success;
}

status_t native_matrix_tiles_t::run(
        const void *src, const void *packed, void *dst) {
    return run_rows(src, packed, dst, 0, state_->desc.M);
}

status_t native_matrix_tiles_t::run_rows(
        const void *src, const void *packed, void *dst, int m0, int rows) {
    state_t &s = *state_;
    // The units of the plan, at the first rows the call runs this way.
    if (!s.units && !s.make_units()) return status_t::failure;
    // The thread's scratch: a call between two matrices may have grown it.
    float *acc = native_thread_scratch(s.plan.scratch_floats);
    if (acc == nullptr) return status_t::failure;
    s.view.base = static_cast<const uint8_t *>(packed);
    s.ep.dst = dst;
    s.ep.beta_src = dst;
    if (s.ep.adds_dst) s.ep.ops[0].operand.buf = dst;
    if (s.ops == &s.bf16_op) {
        s.bf16_op.A = static_cast<const uint16_t *>(src);
        if (s.bf16_op.dst != nullptr) s.bf16_op.dst = static_cast<float *>(dst);
    } else {
        s.f32_op.A = static_cast<const float *>(src);
        if (s.f32_op.dst != nullptr) s.f32_op.dst = static_cast<float *>(dst);
    }
    // The rows of each unit in the range: a unit's rows are computed row
    // call by row call, each from its own row on, so that part of a unit
    // is the same sums as the unit's.
    const int K = s.desc.K, m1 = m0 + rows;
    for (int i = 0; i < s.unit_count; ++i) {
        const native_work_unit_t &u = s.units[i];
        const int lo = std::max(u.m0, m0), hi = std::min(u.m0 + u.rows, m1);
        if (lo < hi)
            s.block(s.plan, s.ops, s.view, s.ep, hi - lo, K, lo, u.n0, u.tiles,
                    acc);
    }
    return status_t::success;
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
