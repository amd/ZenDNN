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

#ifndef MATMUL_NATIVE_BRGEMM_FAMILIES_INT8_INT8_CALL_HPP
#define MATMUL_NATIVE_BRGEMM_FAMILIES_INT8_INT8_CALL_HPP

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "common/error_status.hpp"
#include "common/zendnnl_compat.hpp"
#include "lowoha_operators/matmul/lowoha_common.hpp"
#include "lowoha_operators/matmul/lowoha_quant_layout.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_plan_fields.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_src_quant.hpp"
#include "lowoha_operators/matmul/matmul_native/common/gemm_descriptor.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_format.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_int8_scheme.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_operator_bridge.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

using zendnnl::error_handling::status_t;

/// Bytes covered by complete 64-byte vectors. Loops use k < this end instead
/// of k + 64 <= n, whose addition overflows when n is near INT32_MAX.
inline constexpr int int8_full_vector_bytes(int n) {
    return n > 0 ? n - n % 64 : 0;
}

/// The decision of an INT8 call with weight scales params.quant_params and
/// bias (params.dtypes.bias, or nullptr):
///   * a weight of group scales only (kNativeGroupedTypes: an s4 weight):
///     per_group, of the G of its {G, N} weight scales
///     (int4_scale_groups; G 1 is one group over K); the fused order, with a
///     direct store, at alpha 1 and beta 0 into an f32 or bf16 dst; the
///     reference order otherwise, over one group with alpha other than 1 or
///     beta other than 0 with the scales after the group
///     (scales_after_groups);
///   * per_group when int8_scale_groups(params, desc.N) > 0, or, with
///     per-tensor or per-channel weight scales (or none), when
///     int8_source_groups(params, desc.M, desc.N) > 0 (scales_after_groups);
///     else per_channel;
///   * per_channel: the reference order with alpha other than 1, beta other
///     than 0 or a u8, s8 or s32 destination, which rounds the value to an
///     integer; the fused order otherwise;
///   * per_group: the reference order, alpha and beta after the groups (in
///     the epilogue, or with scales_after_groups in the tile, before the
///     weight scales);
///   * bias_in_dequant: a per-channel call of the fused order with an f32,
///     bf16 or f16 bias;
///   * direct_store: a per-channel call of the fused order, or a per-group
///     call with per-group weight scales, alpha 1 and beta 0, with an f32 or
///     bf16 destination.
native_int8_decision_t decide_int8_call(const GemmDescriptor &desc,
        const matmul_params &params, const void *bias);

struct native_int8_shift_store_t;

/// Per-call INT8 operands, prepared once before the tile loop.
struct native_int8_call_t {
    /// Source rows of K bytes zero padded to whole words of the weight's
    /// format (quads, or octets of s4 nibbles), lda apart: u8, or s8 when
    /// src_signed, which the per-channel tile reads as s8 + 128 (compensated
    /// by a zero point raised by 128) and the group kernels read as it is
    /// (the weight read by its format's decode, compensated by group_shift).
    /// The group kernel reads a u8 source and the weight as they are and
    /// takes the zero point times each group's column sums of the weight.
    const uint8_t *A = nullptr;
    int lda = 0;
    bool src_signed = false;
    /// The route of the call's plan (native_problem_t::route()), whose
    /// kernels the tiles take.
    native_route_t route = native_route_t::s8_channel;
    /// A holds an s8 source rewritten for the per-channel tile, each byte
    /// s8 + 128 (its top bit flipped): the tile reads it on the kernels of a
    /// u8 source, with the zero point src_signed raises by 128.  Only of a
    /// per-channel call on the tiles (prepare_int8_call's u8_view).
    bool src_flipped = false;
    /// Per row (stride 1) or per tensor (stride 0).
    const float *src_scale = nullptr;
    int src_scale_stride = 0;
    /// Per row or per tensor; nullptr when zero.
    const int32_t *src_zp = nullptr;
    int src_zp_stride = 0;
    /// Weight column order; per column (stride 1) or per tensor (stride 0).
    /// Of type wei_scale_type, read in place: a call reads only its tiles'
    /// columns.
    const void *wei_scale = nullptr;
    native_scale_t wei_scale_type = native_scale_t::f32;
    int wei_scale_stride = 0;
    /// The f32 {groups, N} offsets M' of a GGML format with an affine term
    /// (Q4_K): S * dot(A, q - 8) - M' * sum(A).  Null for every other call.
    const float *wei_offset = nullptr;
    /// decide_int8_call's.  per_group: the weight scales are per group of
    /// group_quads K quads, element (g, n) at g * N + n, and the source scale
    /// of row m and group g is at src_scale_stride * m +
    /// src_scale_group_stride * g.  The tile sums each group exactly, then
    /// adds (f32(sum) * src scale) * wei scale over the groups in order (in
    /// the fused order of an s4 weight, fma(f32(sum), wei scale, C) over the
    /// groups, then C * src scale, or, with src_scale_group_stride, fma(
    /// f32(sum), src scale * wei scale, C), the product zero where the sum
    /// is zero); alpha, beta and the bias are the epilogue's, unless:
    native_int8_scheme_t scheme = native_int8_scheme_t::per_channel;
    /// decide_int8_call's: the group kernel takes unit weight scales, and
    /// the tile applies alpha, wei_scale (per column or per tensor) and beta
    /// to the sum of the groups, one rounding each, in the reference
    /// algorithm's order: (alpha * S) * wei_scale + beta * C into an f32,
    /// bf16 or f16 destination, (alpha * S + beta * C) * wei_scale into an
    /// integer one.
    /// Over an s4 weight of one group the kernel takes unit source scales
    /// too, and the tile applies the source scale before wei_scale: ((alpha
    /// * S) * src_scale) * wei_scale + beta * C, or ((alpha * S + beta * C) *
    /// src_scale) * wei_scale.
    bool scales_after_groups = false;
    int groups = 0;
    int group_quads = 0;
    int src_scale_group_stride = 0;
    /// per_group, s8 source: -(1 << shift_bits) times the sum of row m's
    /// source values over group g, at m * groups + g: it cancels what the
    /// group kernel's reading of the weight (its format's decode: w + 128 of
    /// an s8 weight, w + 8 of an s4 one) adds to the group's sum; shift_bits
    /// is the format's offset_bits.  Written by ready_group_shifts.  In
    /// shift_store when they fit it (the store then has to outlive every use
    /// of the call), else in shift_buf; null where each worker makes its own
    /// (native_int8_dq_t::worker).
    int32_t *group_shift = nullptr;
    int shift_bits = 0;
    /// per_group, s8 source, and a source the tile region quantizes (dq):
    /// the rows.  Those of a per-group call whose workers do not each make
    /// their own shifts are claimed shift_chunk at a time; shift_rows[0] is
    /// the next chunk a tile may claim, shift_rows[1 + c] is set once the
    /// shifts of chunk c are written.  shift_rows is in shift_store when the
    /// claims fit it (as group_shift), else in shift_rows_buf.
    int rows = 0;
    int shift_chunk = 1;
    std::atomic<int> *shift_rows = nullptr;
    /// Weight column order (f32, bf16 or f16); set when the dequantization
    /// takes the bias (bias_in_dequant, when the plan allows it).
    const void *bias = nullptr;
    data_type_t bias_dt = data_type_t::f32;
    /// From the descriptor; a per-channel call applies them in its tile.
    float alpha = 1.0f;
    float beta = 0.0f;
    /// decide_int8_call's.  reference, per channel: the kernel yields f32(S),
    /// and alpha, the zero-point term, the scales and beta take one rounding
    /// each in the reference algorithm's order, ((alpha * S + Z) *
    /// src_scale) * wei_scale + beta * C into an f32, bf16 or f16
    /// destination, ((alpha * S + beta * C + Z) * src_scale) * wei_scale
    /// into an integer one, S the raw integer sum, C the destination read as
    /// float, Z the zero-point term; the bias is the epilogue's.
    native_int8_order_t order = native_int8_order_t::fused;
    /// The C a nonzero beta of a per-channel call reads, element (m, n) at
    /// m * ldc + n; the caller sets it after prepare_int8_call.
    const void *dst = nullptr;
    data_type_t dst_dt = data_type_t::none;
    int ldc = 0;
    /// The zero points can make the int32 zero-point term wrap: the kernels
    /// compute it in int64.
    bool wide_zp = false;
    std::vector<uint8_t> a_buf;
    std::vector<float> scale_buf;
    std::vector<int32_t> zp_buf;
    /// Storage the caller lends for the group shifts and chunk claims, set
    /// before prepare_int8_call (native_int8_shift_store_t), or null.  A
    /// field rather than an argument of prepare_int8_call, where it would
    /// take a stack slot on the path of every INT8 call.
    native_int8_shift_store_t *shift_store = nullptr;
    /// group_shift and shift_rows when they are not in shift_store.
    std::unique_ptr<int32_t[]> shift_buf;
    std::unique_ptr<std::atomic<int>[]> shift_rows_buf;
    /// A dynamically quantized source and the scales and zero points the
    /// quantizer allocated; of a source the tile region quantizes into the
    /// call's buffers (native_int8_dq_t::shared), those buffers, allocated
    /// as the quantizer allocates them.
    native_quant_buffers_t src_buffers;
    /// Where the source is quantized: set by the caller before
    /// prepare_int8_call, as shift_store, to the plan's mode where the tile
    /// region can quantize the source (native_int8_dq), else separate;
    /// prepare_int8_call sets it back to separate, and quantizes the source
    /// itself, without memory for the region's buffers.  Of another mode,
    /// the region quantizes (quantize_int8_source) the rows rows of lda
    /// values of dq_src_dt at dq_src, lda apart, with quantizer dq_quant
    /// (kNativeSrcQuants), each row as the separate pass does, into
    /// dq_row_scales scales a row (one, or one per group of the call's),
    /// rounding each to dq_scale_dt and reading it back as the tiles read a
    /// scale the quantizer stored, and of a quantizer with zero points (to
    /// u8) an s32 zero point a row; dq_scales, when set, takes the scales in
    /// dq_scale_dt, a row's after the row before's, and dq_zps, when set,
    /// the zero points.  shared: into A, src_scale (dq_scales itself where
    /// dq_scale_dt is f32) and src_zp, every thread of the region a share
    /// of the units (the values of one scale: rows, or groups of a source
    /// scaled per group); dq_scales and src_zp are the caller's buffers,
    /// else src_buffers'.  worker: each worker w into its own buffers,
    /// dq_worker_bytes bytes at dq_workers + w * dq_worker_bytes (rows, f32
    /// scales, the zero points of a quantizer with them and the group shifts
    /// of a per-group call, each in whole cache lines), which its tiles read
    /// (native_int8_source); A, src_scale, src_zp and group_shift stay
    /// null, and worker 0 writes the caller's buffers, dq_scales and dq_zps,
    /// when it gave them.
    native_int8_dq_t dq = native_int8_dq_t::separate;
    native_src_quant_t dq_quant = native_src_quant_t::per_token;
    int dq_row_scales = 1;
    const void *dq_src = nullptr;
    data_type_t dq_src_dt = data_type_t::none;
    void *dq_scales = nullptr;
    data_type_t dq_scale_dt = data_type_t::f32;
    int32_t *dq_zps = nullptr;
    uint8_t *dq_workers = nullptr;
    size_t dq_worker_bytes = 0;
    /// The workers' buffers of a call that needs more than a thread keeps
    /// (kInt8DqWorkerKeepBytes), freed with the call; dq_workers points
    /// into them.
    std::unique_ptr<uint8_t, native_aligned_free_t> dq_owned;
};

/// The quantized source a tile of an INT8 call reads: rows lda apart, their
/// scales, group shifts and zero points, laid out as native_int8_call_t's
/// A, src_scale, group_shift and src_zp.
struct native_int8_source_t {
    const uint8_t *A = nullptr;
    const float *scale = nullptr;
    const int32_t *shift = nullptr;
    const int32_t *zp = nullptr;
};

/// The source the calling thread last quantized as a worker of a call
/// whose workers each quantize their own (quantize_int8_source).
native_int8_source_t native_worker_source();

/// The source the tiles of call read: the calling worker's where each
/// worker quantizes its own (native_int8_dq_t::worker), else the call's.
inline native_int8_source_t native_int8_source(const native_int8_call_t &call) {
    if (call.dq == native_int8_dq_t::worker) return native_worker_source();
    return {call.A, call.src_scale, call.group_shift, call.src_zp};
}

/// The INT8 tile serves the call's weight, source and quantization params
/// with decision, decide_int8_call's for them (unimplemented otherwise, with
/// *why, when why is not null, naming the reason).  Does no work and reads
/// no buffer.  Weight zero points other than a GGML format's affine offset,
/// a gated activation with beta over a dst of fewer than N columns, and a
/// source the call quantizes to s8 with a source zero point buffer are not
/// served.
/// Per-group weight scales
/// need groups of whole K quads, an f32, bf16, u8, s8 or s32 dst, and an s8
/// source without a zero point (or a bf16 / f32 source quantized to s8) with
/// a per-tensor, per-token or {M, G} source scale, or a u8 source (or a
/// bf16 / f32 source quantized to u8) with a per-tensor scale and zero point.
/// An s4 weight needs K at most kMaxNativeInt4K, {G, N} weight scales (G >=
/// 1) over groups of whole K quads of at most kMaxSafeInt4GroupK values,
/// and an s8 source (given, or a bf16 / f32 source quantized to s8) as
/// per-group weight scales take it: no u8 source, and no source zero point
/// buffer, also with a source the call quantizes.
status_t check_int8_call(const GemmDescriptor &desc,
        const matmul_params &params, const native_int8_decision_t &decision,
        const char **why = nullptr);

/// A dynamic quantization of the source: bf16 / f32 quantized in the call.
inline bool dynamic_source(const matmul_params &params) {
    return params.dynamic_quant
            && (params.dtypes.src == data_type_t::bf16
                    || params.dtypes.src == data_type_t::f32);
}

/// The call's source is s8: given, or quantized to s8 in the call.
inline bool int8_s8_source(const matmul_params &params) {
    return dynamic_source(params) ? params.dtypes.compute == data_type_t::s8
                                  : params.dtypes.src == data_type_t::s8;
}

/// G of a per-group {G > 1, N} weight scale, 0 for any other.
inline int int8_scale_groups(const matmul_params &params, int N) {
    if (!has_per_group_wei_scale(params.quant_params, N)) return 0;
    return static_cast<int>(
            std::min<int64_t>(params.quant_params.wei_scale.dims[0],
                    std::numeric_limits<int>::max()));
}

/// G of a {G >= 1, N} weight scale, 0 for any other: the groups of an s4
/// weight.
int int4_scale_groups(const matmul_params &params, int N);

/// G of a per-group {M, G > 1} source scale over a weight scale that
/// int8_scale_groups does not take, 0 otherwise; 0 for a null source-scale
/// buffer, unless the call quantizes its source.
inline int int8_source_groups(const matmul_params &params, int M, int N) {
    const auto &qp = params.quant_params;
    const auto &dims = qp.src_scale.dims;
    // Dims on a null buffer scale nothing, except those of a source the
    // call quantizes, whose quantizer makes the scales.
    if (has_per_group_wei_scale(qp, N) || dims.size() != 2 || dims[0] != M
            || dims[1] <= 1
            || (qp.src_scale.buff == nullptr && !dynamic_source(params)))
        return 0;
    return static_cast<int>(
            std::min<int64_t>(dims[1], std::numeric_limits<int>::max()));
}

/// The call may need group shifts (native_int8_call_t::group_shift): the
/// per-group scheme of decide_int8_call (a weight of group scales only,
/// kNativeGroupedTypes, or another quantized weight with int8_scale_groups
/// or int8_source_groups) over an s8 source.  Makes no call.
ZENDNNL_ALWAYS_INLINE inline bool int8_may_need_group_shifts(
        const GemmDescriptor &desc, const matmul_params &params) {
    const uint32_t wei = native_type_bit(desc.wei_dt);
    if ((wei & kNativeQuantizedTypes) == 0) return false;
    return int8_s8_source(params)
            && ((wei & kNativeGroupedTypes) != 0
                    || int8_scale_groups(params, desc.N) > 0
                    || int8_source_groups(params, desc.M, desc.N) > 0);
}

/// Storage a caller lends a call (native_int8_call_t::shift_store) for the
/// group shifts and chunk claims of a per-group call over an s8 source,
/// which prepare_int8_call fills.  Each part goes into it
/// when that part fits, whether or not the other does: the M x groups
/// shifts when they are at most kShifts, the claims when the call has at
/// most kChunks chunks; a part that does not fit is allocated.  Not
/// initialized; it must outlive every use of the call.
struct native_int8_shift_store_t {
    static constexpr int kShifts = 256;
    static constexpr int kChunks = 7;
    int32_t shifts[kShifts];
    std::atomic<int> rows[kChunks + 1];
};

/// Source bytes whose group shifts one claim of ready_group_shifts covers:
/// the claims, on one shared counter, stay few next to the work they hand
/// out.
constexpr int kShiftClaimBytes = 65536;

/// The rows of one claim of a per-group call over K source bytes a row
/// (K >= 1).
inline int int8_shift_claim_rows(int K) {
    return std::max(1, kShiftClaimBytes / K);
}

/// Quantizes a bf16 / f32 source per token or per tensor (or per group to
/// s8, with per-group weight scales) with matmul's
/// reorder_quantization_wrapper (scales and zero points written back to the
/// caller's buffers when it gave them), or adopts a u8 / s8 source with its
/// per-tensor, per-token or per-group scale and zero point, for a call
/// check_int8_call accepts with decision.  A transposed source of a weight
/// whose format quantizes it so (native_contract_t::transposed_as_given:
/// s4), or one the call quantizes to s8 with a scale per row (per tensor at
/// M 1) or per group of a type narrower than f32, is quantized in its own
/// layout, as matmul's other routes quantize it; any other transposed source
/// is made row-major first.  The source is copied only when it is transposed
/// or K is not whole quads.  The copies (and the transpose before a
/// quantization of the rows) work in blocks of copy_block rows (by
/// copy_block columns when they transpose), on the requested threads when
/// M * K >= copy_par_min.  The group shifts of a per-group call with an s8
/// source are left to its tiles (ready_group_shifts); the shifts and the
/// chunk claims each go into call.shift_store when the caller set it and
/// that part fits it, else they are allocated.  A call whose quantization
/// params it cannot use is unimplemented, with *why (when why is not null)
/// naming the reason.  route is the route of the call's plan
/// (native_problem_t::route() of the problem of desc, params and decision).
/// u8_view: the s8 source of a per-channel call is rewritten as s8 + 128
/// (native_int8_call_t::src_flipped), in place where the call owns its
/// bytes (a source it quantized or copied), else in a copy; in blocks of
/// copy_block rows, on the requested threads when M * K >= copy_par_min.
/// Only a call whose tiles read the source (not its GEMV kernels) may ask
/// for it.  A source the tile region quantizes (call.dq other than
/// separate) is left to it: prepare_int8_call takes the region's buffers
/// (native_int8_call_t::dq) instead, of dq_workers workers where each
/// worker quantizes the source (0: the call's team), and quantizes the
/// source itself where it finds no memory for them.
status_t prepare_int8_call(const GemmDescriptor &desc,
        const matmul_params &params, const native_int8_decision_t &decision,
        native_route_t route, const void *src, int copy_block,
        int64_t copy_par_min, native_int8_call_t &call,
        const char **why = nullptr, bool u8_view = false, int dq_workers = 0);

/// The copy prepare_int8_call makes of a source it does not read in place:
/// dst[m * ldd + k] = byte (m, k) of an M x K source stored row-major lds
/// apart, or column-major when trans; bytes K .. ldd of each row are
/// zeroed.  In blocks of block rows (block columns when trans), on nt
/// threads when M * K >= par_min; any M and K up to the int bound.
void copy_int8_source(const void *src, int lds, bool trans, int M, int K,
        uint8_t *dst, int ldd, int nt, int block, int64_t par_min);

/// Makes the group shifts of rows m0 .. m0 + mr of a prepared per-group call
/// ready: the tiles of a call claim the chunks of rows nobody has claimed
/// yet in order, each chunk once, until every chunk of the range is claimed,
/// then wait for the chunks of the range other tiles are writing.  Safe to
/// call concurrently on any ranges.  Where each worker quantizes its own
/// source (native_int8_dq_t::worker) its shifts are ready: it made them.
void ready_group_shifts(const native_int8_call_t &call, int m0, int mr);

/// The tile region of a call on route route, of groups groups
/// (decide_int8_call's), can quantize its source (native_int8_call_t::dq):
/// outside a parallel region, a bf16 / f32 source whose scales and zero
/// points one of the region's quantizers makes (native_src_quant_of: to s8
/// per token or per group of the call's groups, without a source zero
/// point buffer; to u8 per token, with a zero point a row), on the kernels
/// the separate pass runs for them (row_kernels_quantize), not transposed,
/// lda K and K whole words of the weight's format; to s8 on any INT8 route,
/// but on s8_channel only with the source read as it is (no u8_view), and
/// to u8 on the per-channel routes, whose tiles take a zero point a row; of
/// a weight of any GGML format, and without weight zero points but the
/// affine offset of one (native_ggml_offset: Q4_K).  The
/// plan names the mode and the rows (native_int8_plan_t::dq); the caller
/// checks that the call runs on the tiles, not the GEMV kernels, and is not
/// a tile of a batched call.
bool native_int8_fuses_dq(const GemmDescriptor &desc,
        const matmul_params &params, native_route_t route, bool u8_view,
        int groups);

/// Quantizes the source of a call whose tile region quantizes it
/// (native_int8_call_t::dq), as thread i of n: shared, the units U * i / n
/// .. U * (i + 1) / n of the call's U (M x dq_row_scales: rows, or groups of
/// a source scaled per group) on thread i of the region's n threads (none
/// for an i past them); worker, every unit into the buffers of worker i of
/// the region's n workers, whose tiles then read them (native_int8_source).
/// Allocates nothing and cannot fail: the call took its buffers before the
/// region.
void quantize_int8_source(const native_int8_call_t &call, int i, int n);

/// The INT8 calls whose source the calling thread had quantized in mode dq:
/// of a bf16 / f32 source the call quantizes, by the tile region or (dq
/// separate) before it.  A diagnostic; no call reads it.
uint64_t native_int8_dq_calls(native_int8_dq_t dq);

/// The next n calls whose tile region would quantize their source find no
/// memory for its buffers, and quantize it before the region.  For tests.
void native_fail_next_dq_buffers(unsigned n);

/// The most bytes of the workers' buffers (native_int8_dq_t::worker) a
/// thread keeps between its calls: a call that needs more takes buffers of
/// its own, freed with it.
constexpr size_t kInt8DqWorkerKeepBytes = size_t {8} << 20;

/// The bytes of the workers' buffers the calling thread keeps.  For tests.
size_t native_int8_dq_worker_bytes_kept();

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_FAMILIES_INT8_INT8_CALL_HPP
