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

#ifndef MATMUL_NATIVE_BRGEMM_KERNEL_INT8_NATIVE_INT8_UKERNEL_HPP
#define MATMUL_NATIVE_BRGEMM_KERNEL_INT8_NATIVE_INT8_UKERNEL_HPP

#include <cstddef>
#include <cstdint>
#include <limits>

#include "common/data_types.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_int8_scheme.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_types.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

using zendnnl::common::data_type_t;

/// Largest K for which the int32 accumulation of a u8 x s8 dot product
/// cannot overflow for any byte values; the zero-point term stays exact up
/// to it for a zero point within the source type's range, and in int64
/// (wide_zp) for any other.  The INT8 kernels take a larger K too, as
/// oneDNN's do: the int32 sum of the source as they read it (u8, or an s8
/// source plus 128) with the weight is exact for every such dot product
/// that fits int32, and wraps for one that does not.  Beyond this K its
/// column sums and zero-point correction use the same modulo-2^32 arithmetic,
/// so wrapped terms can still cancel.  An s4 weight group stays within its
/// own bound (kMaxSafeInt4GroupK).
inline constexpr int kMaxSafeInt8AccumK
        = std::numeric_limits<int32_t>::max() / (255 * 128);

/// Independent accumulator sets of the INT8 and INT4 kernels of mr rows and
/// nv vectors, over which they split K: mr * nv * sets chains in flight.
constexpr int native_int8_kernel_sets(int mr, int nv) {
    return mr * nv <= 2 ? 4 : (mr * nv <= 4 ? 2 : 1);
}

/// One MR x NR tile (NR = 16 * nv) over a native-layout INT8 block.
struct native_int8_ukernel_args_t {
    /// MR rows, k_quads * 4 readable bytes each.
    const uint8_t *A = nullptr;
    int lda = 0;
    /// Quad 0 of the tile's first pack column.
    const int8_t *B = nullptr;
    /// Bytes from B to quad 0 of the tile's second 16 columns (nv 2): 64
    /// inside one block, or where a paired tile's up run starts.
    size_t b_second = 64;
    /// nv 4: bytes from B to quad 0 of the tile's third 16 columns, the
    /// first of the next block; its fourth 16 lie b_second after them.
    size_t b_next = 0;
    /// Bytes between consecutive K quads of B.
    int b_stride = 0;
    int k_quads = 0;
    const int32_t *col_sum = nullptr; ///< NR
    /// MR zero points, + 128 for a signed A (without it when wide_zp).
    const int32_t *zp = nullptr;
    /// The zero-point term in int64 (the shift for a signed A added there):
    /// exact for any zero point, where the int32 form wraps once K times the
    /// largest |a - zp| times 128 exceeds the int32 range.
    bool wide_zp = false;
    const float *src_scale = nullptr; ///< MR
    const float *wei_scale = nullptr; ///< NR
    const float *bias = nullptr; ///< NR, or nullptr
    float *C = nullptr;
    int ldc = 0;
    /// For a K split into passes: int32 sums of the tile at C's positions
    /// (m * ldc + n).  A pass after the first adds the sums found there; a
    /// pass before the last stores its sums there and leaves C to the last.
    /// nullptr for a call over all of K.
    int32_t *partial = nullptr;
    bool first_pass = true;
    bool last_pass = true;
    /// When set, the result goes here instead of C: MR rows dst_ldc
    /// elements apart, bf16 rounded to nearest even or f32.
    void *dst = nullptr;
    int dst_ldc = 0;
    bool dst_bf16 = false;
};

/// C[m][n] = f32(acc - zp[m] * col_sum[n]) * (src_scale[m] * wei_scale[n]),
/// or one FMA with bias[n], where acc is the int32 dot product of row m and
/// column n (over all passes).  A signed A is read as A + 128.  The int32
/// arithmetic wraps (int64 for the zero-point term with wide_zp) and the f32
/// operations run in exactly this order, so equal inputs give equal bits.
using native_int8_ukernel_fn_t = void (*)(const native_int8_ukernel_args_t &);

/// Vectors of the widest call of these kernels: 64 columns, two blocks of
/// 32 under one broadcast of each source quad.
inline constexpr int kNativeInt8WideNv = 4;

/// Largest MR served for NR = 16 * nv: 12 at nv 1 or 2, 6 at
/// kNativeInt8WideNv, whose 4 * MR accumulators, four B vectors, broadcast
/// and flip constant fit the 32 vector registers; 0 otherwise.
int native_int8_ukernel_max_mr(int nv);

/// The kernel of a weight of format, of an s8 source with src_signed (a
/// source whose bytes are already those of a + 128 takes the kernel of a u8
/// one); nullptr outside MR 1 .. native_int8_ukernel_max_mr(nv), and for a
/// format whose decode is not byte_offset: these kernels read its bytes as
/// they are against the source read as a + 128, the same sums.
native_int8_ukernel_fn_t select_native_int8_ukernel(
        native_format_t format, int mr, int nv, bool src_signed);

/// A batch-reduce INT8 kernel over one MR x NR tile (NR = 16 * nv): a batch
/// of (A, B) blocks, each reduced exactly in int32, then taken through a
/// per-element step into f32 accumulators that stay in registers across the
/// batch; C enters before the first element and leaves after the last.  The
/// per-group tile runs it with one element per K group.
struct native_int8_group_ukernel_args_t {
    // The batch.  Element g multiplies MR rows of s8 (or u8) source, at A + g
    // * a_step and lda apart, by B + g * b_step, k_quads K quads each.
    const uint8_t *A = nullptr;
    int lda = 0;
    size_t a_step = 0;
    /// Quad 0 of the tile's first pack column; b_stride bytes between quads.
    /// Against an s8 source the weight is read as w + 128.
    const int8_t *B = nullptr;
    int b_stride = 0;
    size_t b_step = 0;
    /// The tile's second 16 columns (nv 2): quad 0 b_second bytes after B,
    /// weight scales scale_second elements after the first 16 columns'; 64
    /// and 16 inside one block, or where a paired tile's up run starts.
    size_t b_second = 64;
    int scale_second = 16;
    int k_quads = 0;
    int batch = 0;
    // The step of element g, for row m: against an s8 source the row's int32
    // sum starts at shift[m * shift_ld + g * shift_step], which cancels what
    // reading the weight as w + 128 adds (-128 times the sum of the row's
    // source values over the element); against a u8 source it is the exact
    // sum of (a - src_zp) * w, src_zp times the element's column sums of the
    // weight taken from the sum of a * w.  The scales are src_scale[m *
    // src_scale_ld + g * src_scale_step] and the NR weight scales from
    // element g * wei_scale_step of wei_scale on, of type wei_scale_type
    // (f32, bf16 or f16), each read exactly as f32.
    const int32_t *shift = nullptr;
    int shift_ld = 0;
    int shift_step = 0;
    /// The zero point of a u8 source; the sum of an element is exact when
    /// it fits int32, and for any zero point in the wide form.
    int32_t src_zp = 0;
    const float *src_scale = nullptr;
    int src_scale_ld = 0;
    int src_scale_step = 0;
    const void *wei_scale = nullptr;
    int wei_scale_step = 0;
    native_scale_t wei_scale_type = native_scale_t::f32;
    /// The f32 tile, ldc apart.  With accumulate it holds the sum of the
    /// elements before this batch; else the sum starts at +0.0.
    float *C = nullptr;
    int ldc = 0;
    bool accumulate = false;
    /// When set, the sum is stored here instead of C: MR rows dst_ldc
    /// elements apart, bf16 rounded to nearest even or f32.
    void *dst = nullptr;
    int dst_ldc = 0;
    bool dst_bf16 = false;
};

/// C[m][n] (+)= the sum over the batch, in order, of (f32(S_g) *
/// src_scale_g) * wei_scale_g[n], where S_g is the exact int32 sum of row m
/// of element g's A times column n of its B (shift_g plus the dot product of
/// the s8 source and the weight read as w + 128, or the dot product of the u8
/// source and the weight less src_zp times the weight's column sum, that
/// term in int64 in the wide form, whose S_g is exact for any zero point and
/// equal to the int32 form's wherever that one does not wrap): one rounding
/// per operation and no fused multiply-add, the first element added to the
/// entry value of C (+0.0 without accumulate).  Equal inputs give equal
/// bits.
using native_int8_group_ukernel_fn_t
        = void (*)(const native_int8_group_ukernel_args_t &);

/// Largest MR served for NR = 16 * nv: 12 at nv 1, 6 at nv 2, 0 otherwise,
/// for either source.  The int32 and f32 accumulators, the B vectors, the
/// broadcast source, the flip constant (the column sums and the ones of a u8
/// source) and the step's scales fit the 32 vector registers.
int native_int8_group_ukernel_max_mr(int nv);

/// The kernel of a weight of format, by its decode; of a u8 source with
/// src_u8 (its wide form with wide_zp), of an s8 source otherwise; nullptr
/// outside MR 1 .. native_int8_group_ukernel_max_mr(nv) and for a format of
/// no route on these kernels.
native_int8_group_ukernel_fn_t select_native_int8_group_ukernel(
        native_format_t format, int mr, int nv, bool src_u8,
        bool wide_zp = false);

/// Whether the kernels of every source a call of scheme over a weight of
/// format takes, u8 and s8, exist at mr rows and nv vectors: the
/// per-channel kernels for per_channel, the group kernels for per_group.
bool native_int8_kernels_serve(
        native_format_t format, native_int8_scheme_t scheme, int mr, int nv);

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_KERNEL_INT8_NATIVE_INT8_UKERNEL_HPP
