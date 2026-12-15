/********************************************************************************
# * Copyright (c) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# *
# * Licensed under the Apache License, Version 2.0 (the "License");
# * you may not use this file except in compliance with the License.
# * You may obtain a copy of the License at
# *
# *     http://www.apache.org/licenses/LICENSE-2.0
# *
# * Unless required by applicable law or agreed to in writing, software
# * distributed under the License is distributed on an "AS IS" BASIS,
# * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# * See the License for the specific language governing permissions and
# * limitations under the License.
# *******************************************************************************/

#ifndef _LOWOHA_COMMON_HPP
#define _LOWOHA_COMMON_HPP

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>

#include "common/op_config.hpp"
#include "common/post_op.hpp"
#include "common/zendnnl_api.hpp"
#include "lowoha_operators/matmul/lru_cache/lru_cache.hpp"
#include "lowoha_operators/matmul/lru_cache/zendnnl_key.hpp"
#include "lowoha_operators/reorder/reorder_format_tag.hpp"
#include "memory/memory_utils.hpp"

namespace zendnnl {
namespace lowoha {

/**
 * @brief User-provided kernel shape and thread-count hints.
 *
 * These values are carried by operator parameter structures for backend use.
 * Zero values mean unspecified.
 */
struct kernel_hints {
    int64_t m_hint = 0;
    int32_t nt_hint = 0;
};

namespace matmul {

using namespace zendnnl::memory;
using namespace zendnnl::common;
using zendnnl::lowoha::packed_format;
using zendnnl::lowoha::reorder_format_tag;

/**
 * @brief Structure to hold data types for matrix multiplication operands
 */
struct matmul_data_types {
    data_type_t src = data_type_t::none; ///< Source matrix data type
    data_type_t wei = data_type_t::none; ///< Weight matrix data type
    data_type_t dst = data_type_t::none; ///< Destination matrix data type
    data_type_t bias = data_type_t::none; ///< Bias vector data type
    data_type_t compute = data_type_t::none; ///< Computation data type
};

/**
 * @brief Structure for post-operation parameters
 *
 * A sum post-op adds alpha * (dst - beta), where dst is the destination as
 * the call found it: alpha is the scale (default 1) and beta the zero point,
 * which only an s8 / u8 destination takes. It reads dst in the destination
 * data type and takes no buffer: buff stays nullptr, and dtype is none or the
 * destination type.
 *
 * A hardswish post-op gives x * max(0, min(1, alpha * x + beta)), as
 * oneDNN's eltwise_hardswish does. With alpha left unset (NaN) it is the
 * standard hardswish, alpha = 1 / 6 and beta = 1 / 2, whatever beta holds;
 * with alpha given, beta is read as given. A hardsigmoid post-op gives
 * max(0, min(1, alpha * x + beta)), as oneDNN's eltwise_hardsigmoid does,
 * with the same defaults.
 *
 * A binary post-op combines the result with the tensor at buff, element by
 * element: binary_add adds it, binary_sub subtracts it, binary_mul
 * multiplies by it and binary_div divides by it.
 */
struct matmul_post_op {
    zendnnl::common::post_op_type_t po_type; ///< Type of post-operation
    void *buff; ///< Buffer for binary operations
    data_type_t dtype; ///< Data type of the buffer
    std::vector<int64_t> dims; ///< Dimensions of the buffer
    float alpha; ///< Alpha parameter; NaN means use the post-op default
    float beta; ///< Beta parameter for operations
    int leading_dim; ///< Leading dimension for the buffer

    /**
   * @brief Default constructor for matmul_post_op
   */
    matmul_post_op()
        : po_type(zendnnl::common::post_op_type_t::none)
        , buff(nullptr)
        , dtype(data_type_t::none)
        , dims()
        , alpha(std::numeric_limits<float>::quiet_NaN())
        , beta(0.0f)
        , leading_dim(-1) {}

    /**
     * @brief Whether the caller explicitly supplied alpha.
     *
     * NaN is reserved as the unset sentinel. This keeps an explicit zero
     * distinguishable from an omitted value.
     */
    bool has_alpha() const noexcept { return !std::isnan(alpha); }

    /**
     * @brief Return caller alpha or the default for this post-op.
     */
    float alpha_or_default() const noexcept {
        if (has_alpha()) { return alpha; }
        switch (po_type) {
            case zendnnl::common::post_op_type_t::elu:
            case zendnnl::common::post_op_type_t::swish:
            case zendnnl::common::post_op_type_t::sum: return 1.0f;
            case zendnnl::common::post_op_type_t::hardswish:
            case zendnnl::common::post_op_type_t::hardsigmoid:
                return 1.0f / 6.0f;
            default: return 0.0f;
        }
    }

    /**
     * @brief Return beta, or for a hardswish or hardsigmoid whose alpha is
     *        unset the 1 / 2 of the standard one.
     */
    float beta_or_default() const noexcept {
        return (po_type == zendnnl::common::post_op_type_t::hardswish
                       || po_type
                               == zendnnl::common::post_op_type_t::hardsigmoid)
                        && !has_alpha()
                ? 0.5f
                : beta;
    }

    /**
     * @brief Materialize the post-op-specific alpha default in this object,
     *        and with it the beta of a hardswish or hardsigmoid whose alpha
     *        is unset.
     */
    void apply_alpha_default() noexcept {
        if (!has_alpha()) {
            beta = beta_or_default();
            alpha = alpha_or_default();
        }
    }
};

/**
 * @brief Structure for quantization parameters (scales and zero-points)
 */
struct matmul_quantization_params_t {
    /**
   * @brief Individual quantization parameter (scale or zero-point)
   *
   * Dimensions determine quantization granularity for weight matrix [K, N]:
   *   - Per-tensor:  dims = {} or {1}     → single scale for all weights
   *   - Per-channel: dims = {1, N}        → one scale per output channel
   *   - Per-group:   dims = {G, N}        → G groups along K, where G = K/group_size
   */
    struct matmul_quant_t {
        const void *buff; ///< Pointer to quantization data buffer
        data_type_t dt; ///< Data type of the buffer
        std::vector<int64_t> dims; ///< Dimensions of the quantization tensor

        /**
     * @brief Default constructor for matmul_quant_t
     */
        matmul_quant_t() : buff(nullptr), dt(data_type_t::none), dims() {}
    };

    matmul_quant_t src_scale; ///< Source tensor scale
    matmul_quant_t wei_scale; ///< Weight tensor scale
    matmul_quant_t dst_scale; ///< Destination tensor scale
    matmul_quant_t src_zp; ///< Source tensor zero-point
    matmul_quant_t wei_zp; ///< Weight tensor zero-point
    matmul_quant_t dst_zp; ///< Destination tensor zero-point
    /// Per-tensor f32 multiplier applied on top of `wei_scale`, as NVFP4's
    /// global; each expert of a grouped call carries its own, and routed
    /// MoE slices a stacked `{E, 1}` one per expert.
    matmul_quant_t wei_global_scale;

    /**
   * @brief Default constructor for quantization parameters
   */
    matmul_quantization_params_t()
        : src_scale()
        , wei_scale()
        , dst_scale()
        , src_zp()
        , wei_zp()
        , dst_zp()
        , wei_global_scale() {}
};

/**
 * @struct batch_params_t
 * @brief A structure to encapsulate batch dimensions and batch strides.
 *
 * This structure contains batch sizes (Batch_A and Batch_B) and batch strides
 * for source, weight, and destination tensors. The batch strides specify the
 * element offset between consecutive batches in memory.  Each stride is
 * counted in elements of its own tensor's data type.
 */
struct matmul_batch_params_t {
    int Batch_A = 1; /**< Batch size for source tensor. */
    int Batch_B = 1; /**< Batch size for weight tensor. */
    size_t batch_stride_src
            = -1; /**< Element stride between source batches (-1 means calculate from dimensions). */
    size_t batch_stride_wei
            = -1; /**< Element stride between weight batches (-1 means calculate from dimensions). */
    size_t batch_stride_dst
            = -1; /**< Element stride between destination batches (-1 means calculate from dimensions). */

    /**
   * @brief Default constructor for `matmul_batch_params_t`.
   *
   * Initializes Batch_A and Batch_B to 1, and all strides to -1.
   */
    matmul_batch_params_t()
        : Batch_A(1)
        , Batch_B(1)
        , batch_stride_src(-1)
        , batch_stride_wei(-1)
        , batch_stride_dst(-1) {}
};

/**
 * @brief Structure describing the packing format of weight matrix B.
 *
 * pack_format_b = 0 (default): weights are in standard unpacked layout.
 * pack_format_b = 1: weights are in GGML block-quantized packed format and
 *                     must be unpacked.  The concrete block format is inferred
 *                     from the weight dtype: s8 -> Q8_0 (int8 weights + per-
 *                     group fp16 scales), s4 -> Q4_0 (4-bit weights converted
 *                     to compact signed s4 plus a separate scale table).
 *
 * Q4_0 defaults to plain block_q4_0.  Set is_superblock to select the 8-row
 * interleaved repack: block_q4_0x8 for Q4_0, block_q4_Kx8 for Q4_K
 * (ggml_type 1).  Either superblock requires an s4 weight and an
 * output-channel count (N) divisible by 8.  Q4_0x8 nibbles are already
 * signed; the plain Q4_0 path is the one that removes GGML's +8 bias.
 * Q4_Kx8 nibbles stay unsigned, so that path still stores q-8.
 *
 * ggml_type 0 keeps the dtype inference above.  1 selects Q4_K on an s4
 * weight.  After unpack, ggml_type stays 1 and quant_params.wei_zp holds the
 * f32 per-group offset.  A filled wei_zp with ggml_type == 0 keeps its
 * existing zero-point meaning.
 *
 * The unpack leaves ggml_type on the library's copy of the params naming the
 * block format it unpacked: 1 for Q4_K, 2 for Q4_0 (plain or superblock), 8
 * for Q8_0 (kGgmlTypeQ4_K, kGgmlTypeQ4_0, kGgmlTypeQ8_0 of
 * ggml_weight_unpack.hpp).  The native BRGEMM plans and tunes the weight of
 * each mark with that format's family.  On input, a value other than 1
 * infers the format from the weight dtype, as 0 does.
 */
struct pack_format {
    int pack_format_b; ///< 0 = unpacked (default), 1 = GGML packed weights
    /// false = plain block.  true = 8-row interleave (Q4_0x8 or Q4_Kx8).
    bool is_superblock;
    /// 0 = infer Q8_0/Q4_0 from the weight dtype.  1 = Q4_K.  After the
    /// unpack: 1 Q4_K, 2 Q4_0, 8 Q8_0.
    uint8_t ggml_type;

    pack_format() : pack_format_b(0), is_superblock(false), ggml_type(0) {}
};

/**
 * @brief Gated activation applied after a direct matrix multiplication.
 */
enum class matmul_gated_act_t : int {
    none = 0, ///< No gated activation.
    silu_and_mul = 1, ///< SiLU(gate) * up — split-halves [gate | up].
    gelu_and_mul = 2, ///< GELU(gate) * up — split-halves [gate | up].
    swiglu_oai_mul = 3, ///< SwigluOAI — interleaved [g0,u0,g1,u1,...].
    /// GELU of the tanh approximation (gate) * up — split-halves [gate | up];
    /// only the native BRGEMM serves it.
    gelu_tanh_and_mul = 4
};

/**
 * @brief Optional gated activation parameters for matmul_direct.
 */
struct matmul_gated_act_params {
    matmul_gated_act_t act;

    matmul_gated_act_params() : act(matmul_gated_act_t::none) {}
};

/// @brief Is a blocked reorder allowed to overwrite the caller's weight
///        buffer in place?
///
/// @param req            Bytes the backend's reorder requires.
/// @param reorder_size   @p req rounded up to the 64-byte SIMD-overscan
///                       allowance; this is what actually gets written.
/// @param plain_size     Logical weight extent, @c K*N*sizeof(elem).
/// @param declared_cap   Bytes the caller GUARANTEES are writable at the
///                       weight pointer, or 0 when undeclared.
///
/// With @p declared_cap == 0 this is exactly the historical rule (strict
/// size equality), so no framework sees a behaviour change until it opts
/// in.
///
/// Some INT8 blocked images exceed k*n. Those stay out-of-place until
/// @p declared_cap covers the 64-byte-rounded reorder size. Images that
/// already equal k*n, including bf16, reorder in place with a zero
/// declaration.
inline bool wei_inplace_fits(size_t req, size_t reorder_size, size_t plain_size,
        size_t declared_cap) {
    // Historical rule, unchanged: the blocked layout is byte-for-byte the
    // logical weight, so the mutation cannot overrun and needs no promise
    // from the caller.  This is the bf16 case.
    if (req == plain_size && reorder_size == plain_size) { return true; }
    // Opt-in: the caller vouches for enough room for the OVERSCAN-rounded
    // size, not merely `req` — the backend may touch up to `reorder_size`.
    return declared_cap >= reorder_size;
}

/**
 * @brief Main parameter structure for LOWOHA matrix multiplication
 */
struct matmul_params {
    matmul_data_types dtypes; ///< Data types for operands
    std::vector<matmul_post_op> postop_; ///< Post-operation chain
    matmul_quantization_params_t quant_params; ///< Quantization parameters
    char mem_format_a; ///< Memory format for matrix A
    ///< Memory format for matrix B.
    ///< - 'n' (default): standard row-major weights; matmul backend
    ///<                   runs its own reorder/blocking step.
    ///< - 'r' : weights are already reordered by a prior
    ///<         @c reorder_direct() prepack call; the matmul backend skips
    ///<         its internal weight-reorder / cache-blocking step and uses
    ///<         the buffer as-is.  The PHYSICAL layout of an 'r' buffer is
    ///<         NOT implied by 'r' alone — it is described by
    ///<         @c reorder_format. Packing provenance is independent of
    ///<         @c lowoha_algo execution policy. The `any` format defaults
    ///<         A16W4 WOQ to AOCL-DLP and every other supported contract to
    ///<         native BRGEMM when its ISA is available. Explicitly
    ///<         native-packed A16W4 WOQ uses the existing native-to-AOCL
    ///<         adapter. Grouped BF16 and INT8 derive cached custom-kernel
    ///<         weights when eligible and cached AOCL-DLP otherwise. Other
    ///<         direct/BMM native refusals fail closed.
    ///<         The prepack must also have used matching K / N / ldb / dtypes
    ///<         / transposed / quantization metadata.
    char mem_format_b;
    matmul_algo_t lowoha_algo; ///< Selected algorithm
    //num_threads is int32_t to match the type used by OpenMP APIs
    int32_t num_threads; ///< Number of threads
    kernel_hints hints; ///< Optional kernel M/thread hints
    std::string plugin_op; ///< Plugin op name
    bool dynamic_quant; ///< Enable dynamic quantization of source
    pack_format packing; ///< Weight packing format for matrix B

    // ── group_matmul prepack-extras contract (read from params[0] only) ──
    //
    // Optional hint used by `group_matmul_direct` to enable ahead-of-time
    // weight prepack for an MoE-style "all-weights, some-firing" call.
    // When non-zero, the caller passes weight buffers for `total_matmul`
    // experts but only the first `active_matmul` are computed in this
    // call.  The library:
    //
    //   1. Validates the contract.  Three rules apply in opt-in mode
    //      (`active_matmul > 0`):
    //        a) `active_matmul <= total_matmul` (when `total_matmul > 0`).
    //        b) Every per-expert vector accepted by the dispatcher
    //           (`weight`, `K`, `N`, `ldb`, `transB`, `is_weights_const`,
    //           plus the input-side `alpha`, `bias`, `beta`, `ldc`,
    //           `params`, etc.) must be `>= active_matmul`.
    //        c) When `total_matmul > active_matmul` (prepack-extras
    //           tail present), the SIX weight-side metadata vectors
    //           that the prepack module iterates over
    //           (`weight`, `K`, `N`, `ldb`, `transB`,
    //           `is_weights_const`) must additionally be
    //           `>= total_matmul`.  This tighter requirement prevents
    //           silent prepack truncation — without it, an undersized
    //           `weight.size()` (etc.) would let the warmer's
    //           `bound = std::min({total_matmul, weight.size(),
    //           K.size(), ...})` clamp the warm to a shorter length,
    //           leaving tail experts un-warmed.  All other vectors
    //           still need only `>= active_matmul` (compact or padded
    //           — both are legitimate).
    //   2. Computes only the first `active_matmul` GEMMs.
    //   3. Pre-warms the inner-kernel weight cache for ALL `total_matmul`
    //      experts ahead of time, so any expert firing on a future call
    //      hits a warm cache and avoids the on-the-fly reorder spike.
    //
    // The caller fills `params[0].active_matmul` and `params[0].total_matmul`
    // exactly — the dispatcher reads them from the first entry only and
    // ignores the same fields on `params[1..N]`.  Leave both at the
    // default `0` for the legacy "every supplied weight fires" contract:
    // the library then derives `num_ops = M.size()` and requires every
    // weight-side vector to be exactly `num_ops` long.
    //
    // The eager prepack is gated by the `ZENDNNL_GRP_MATMUL_PREPACK`
    // environment variable (default ON).  See
    // `docs/operator/low_overhead_operator/lowoha_group_matmul_operator.md` for the full
    // contract and worked example.
    uint32_t
            total_matmul; ///< Total expert weight slots present in the call (>= active_matmul).
    uint32_t
            active_matmul; ///< Count of firing experts (the leading prefix of all weight-side vectors).

    // Per-call cap on weight-cache mode: 0 = disabled, 1 = out-of-place,
    // 2 = allow in-place when the process-wide setting also permits it.
    // In-place overwrites the weight buffer, so weights in read-only
    // memory (for example a read-only mmap) must pass 1.
    int32_t weight_cache_type;

    /**
   * @brief Default constructor for matmul_params
   */
    matmul_params()
        : dtypes()
        , postop_()
        , quant_params()
        , mem_format_a('n')
        , mem_format_b('n')
        , lowoha_algo(matmul_algo_t::none)
        , num_threads(0)
        , hints()
        , plugin_op("")
        , dynamic_quant(false)
        , packing()
        , total_matmul(0)
        , active_matmul(0)
        , weight_cache_type(2) {}

    /// Bytes available at each weight pointer. 0 (default) means no explicit
    /// capacity was supplied, so ZenDNN derives the raw logical extent. Set
    /// this to the real allocation to let int8 take the in-place weight-cache
    /// path, or to validate a caller-prepacked `mem_format_b == 'r'` buffer
    /// against its selected packed format; see `wei_inplace_fits` above.
    size_t wei_buffer_capacity_bytes = 0;

    /// Set when the weight handed to this call is one COLUMN TILE of a larger
    /// weight rather than the whole thing, as produced by ALGO 3's N-tile
    /// executor.
    ///
    /// The AOCL DLP gemm hints describe the team a reordered B will be
    /// consumed by: `nt_hint` records the thread count the reorder derived its
    /// panel width from, and AOCL refuses a GEMM whose team differs.  A column
    /// tile is reordered and multiplied by ONE thread while the call's
    /// `num_threads` is the whole team, so the two can never agree and the
    /// hints do not describe this call.  Backends therefore omit them for a
    /// tile, which also keeps the tile's cache key equal to the one the
    /// per-tile warm-pack builds.
    bool wei_is_column_tile = false;

    /// Physical layout when mem_format_b == 'r'. The `any` default mirrors
    /// reorder_direct: A16W4 WOQ resolves AOCL-DLP; every other supported
    /// contract resolves native when its ISA is available.
    /// Kept at the tail so format provenance does not move existing offsets.
    reorder_format_tag reorder_format {};
};

/// Source type the prepack contract stores: dynamic INT8 calls pack for their
/// quantized compute source; other calls use the source dtype as given.
inline data_type_t prepacked_effective_src_dtype(
        const matmul_params &params) noexcept {
    if (params.dynamic_quant
            && (params.dtypes.src == data_type_t::bf16
                    || params.dtypes.src == data_type_t::f32)
            && (params.dtypes.compute == data_type_t::s8
                    || params.dtypes.compute == data_type_t::u8))
        return params.dtypes.compute;
    return params.dtypes.src;
}

/// The chain of params has a sum post-op.
inline bool has_sum_post_op(const matmul_params &params) noexcept {
    for (const matmul_post_op &po : params.postop_)
        if (po.po_type == zendnnl::common::post_op_type_t::sum) return true;
    return false;
}

/// beta * C is oneDNN's sum at the head of the chain: the sum post-op of
/// params joins it when it leads the chain without a zero point.
inline bool onednn_merges_sum_into_beta(const matmul_params &params) noexcept {
    const std::vector<matmul_post_op> &chain = params.postop_;
    return !chain.empty()
            && chain[0].po_type == zendnnl::common::post_op_type_t::sum
            && chain[0].beta == 0.0f;
}

/// oneDNN applies the chain of params with beta: a sum zero point only over an
/// s8 / u8 source, and with a nonzero beta a sum post-op only when it joins
/// beta's sum, since oneDNN's optimized kernels take several sums only when
/// their scales and zero points agree.  The joined scale, beta plus the sum's,
/// must be finite, and an s32 / s8 / u8 dst of an s8 / u8 source takes no
/// joined sum: there beta * C goes into the integer sum before the source and
/// weight scales, and the sum post-op after them.
inline bool onednn_takes_sum(const matmul_params &params, float beta) noexcept {
    const data_type_t src = params.dtypes.src, dst = params.dtypes.dst;
    const bool int8_src = src == data_type_t::s8 || src == data_type_t::u8;
    bool has_sum = false;
    for (const matmul_post_op &po : params.postop_) {
        if (po.po_type != zendnnl::common::post_op_type_t::sum) { continue; }
        if (po.beta != 0.0f && !int8_src) { return false; }
        has_sum = true;
    }
    if (!has_sum || beta == 0.0f) { return true; }
    const bool int_dst = dst == data_type_t::s32 || dst == data_type_t::s8
            || dst == data_type_t::u8;
    if (int8_src && int_dst) { return false; }
    return onednn_merges_sum_into_beta(params)
            && std::isfinite(beta + params.postop_[0].alpha_or_default());
}

/**
 * @brief Returns the cache mode allowed by both process and call settings.
 *
 * Reads the process-wide weight-cache setting LIVE on every call (not a
 * one-time static cache): the grouped dispatcher may downgrade WC 2->1
 * mid-process before compute, and every other reader (prepack warmers,
 * dispatch gate, CK runtime) already observes `get_weight_cache()` live,
 * so this stays consistent with them.  `get_weight_cache()` is a relaxed
 * atomic load, negligible against the reorder/GEMM work that follows.
 */
static inline int32_t effective_weight_cache_type(int32_t weight_cache_type) {
    const int32_t env_cache_type
            = zendnnl::common::matmul_config_t::instance().get_weight_cache();
    return std::min(env_cache_type, weight_cache_type);
}

// ── Grouped-matmul weight-cache policy helpers ──────────────────────
// Single source of truth for the two predicates that previously lived
// open-coded across the prepack warmers, the prelude, the CK runtime,
// and the AOCL runtime.  Keeping them here keeps WC=0/1/2 + mixed-in-place
// gating uniform: callers ask the policy rather than re-deriving it.

/**
 * @brief True when the grouped AUTO mixed in-place mode is active.
 *
 * Mixed mode keeps the process weight-cache at 2 while letting ONLY the
 * full-weight (prompt) AOCL reorder mutate the caller's weight buffer in
 * place — bf16/f16, or int8 sym-quant once the caller declares a buffer
 * capacity; every decode layout (CK, AOCL per-tile) stays out-of-place.
 * The grouped dispatcher sets `grp_auto_mixed_inplace` when WC==2 + AUTO +
 * PREPACK + CROSS_WARM + the custom-kernel decode pack + unlimited LRU
 * capacity all hold.  The CK pack is required because it is the only decode
 * layout that survives the mutation; AOCL per-tile keys embed the N split.
 */
static inline bool is_grp_auto_mixed_inplace_active() {
    auto &cfg = zendnnl::common::matmul_config_t::instance();
    return cfg.get_weight_cache() == 2 && cfg.get_grp_auto_mixed_inplace();
}

/**
 * @brief True when a prepack warmer should populate the weight cache for
 *        the given per-call cap.
 *
 * The runtime only consults the LRU cache for WC==1 (out-of-place) and for
 * WC==2 under mixed in-place mode (decode layouts are warmed out-of-place
 * before the prompt in-place mutation).  WC==0 (disabled) and pinned WC==2
 * (no mixed flag) skip warming — the runtime either owns per-call buffers
 * or does a lazy first-call in-place pack.
 */
static inline bool should_warm_weight_cache(int32_t weight_cache_type) {
    return weight_cache_type == 1
            || (weight_cache_type == 2
                    && zendnnl::common::matmul_config_t::instance()
                               .get_grp_auto_mixed_inplace());
}

/**
 * @brief Weight-cache type a warmer should pass for the full-weight
 *        (prompt) AOCL reorder: in-place (2) only under mixed mode, else
 *        out-of-place (1).  Decode/per-tile warmers always pass 1.
 *        Callers must have already checked `should_warm_weight_cache()`.
 *
 * Serves bf16 and a capacity-declaring int8 alike.  Whether the declared
 * capacity is actually sufficient is NOT decided here — `wei_inplace_fits`
 * owns that, from each backend's own size query.  This is only the WC
 * question, and it is the single place a warmer honours it: an explicit
 * `ZENDNNL_MATMUL_WEIGHT_CACHE=1` must keep the caller's weights RAW no
 * matter what capacity was declared.
 */
static inline int32_t warm_wct_for_full_weight(int32_t weight_cache_type) {
    return (weight_cache_type == 2
                   && zendnnl::common::matmul_config_t::instance()
                              .get_grp_auto_mixed_inplace())
            ? 2
            : 1;
}

// Call-scoped authorization for the grouped AUTO mutation registry. The
// process-wide mixed flag is intentionally sticky to protect calls holding an
// older WC=2 snapshot, so it cannot distinguish a grouped reorder from an
// unrelated scalar/BMM reorder. Group dispatch scopes this TLS flag around
// preparation and execution; scalar paths leave it false.
//
// The flag is thread_local and defined in the library: a Windows binary that
// links the DLL cannot import thread_local data, so code outside the library,
// such as the tests, must reach it through these functions.
ZENDNNL_API bool is_grp_auto_mutation_tracking_active();
ZENDNNL_API void set_grp_auto_mutation_tracking(bool enable);

class scoped_grp_auto_mutation_tracking {
public:
    explicit scoped_grp_auto_mutation_tracking(bool enable = false)
        : previous_(is_grp_auto_mutation_tracking_active()) {
        set_grp_auto_mutation_tracking(enable);
    }
    ~scoped_grp_auto_mutation_tracking() {
        set_grp_auto_mutation_tracking(previous_);
    }
    void set(bool enable) { set_grp_auto_mutation_tracking(enable); }

    scoped_grp_auto_mutation_tracking(const scoped_grp_auto_mutation_tracking &)
            = delete;
    scoped_grp_auto_mutation_tracking &operator=(
            const scoped_grp_auto_mutation_tracking &)
            = delete;

private:
    bool previous_;
};

/// The backends whose reorder at weight cache mode 2 rewrites a caller's
/// weight buffer in place.
enum class weight_rewriter : uint8_t { aocl = 1, onednn = 2 };

/// Weight buffers a backend's reorder at weight cache mode 2 rewrote in place,
/// whichever call ran it, each with the backends that did, until that
/// backend's matmul weight cache is cleared.  It only reports: unlike AOCL's
/// registry for grouped AUTO calls, it refuses nothing.  Packers that read
/// the caller's raw weights check it.
struct rewritten_weights_t {
    /// A raw reader holds this shared across its read; an in-place backend
    /// holds it exclusively from before its write through its image record.
    std::shared_mutex rewrite_mutex;
    std::mutex mutex;
    std::unordered_map<const void *, uint8_t> buffers;
    std::atomic<size_t> count {0};
};

/// Defined in the library, so that a Windows binary that links the DLL, such
/// as the tests, records into and reads the library's registry.
ZENDNNL_API rewritten_weights_t &rewritten_weights();

inline void record_weights_rewritten_in_place(
        const void *weights, const weight_rewriter by) {
    if (weights == nullptr) return;
    rewritten_weights_t &r = rewritten_weights();
    std::lock_guard<std::mutex> lock(r.mutex);
    uint8_t &entry = r.buffers[weights];
    if (entry == 0) r.count.fetch_add(1, std::memory_order_release);
    entry |= static_cast<uint8_t>(by);
}

inline bool weights_rewritten_in_place(const void *weights) {
    if (weights == nullptr) return false;
    rewritten_weights_t &r = rewritten_weights();
    std::lock_guard<std::mutex> lock(r.mutex);
    return r.buffers.count(weights) != 0;
}

inline bool any_weights_rewritten_in_place() {
    return rewritten_weights().count.load(std::memory_order_acquire) != 0;
}

/// Keeps every backend's in-place rewrite out while a raw-weight reader uses
/// its buffer.  Readers run together; the first pack of a mode-2 backend is
/// the only writer.
class weight_raw_read_guard final {
public:
    explicit weight_raw_read_guard(bool hold = true)
        : lock_(rewritten_weights().rewrite_mutex, std::defer_lock) {
        if (hold) lock_.lock();
    }
    void release() {
        if (lock_.owns_lock()) lock_.unlock();
    }

private:
    std::shared_lock<std::shared_mutex> lock_;
};

/// Held by an AOCL, oneDNN or custom-kernel in-place rewrite until its image
/// record is visible, so a raw reader sees either all raw bytes or the record.
class weight_rewrite_guard final {
public:
    explicit weight_rewrite_guard(bool hold = true)
        : lock_(rewritten_weights().rewrite_mutex, std::defer_lock) {
        if (hold) lock_.lock();
    }

private:
    std::unique_lock<std::shared_mutex> lock_;
};

/// With `by`'s weight cache, its records: a later allocation may reuse an
/// address.  The other backends' stay, as their caches do.
inline void forget_weights_rewritten_in_place(const weight_rewriter by) {
    rewritten_weights_t &r = rewritten_weights();
    std::lock_guard<std::mutex> lock(r.mutex);
    for (auto it = r.buffers.begin(); it != r.buffers.end();) {
        it->second &= static_cast<uint8_t>(~static_cast<uint8_t>(by));
        it = it->second == 0 ? r.buffers.erase(it) : std::next(it);
    }
    r.count.store(r.buffers.size(), std::memory_order_release);
}

} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // _LOWOHA_COMMON_HPP
