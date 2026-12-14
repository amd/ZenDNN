/********************************************************************************
# * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# *
# * Licensed under the Apache License, Version 2.0 (the "License");
# * you may not use this file except in compliance with the License.
# *******************************************************************************/

// Dynamic-INT8 flash-attention path.  Q/K are quantized per token and V per
// channel, the softmax tile is quantized to U8, and the QK / PV matmuls run
// on the INT8 custom kernel.  K and V are quantized while they are packed,
// once per call, and each work item quantizes its own Q tile.  The FP32 /
// BF16 / FP16 path lives in lowoha_sdpa_flash_cpu.cpp; helpers common to both
// are in lowoha_sdpa_flash_cpu_common.hpp.

#include "lowoha_sdpa_flash_cpu_common.hpp"

#include "common/config_params.hpp"
#include "common/logging.hpp"
#include "common/zendnnl_compat.hpp"
#include "common/zendnnl_global.hpp"
#include "lowoha_operators/common/omp_thread_control.hpp"

#include <cstdlib>
#include <cstring>

#include <omp.h>

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpsabi"
#endif

namespace zendnnl {
namespace lowoha {
namespace sdpa {

// Per (batch, K/V head): the K^T blocks, their 128 x column sums and key
// scales, the V blocks, the per-block V column maxima and the V scales. Per
// thread: the staging rows, the FP32 tiles (scores, row max, row sum, O), the
// U8 tiles (P, Q), the Q scales and the BF16 P tile of a BF16 P*V.
struct int8_scratch_buffers {
    std::vector<int8_t> kt;
    std::vector<int32_t> k_comp;
    std::vector<float> k_scales;
    std::vector<int8_t> v;
    std::vector<float> v_absmax;
    std::vector<float> v_scales;
    std::vector<int8_t> stage;
    std::vector<float> f32;
    std::vector<uint8_t> u8;
    std::vector<float> q_scales;
    std::vector<zendnnl::common::bfloat16_t> p_bf16;

    void release() {
        std::vector<int8_t>().swap(kt);
        std::vector<int32_t>().swap(k_comp);
        std::vector<float>().swap(k_scales);
        std::vector<int8_t>().swap(v);
        std::vector<float>().swap(v_absmax);
        std::vector<float>().swap(v_scales);
        std::vector<int8_t>().swap(stage);
        std::vector<float>().swap(f32);
        std::vector<uint8_t>().swap(u8);
        std::vector<float>().swap(q_scales);
        std::vector<zendnnl::common::bfloat16_t>().swap(p_bf16);
    }
};

static thread_local int8_scratch_buffers g_int8_flash_scratch;

namespace {

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC target("avx512f,avx512bw,avx512vl,fma")
#pragma GCC optimize("no-tree-vectorize")
#endif

// a * b for non-negative counts; throws when the product does not fit int64_t.
int64_t checked_mul(int64_t a, int64_t b) {
    size_t product = 0;
    SDPA_SA_CHECK(!zendnnl_mul_overflow(static_cast<size_t>(a),
                          static_cast<size_t>(b), &product)
                    && product <= static_cast<size_t>(
                               std::numeric_limits<int64_t>::max()),
            "INT8 flash SDPA sizes overflow");
    return static_cast<int64_t>(product);
}

// K is quantized per token and V per channel while they are packed, once per
// (batch, K/V head, 32-key block), so every Q tile and every query head of a
// GQA group reads the same packed blocks; each work item quantizes its own Q
// tile. QkInt8 selects the INT8 QK matmul; when false QK stays on the BF16
// GEMM and the attention factor rides in its alpha. PvInt8 selects the
// U8 x S8 PV matmul; when false PV stays on the BF16 GEMM.
template <typename SimdTag, typename mask_t, int64_t q_split_size,
        int64_t kv_split_size, bool QkInt8, bool PvInt8>
status_t cpu_flash_attention_int8_dq(const sdpa_flash_cpu_tensor_view &output,
        const sdpa_flash_cpu_tensor_view &query_bh,
        const sdpa_flash_cpu_tensor_view &key_bh,
        const sdpa_flash_cpu_tensor_view &value_bh, double dropout_p,
        bool is_causal, bool sliding_window, int64_t sliding_window_size,
        std::optional<sdpa_flash_cpu_mask_view> attn_mask,
        std::optional<double> scale, int num_threads_hint) {
    constexpr int64_t kNR = 32;
    constexpr accum_t neg_inf = -std::numeric_limits<accum_t>::infinity();
    SDPA_SA_CHECK(!dropout_p, "dropout must be 0");

    TransposedBHSD query = transpose_bh_sd(query_bh);
    TransposedBHSD key = transpose_bh_sd(key_bh);
    TransposedBHSD value = transpose_bh_sd(value_bh);
    TransposedBHSD out = transpose_bh_sd(output);

    SDPA_SA_CHECK(query.size_d == value.size_d && key.size_d == value.size_d,
            "Q/K/V head dim mismatch");

    const int64_t batchSize = query.size_b;
    const int64_t qSize = query.size_m;
    const int64_t kvSize = value.size_m;
    const int64_t num_head = query.size_h;
    const int64_t kv_num_head = key.size_h;
    const int64_t headSize = query.size_d;
    SDPA_SA_CHECK(kv_num_head > 0, "K/V head count must be > 0");
    SDPA_SA_CHECK(key.size_h == value.size_h, "K/V head count mismatch");
    SDPA_SA_CHECK(key.size_m == value.size_m, "K/V seq len mismatch");
    SDPA_SA_CHECK(num_head % kv_num_head == 0,
            "Q heads must be divisible by K/V heads");
    const int64_t repeat_factor = num_head / kv_num_head;
    const accum_t scaling_factor = calculate_scale_value(scale, headSize);

    // Sliding-window band: query i attends only to keys in
    // [i - win_left, i + win_right]. Disabled by default; when combined with
    // is_causal the band keeps only its left half (j <= i).
    const bool use_window = sliding_window && sliding_window_size > 0;
    const int64_t win_left = use_window ? sliding_window_size - 1 : 0;
    const int64_t win_right
            = (use_window && !is_causal) ? sliding_window_size - 1 : 0;

    NormalizedMask nmask {};
    const void *mask_data_void = nullptr;
    const bool has_attn_mask = attn_mask.has_value()
            && attn_mask->data != nullptr
            && (attn_mask->ndim == 2 || attn_mask->ndim == 4)
            && (attn_mask->ndim == 2
                            ? (attn_mask->sizes[0] * attn_mask->sizes[1] > 0)
                            : (attn_mask->sizes[0] * attn_mask->sizes[1]
                                              * attn_mask->sizes[2]
                                              * attn_mask->sizes[3]
                                      > 0));
    if (has_attn_mask) {
        nmask = normalize_mask(*attn_mask, batchSize, num_head, qSize, kvSize);
        mask_data_void = nmask.data;
    }

    const int64_t qStrideB = query.stride_b;
    const int64_t qStrideM = query.stride_m;
    const int64_t qStrideH = query.stride_h;
    const int64_t kStrideB = key.stride_b;
    const int64_t kStrideN = key.stride_m;
    const int64_t kStrideH = key.stride_h;
    const int64_t vStrideB = value.stride_b;
    const int64_t vStrideN = value.stride_m;
    const int64_t vStrideH = value.stride_h;
    const int64_t oStrideB = out.stride_b;
    const int64_t oStrideM = out.stride_m;
    const int64_t oStrideH = out.stride_h;
    const int64_t mStrideB = has_attn_mask ? nmask.m_stride_b : 0;
    const int64_t mStrideH = has_attn_mask ? nmask.m_stride_h : 0;
    const int64_t mStrideM = has_attn_mask ? nmask.m_stride_m : 0;

    // Nothing upstream bounds the batch or head count (the validator checks
    // strides, not buffer sizes), so the extents are bounded here and every
    // count and scratch size below is a checked product.
    SDPA_SA_CHECK(qSize <= std::numeric_limits<int>::max()
                    && kvSize <= std::numeric_limits<int>::max()
                    && headSize <= std::numeric_limits<int>::max(),
            "INT8 flash SDPA dimensions exceed INT_MAX");
    // The Q-tile fit below counts up to batch * heads * q_len tasks.
    checked_mul(checked_mul(batchSize, num_head), qSize);

    const int num_thread
            = (num_threads_hint > 0) ? num_threads_hint : omp_get_max_threads();
    // Larger Q tiles only widen the KV band a windowed tile has to visit, so
    // keep the dispatch's tile size for sliding-window calls.
    const int64_t preferred_q_split = std::min<int64_t>(
            (batchSize > 4 && !use_window) ? 512 : q_split_size, qSize);
    const int64_t qSplitSize = balanced_q_split_size(
            preferred_q_split, num_thread, [&](int64_t split) {
        return batchSize * num_head * ((qSize + split - 1) / split);
    });
    const int64_t kvSplitSize = std::min<int64_t>(kv_split_size, kvSize);
    const int64_t qSlice = (qSize - 1) / qSplitSize + 1;

    const auto *q_data = static_cast<const bfloat16_t *>(query.base);
    const auto *k_data = static_cast<const bfloat16_t *>(key.base);
    const auto *v_data = static_cast<const bfloat16_t *>(value.base);
    const auto *mask_data = static_cast<const mask_t *>(mask_data_void);
    auto *out_data = static_cast<bfloat16_t *>(const_cast<void *>(out.base));

    const int64_t kv_heads = checked_mul(batchSize, kv_num_head);
    const int64_t nblk = (kvSize + kNR - 1) / kNR;
    const int64_t pack_jobs = checked_mul(kv_heads, nblk);
    const int64_t kt_bytes = QkInt8
            ? static_cast<int64_t>(ck::int8::kt_block_bytes(headSize))
            : 0;
    const int64_t v_col_bytes = PvInt8
            ? static_cast<int64_t>(ck::int8::v_block_bytes(kvSize))
            : 0;
    const int64_t v_head_bytes
            = checked_mul((headSize + kNR - 1) / kNR, v_col_bytes);
    // A windowed GEMM starts on the block holding its first key, up to
    // kNR - 1 keys before it.
    const int64_t ld_max = kvSplitSize + kNR;
    const int64_t f32_per_thread
            = qSplitSize * ld_max + 2 * qSplitSize + qSplitSize * headSize;
    const int64_t p_u8_per_thread = PvInt8 ? qSplitSize * ld_max : 0;
    const int64_t u8_per_thread
            = p_u8_per_thread + (QkInt8 ? qSplitSize * headSize : 0);

    auto &sc = g_int8_flash_scratch;
    if constexpr (QkInt8) {
        ensure_scratch_size(
                sc.kt, static_cast<size_t>(checked_mul(pack_jobs, kt_bytes)));
        ensure_scratch_size(
                sc.k_comp, static_cast<size_t>(checked_mul(pack_jobs, kNR)));
        ensure_scratch_size(
                sc.k_scales, static_cast<size_t>(checked_mul(pack_jobs, kNR)));
        ensure_scratch_size(sc.q_scales,
                static_cast<size_t>(checked_mul(num_thread, qSplitSize)));
    }
    if constexpr (PvInt8) {
        ensure_scratch_size(
                sc.v, static_cast<size_t>(checked_mul(kv_heads, v_head_bytes)));
        ensure_scratch_size(sc.v_absmax,
                static_cast<size_t>(checked_mul(pack_jobs, headSize)));
        ensure_scratch_size(sc.v_scales,
                static_cast<size_t>(checked_mul(kv_heads, headSize)));
    } else {
        ensure_scratch_size(sc.p_bf16,
                static_cast<size_t>(checked_mul(
                        checked_mul(num_thread, qSplitSize), kvSplitSize)));
    }
    ensure_scratch_size(sc.stage,
            static_cast<size_t>(
                    checked_mul(checked_mul(num_thread, kNR), headSize)));
    ensure_scratch_size(sc.f32,
            static_cast<size_t>(checked_mul(num_thread, f32_per_thread)));
    ensure_scratch_size(
            sc.u8, static_cast<size_t>(checked_mul(num_thread, u8_per_thread)));
    int8_t *const kt = sc.kt.data();
    int32_t *const k_comp = sc.k_comp.data();
    float *const k_scales = sc.k_scales.data();
    int8_t *const v_packed = sc.v.data();
    float *const v_absmax = sc.v_absmax.data();
    float *const v_scales = sc.v_scales.data();
    int8_t *const stage_base = sc.stage.data();
    accum_t *const f32_base = sc.f32.data();
    uint8_t *const u8_base = sc.u8.data();
    float *const q_scales_base = sc.q_scales.data();
    bfloat16_t *const p_bf16_base = sc.p_bf16.data();

    scoped_active_levels active_levels_guard(1);

    constexpr float probability_scale = 1.0f / 255.0f;
    const int64_t work_items
            = checked_mul(checked_mul(batchSize, num_head), qSlice);
#pragma omp parallel num_threads(num_thread)
    {
        const int tid = omp_get_thread_num();
        int8_t *const stage
                = stage_base + static_cast<size_t>(tid) * kNR * headSize;

        // K per token while packing; the column maxima of each V block.
#pragma omp for schedule(static)
        for (int64_t job = 0; job < pack_jobs; ++job) {
            const int64_t hh = job / nblk;
            const int64_t k0 = job % nblk * kNR;
            const int64_t b = hh / kv_num_head, h = hh % kv_num_head;
            const int64_t nk = std::min(kNR, kvSize - k0);
            if constexpr (QkInt8) {
                ck::int8::quant_pack_kt(headSize, nk,
                        k_data + b * kStrideB + h * kStrideH + k0 * kStrideN,
                        kStrideN, stage, kt + job * kt_bytes,
                        k_comp + job * kNR, k_scales + job * kNR);
            }
            if constexpr (PvInt8) {
                float *absmax = v_absmax + job * headSize;
                std::fill_n(absmax, headSize, 0.f);
                ck::int8::column_absmax(
                        v_data + b * vStrideB + h * vStrideH + k0 * vStrideN,
                        vStrideN, nk, headSize, absmax);
            }
        }

        if constexpr (PvInt8) {
            // V scales per channel over all keys of a head.
#pragma omp for schedule(static)
            for (int64_t hh = 0; hh < kv_heads; ++hh) {
                float *absmax = v_absmax + hh * nblk * headSize;
                for (int64_t blk = 1; blk < nblk; ++blk) {
                    const float *part = absmax + blk * headSize;
                    for (int64_t c = 0; c < headSize; ++c)
                        absmax[c] = std::max(absmax[c], part[c]);
                }
                ck::int8::channel_scales(
                        absmax, headSize, v_scales + hh * headSize);
            }

            // V per channel while packing.
#pragma omp for schedule(static)
            for (int64_t job = 0; job < pack_jobs; ++job) {
                const int64_t hh = job / nblk;
                const int64_t k0 = job % nblk * kNR;
                const int64_t b = hh / kv_num_head, h = hh % kv_num_head;
                const int64_t nk = std::min(kNR, kvSize - k0);
                ck::int8::quant_pack_v(nk, headSize,
                        v_data + b * vStrideB + h * vStrideH + k0 * vStrideN,
                        vStrideN, v_scales + hh * headSize, stage,
                        v_packed + hh * v_head_bytes + k0 / 4 * 4 * kNR,
                        v_col_bytes);
            }
        }

#pragma omp for schedule(static)
        for (int64_t z = 0; z < work_items; ++z) {
            int64_t i = 0, j = 0, k = 0;
            sdpa_data_index_init(z, i, batchSize, j, num_head, k, qSlice);
            accum_t *qk_data
                    = f32_base + static_cast<size_t>(tid) * f32_per_thread;
            accum_t *qk_max_data = qk_data + qSplitSize * ld_max;
            accum_t *qk_sum_data = qk_max_data + qSplitSize;
            accum_t *dst_data = qk_sum_data + qSplitSize;
            uint8_t *p_tile
                    = u8_base + static_cast<size_t>(tid) * u8_per_thread;
            uint8_t *q_tile = p_tile + p_u8_per_thread;
            float *q_tile_scales = QkInt8
                    ? q_scales_base + static_cast<size_t>(tid) * qSplitSize
                    : nullptr;
            bfloat16_t *p_bf16_tile = PvInt8 ? nullptr
                                             : p_bf16_base
                            + static_cast<size_t>(tid) * qSplitSize
                                    * kvSplitSize;

            const int64_t m = k * qSplitSize;
            const int64_t qBlockSize = std::min(qSplitSize, qSize - m);
            const int64_t kv_j = j / repeat_factor;
            fill_stub_f32<SimdTag>(qk_max_data, neg_inf, qBlockSize);
            fill_stub_f32<SimdTag>(
                    qk_sum_data, static_cast<accum_t>(0), qBlockSize);
            int64_t num_keys
                    = is_causal ? std::min(m + qBlockSize, kvSize) : kvSize;
            // Skipping the kv tiles outside the band is what keeps sliding
            // window O(S*W) instead of O(S^2); n_start is snapped down to a
            // tile boundary.
            int64_t n_start = 0;
            if (use_window) {
                num_keys = std::min(kvSize, m + qBlockSize + win_right);
                n_start = std::max<int64_t>(0, m - win_left) / kvSplitSize
                        * kvSplitSize;
            }

            const bfloat16_t *q_rows
                    = q_data + i * qStrideB + j * qStrideH + m * qStrideM;
            if constexpr (QkInt8) {
                // The Q tile per token, the attention factor folded into its
                // scales.
                for (int64_t row = 0; row < qBlockSize; ++row) {
                    q_tile_scales[row]
                            = ck::int8::quantize_row(q_rows + row * qStrideM,
                                      headSize, true, q_tile + row * headSize)
                            * scaling_factor;
                }
            }

            const int64_t hh = i * kv_num_head + kv_j;
            const int8_t *kt_head
                    = QkInt8 ? kt + hh * nblk * kt_bytes : nullptr;
            const int32_t *comp_head
                    = QkInt8 ? k_comp + hh * nblk * kNR : nullptr;
            const float *ks_head
                    = QkInt8 ? k_scales + hh * nblk * kNR : nullptr;
            const bfloat16_t *k_bf16_head
                    = k_data + i * kStrideB + kv_j * kStrideH;
            const int8_t *v_head
                    = PvInt8 ? v_packed + hh * v_head_bytes : nullptr;
            const float *vs_head = PvInt8 ? v_scales + hh * headSize : nullptr;
            const bfloat16_t *v_bf16_head
                    = v_data + i * vStrideB + kv_j * vStrideH;

            bool have_kv = false;
            for (int64_t n = n_start; n < num_keys; n += kvSplitSize) {
                int64_t kvBlockSize = std::min(kvSplitSize, kvSize - n);
                int64_t n_gemm = n;
                // Whole-tile skip still misses S=1024 / W=257: every Q tile
                // overlaps both 512-wide KV tiles. Shrink the GEMM to the
                // union of this Q block's band inside the tile (prefix or
                // suffix). Per-row tails stay -inf-filled below.
                if (use_window) {
                    const int64_t band_lo = std::max(n, m - win_left);
                    const int64_t band_hi = std::min(
                            n + kvBlockSize, m + qBlockSize + win_right);
                    if (band_lo >= band_hi) { continue; }
                    n_gemm = band_lo;
                    kvBlockSize = band_hi - band_lo;
                }
                // The packed GEMMs start on the block holding n_gemm, `lead`
                // keys before it; the softmax keeps to the kvBlockSize keys
                // from n_gemm.
                const int64_t a0 = n_gemm / kNR * kNR;
                const int64_t lead = n_gemm - a0;
                const int64_t ld = lead + kvBlockSize;
                accum_t *qk_view = qk_data + lead;
                if constexpr (QkInt8) {
                    ck::int8::qk_packed(qBlockSize, ld, headSize, q_tile,
                            headSize, kt_head + a0 / kNR * kt_bytes, kt_bytes,
                            comp_head + a0, q_tile_scales, ks_head + a0,
                            qk_data, ld);
                } else {
                    // No Q scale to carry the attention factor, so fold it
                    // into the GEMM alpha; everything downstream then matches
                    // the INT8-QK path, which pre-scales the Q scales.
                    zendnn_gemm<bfloat16_t>(qBlockSize, kvBlockSize, headSize,
                            scaling_factor, q_rows, qStrideM,
                            k_bf16_head + n_gemm * kStrideN, kStrideN, 0.0f,
                            qk_view, ld, false, true);
                }

                // The window fill below already enforces the causal right
                // edge (win_right == 0 when is_causal), so the two never both
                // run.
                if (use_window) {
                    for (int64_t row = 0; row < qBlockSize; ++row) {
                        const int64_t lo = std::max<int64_t>(
                                0, m + row - win_left - n_gemm);
                        const int64_t hi = std::min(
                                kvBlockSize - 1, m + row + win_right - n_gemm);
                        accum_t *row_ptr = qk_view + row * ld;
                        if (hi < lo) {
                            fill_stub_f32<SimdTag>(
                                    row_ptr, neg_inf, kvBlockSize);
                            continue;
                        }
                        if (lo > 0) {
                            fill_stub_f32<SimdTag>(row_ptr, neg_inf, lo);
                        }
                        if (hi + 1 < kvBlockSize) {
                            fill_stub_f32<SimdTag>(row_ptr + hi + 1, neg_inf,
                                    kvBlockSize - hi - 1);
                        }
                    }
                } else if (is_causal && n + kvBlockSize > m + 1) {
                    // Every KV tile that reaches past key m holds keys after
                    // some row's diagonal; a query tile that straddles a KV
                    // tile boundary needs this in more than its last KV tile.
                    for (int64_t row = 0; row < qBlockSize; ++row) {
                        const int64_t last_col = m + row - n;
                        accum_t *row_ptr = qk_view + row * ld;
                        if (last_col < 0) {
                            fill_stub_f32<SimdTag>(
                                    row_ptr, neg_inf, kvBlockSize);
                        } else if (last_col + 1 < kvBlockSize) {
                            fill_stub_f32<SimdTag>(row_ptr + last_col + 1,
                                    neg_inf, kvBlockSize - last_col - 1);
                        }
                    }
                }

                if (has_attn_mask) {
                    for (int64_t row = 0; row < qBlockSize; ++row) {
                        scale_attn_mask_fusion<SimdTag>(qk_view + row * ld,
                                mask_data + i * mStrideB + j * mStrideH
                                        + (m + row) * mStrideM + n_gemm,
                                static_cast<int>(kvBlockSize),
                                qk_view + row * ld, accum_t(1));
                    }
                }

                accum_t tmp_max = 0, tmp_sum = 0, exp_tmp = 0;
                for (int64_t row = 0; row < qBlockSize; ++row) {
                    // The attention factor is already in the scores, so only
                    // the maximum reduction remains.
                    accum_t *qk_row = qk_view + row * ld;
                    tmp_max = row_max<SimdTag>(qk_row, kvBlockSize);
                    tmp_max = std::max(qk_max_data[row], tmp_max);
                    uint8_t *p_row = PvInt8 ? p_tile + row * ld : nullptr;
                    if constexpr (PvInt8) {
                        if (lead > 0) {
                            std::memset(p_row, 0, static_cast<size_t>(lead));
                        }
                    }
                    if (tmp_max == neg_inf) {
                        if constexpr (PvInt8) {
                            std::memset(p_row + lead, 0,
                                    static_cast<size_t>(kvBlockSize));
                        } else {
                            std::fill_n(qk_row, kvBlockSize, accum_t(0));
                        }
                        continue;
                    }
                    tmp_sum = tmp_max;
                    if constexpr (PvInt8) {
                        exp_reduce_sum_fusion_to_u8<SimdTag>(qk_row,
                                static_cast<int>(kvBlockSize), p_row + lead,
                                tmp_sum);
                    } else {
                        exp_reduce_sum_fusion<SimdTag>(qk_row,
                                static_cast<int>(kvBlockSize), qk_row, tmp_sum);
                    }
                    exp_tmp = std::exp(qk_max_data[row] - tmp_max);
                    qk_sum_data[row] = tmp_sum + exp_tmp * qk_sum_data[row];
                    qk_max_data[row] = tmp_max;
                    if (have_kv) {
                        scale_dst_row<SimdTag>(
                                dst_data + row * headSize, headSize, exp_tmp);
                    }
                }

                if constexpr (PvInt8) {
                    ck::int8::pv_packed(qBlockSize, headSize, ld, p_tile, ld,
                            v_head + a0 / 4 * 4 * kNR, v_col_bytes,
                            probability_scale, vs_head, dst_data, headSize,
                            have_kv);
                } else {
                    // QK-only mode keeps probability×V on the BF16 path.
                    for (int64_t row = 0; row < qBlockSize; ++row) {
                        vec_f32_scaled_bf16_store<SimdTag>(
                                p_bf16_tile + row * kvBlockSize,
                                qk_view + row * ld, kvBlockSize, accum_t(1));
                    }
                    zendnn_gemm<bfloat16_t>(qBlockSize, headSize, kvBlockSize,
                            1.0f, p_bf16_tile, kvBlockSize,
                            v_bf16_head + n_gemm * vStrideN, vStrideN,
                            have_kv ? 1.0f : 0.0f, dst_data, headSize, false,
                            false);
                }
                have_kv = true;
            }

            // A q block whose window lies entirely outside [0, kvSize) runs
            // no kv tile at all, so the P*V GEMM never initialised the
            // accumulator.
            if (!have_kv) {
                fill_stub_f32<SimdTag>(dst_data, static_cast<accum_t>(0),
                        qBlockSize * headSize);
            }
            for (int64_t row = 0; row < qBlockSize; ++row) {
                if (qk_max_data[row] == neg_inf) { qk_max_data[row] = 0; }
                if (qk_sum_data[row] == 0) { qk_sum_data[row] = 1; }
                const accum_t sum_reciprocal = 1 / qk_sum_data[row];
                write_scaled_output_row<SimdTag, bfloat16_t>(out_data
                                + i * oStrideB + j * oStrideH + m * oStrideM
                                + row * oStrideM,
                        out.stride_d, dst_data + row * headSize, headSize,
                        sum_reciprocal);
            }
        }
    }
    return status_t::success;
}

// Selects the q/kv tile split for the resolved <QkInt8, PvInt8> mode.
template <typename SimdTag, typename attention_mask, bool QkInt8, bool PvInt8>
status_t flash_attention_int8_kernel_dispatch(
        const sdpa_flash_cpu_tensor_view &output,
        const sdpa_flash_cpu_tensor_view &query,
        const sdpa_flash_cpu_tensor_view &key,
        const sdpa_flash_cpu_tensor_view &value, double dropout_p,
        bool is_causal, bool sliding_window, int64_t sliding_window_size,
        std::optional<sdpa_flash_cpu_mask_view> attn_mask,
        std::optional<double> scale, int num_threads) {
    const int64_t q_seq_len = query.size_s;
    // With a sliding window each Q tile visits only the union of its rows' KV
    // bands, ~(q_tile + 2 * (W - 1)) keys, so 256-row tiles do noticeably more
    // masked work than 64-row ones and leave few tiles per head for threads.
    const bool windowed = sliding_window && sliding_window_size > 0;
    if (q_seq_len >= 768 && !windowed) {
        return cpu_flash_attention_int8_dq<SimdTag, attention_mask, 256, 512,
                QkInt8, PvInt8>(output, query, key, value, dropout_p, is_causal,
                sliding_window, sliding_window_size, attn_mask, scale,
                num_threads);
    }
    if (q_seq_len >= 192) {
        return cpu_flash_attention_int8_dq<SimdTag, attention_mask, 64, 512,
                QkInt8, PvInt8>(output, query, key, value, dropout_p, is_causal,
                sliding_window, sliding_window_size, attn_mask, scale,
                num_threads);
    }
    return cpu_flash_attention_int8_dq<SimdTag, attention_mask, 32, 512, QkInt8,
            PvInt8>(output, query, key, value, dropout_p, is_causal,
            sliding_window, sliding_window_size, attn_mask, scale, num_threads);
}

// Turns the two runtime mode flags into one of the three INT8 template
// instantiations.  (false, false) never reaches here -- the caller routes it
// to the FP path.
template <typename SimdTag, typename attention_mask>
status_t flash_attention_int8_mode_dispatch(
        const sdpa_flash_cpu_tensor_view &output,
        const sdpa_flash_cpu_tensor_view &query,
        const sdpa_flash_cpu_tensor_view &key,
        const sdpa_flash_cpu_tensor_view &value, double dropout_p,
        bool is_causal, bool sliding_window, int64_t sliding_window_size,
        std::optional<sdpa_flash_cpu_mask_view> attn_mask,
        std::optional<double> scale, bool is_qk_quant, bool is_pv_quant,
        int num_threads) {
    if (is_qk_quant && is_pv_quant) {
        return flash_attention_int8_kernel_dispatch<SimdTag, attention_mask,
                true, true>(output, query, key, value, dropout_p, is_causal,
                sliding_window, sliding_window_size, attn_mask, scale,
                num_threads);
    }
    if (is_qk_quant) {
        return flash_attention_int8_kernel_dispatch<SimdTag, attention_mask,
                true, false>(output, query, key, value, dropout_p, is_causal,
                sliding_window, sliding_window_size, attn_mask, scale,
                num_threads);
    }
    return flash_attention_int8_kernel_dispatch<SimdTag, attention_mask, false,
            true>(output, query, key, value, dropout_p, is_causal,
            sliding_window, sliding_window_size, attn_mask, scale, num_threads);
}

} // namespace

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

void sdpa_flash_cpu_free_int8_scratch() {
    g_int8_flash_scratch.release();
}

status_t sdpa_flash_cpu_run_int8(const sdpa_flash_cpu_tensor_view &output,
        const sdpa_flash_cpu_tensor_view &query,
        const sdpa_flash_cpu_tensor_view &key,
        const sdpa_flash_cpu_tensor_view &value, double dropout_p,
        bool is_causal, bool sliding_window, int64_t sliding_window_size,
        std::optional<sdpa_flash_cpu_mask_view> attn_mask,
        std::optional<double> scale, data_type_t qkv_dt, data_type_t mask_dtype,
        bool is_qk_quant, bool is_pv_quant, bool use_avx512, int num_threads) {
    if (qkv_dt != data_type_t::bf16) {
        log_error("sdpa_flash_cpu: dynamic INT8 path requires BF16 Q/K/V");
        return status_t::unimplemented;
    }
    if (!is_qk_quant && !is_pv_quant) {
        log_error("sdpa_flash_cpu: INT8 path needs is_qk_quant or is_pv_quant");
        return status_t::failure;
    }

    // No-mask and f32-mask share the mask_t = float instantiation;
    // attn_mask is already std::nullopt when no mask is present.
    auto run = [&](auto simd_tag) -> status_t {
        using Tag = decltype(simd_tag);
        if (!attn_mask.has_value() || mask_dtype == data_type_t::f32) {
            return flash_attention_int8_mode_dispatch<Tag, float>(output, query,
                    key, value, dropout_p, is_causal, sliding_window,
                    sliding_window_size, attn_mask, scale, is_qk_quant,
                    is_pv_quant, num_threads);
        }
        return flash_attention_int8_mode_dispatch<Tag, bfloat16_t>(output,
                query, key, value, dropout_p, is_causal, sliding_window,
                sliding_window_size, attn_mask, scale, is_qk_quant, is_pv_quant,
                num_threads);
    };

    return use_avx512 ? run(simd::avx512_tag {}) : run(simd::scalar_tag {});
}

} // namespace sdpa
} // namespace lowoha
} // namespace zendnnl

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
