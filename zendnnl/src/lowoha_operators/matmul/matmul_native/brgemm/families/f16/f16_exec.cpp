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

#include "lowoha_operators/matmul/matmul_native/brgemm/families/f16/f16_exec.hpp"

#include <algorithm>
#include <array>
#include <mutex>
#include <utility>

#include <immintrin.h>

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

namespace {

/// The lanes below lanes (0 .. 16) of a 16-lane mask.
inline __mmask16 f16_lanes(int lanes) {
    return lanes >= 16 ? static_cast<__mmask16>(0xFFFF)
                       : static_cast<__mmask16>((1u << lanes) - 1u);
}

/// Elements below which the calling thread widens an f16 source alone: it
/// takes less time than opening the team.
constexpr int64_t kF16WidenParMin = int64_t {1} << 18;

} // namespace

ZENDNNL_TARGET("avx512f,avx512bw,avx512vl")
void native_widen_f16_block(const uint16_t *src, int lda, bool trans, int M,
        int K, float *dst, int ld, int rows, int side, int b) {
    // The block, and a transposed source's step of 16 lanes, end at their
    // start plus what is left: the start plus rows or 16 may pass the int
    // bound.
    const int m0 = b * rows;
    const int m_end = m0 + std::min(rows, M - m0);
    if (!trans) {
        for (int m = m0; m < m_end; ++m) {
            const uint16_t *s = src + static_cast<size_t>(m) * lda;
            float *d = dst + static_cast<size_t>(m) * ld;
            for (int k = 0; k < K; k += 16) {
                const __mmask16 lanes = f16_lanes(K - k);
                _mm512_mask_storeu_ps(d + k, lanes,
                        _mm512_cvtph_ps(
                                _mm256_maskz_loadu_epi16(lanes, s + k)));
            }
        }
        return;
    }
    alignas(64) float v[16];
    for (int k0 = 0, k_end = 0; k0 < K; k0 = k_end) {
        k_end = k0 + std::min(side, K - k0);
        for (int k = k0; k < k_end; ++k) {
            const uint16_t *s = src + static_cast<size_t>(k) * lda;
            for (int m = m0, lanes = 0; m < m_end; m += lanes) {
                lanes = std::min(16, m_end - m);
                _mm512_store_ps(v,
                        _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(
                                f16_lanes(lanes), s + m)));
                for (int i = 0; i < lanes; ++i)
                    dst[static_cast<size_t>(m + i) * ld + k] = v[i];
            }
        }
    }
}

ZENDNNL_TARGET("avx512f,avx512bw,avx512vl")
void native_widen_f16_rows(const uint16_t *src, int lda, bool trans, int M,
        int K, float *dst, int ld, int side, int threads, int64_t par_min) {
    const int64_t elems = static_cast<int64_t>(M) * K;
    const bool parallel = threads > 1 && M > 1
            && elems >= std::max(par_min, kF16WidenParMin);
    const int rows = parallel ? std::min(side, ceil_div(M, threads)) : side;
    const int m_blocks = ceil_div(M, rows);
    native_for(m_blocks, threads, parallel, [=](int mbk) {
        native_widen_f16_block(src, lda, trans, M, K, dst, ld, rows, side, mbk);
    });
}

namespace {

/// Bytes of the buffers of widened F16 sources that no call holds which the
/// process keeps for later calls, over all its threads.
constexpr size_t kF16KeptSourceBytes = size_t {512} << 20;

/// The buffers of widened F16 sources that no call holds, kept so that a
/// call does not map, fault in and unmap the pages of a large source; a
/// release drops them, and a buffer a call held across a release.  They
/// fill the first used slots: a buffer goes back without allocating.
struct f16_source_pool_t {
    std::mutex mutex;
    /// the buffers of the first used slots, and their bytes
    std::array<std::pair<float *, size_t>, kNativeF16KeptSourceSlots> free {};
    int used = 0;
    size_t kept = 0; ///< bytes in free
    uint64_t generation = 0; ///< releases so far
};

f16_source_pool_t &f16_source_pool() {
    // Never destroyed: a thread may still return a buffer after main.
    static f16_source_pool_t *pool = new f16_source_pool_t;
    return *pool;
}

/// The slot of the smallest kept buffer; the pool holds one.  Under the
/// pool's mutex.
int smallest_kept(const f16_source_pool_t &pool) {
    int s = 0;
    for (int i = 1; i < pool.used; ++i)
        if (pool.free[i].second < pool.free[s].second) s = i;
    return s;
}

/// Takes the buffer of slot i out of the pool.  Under the pool's mutex.
std::pair<float *, size_t> take_slot(f16_source_pool_t &pool, int i) {
    const std::pair<float *, size_t> b = pool.free[i];
    pool.kept -= b.second;
    pool.free[i] = pool.free[--pool.used];
    return b;
}

} // namespace

native_f16_source_lease_t::~native_f16_source_lease_t() {
    if (buf_ == nullptr) return;
    // At most every kept buffer, and this one.
    std::array<float *, kNativeF16KeptSourceSlots + 1> drop;
    int dropped = 0;
    f16_source_pool_t &pool = f16_source_pool();
    {
        const std::lock_guard<std::mutex> lock(pool.mutex);
        if (generation_ == pool.generation && bytes_ <= kF16KeptSourceBytes) {
            if (pool.used == kNativeF16KeptSourceSlots) {
                const int s = smallest_kept(pool);
                if (pool.free[s].second < bytes_)
                    drop[dropped++] = take_slot(pool, s).first;
            }
            if (pool.used < kNativeF16KeptSourceSlots) {
                pool.free[pool.used++] = {buf_, bytes_};
                pool.kept += bytes_;
                buf_ = nullptr;
            }
            while (pool.kept > kF16KeptSourceBytes)
                drop[dropped++] = take_slot(pool, smallest_kept(pool)).first;
        }
    }
    if (buf_ != nullptr) drop[dropped++] = buf_;
    for (int i = 0; i < dropped; ++i)
        zendnnl_aligned_free(drop[i]);
}

float *native_f16_source_lease_t::take(size_t bytes) {
    bytes = (bytes + 63) & ~size_t {63};
    f16_source_pool_t &pool = f16_source_pool();
    {
        const std::lock_guard<std::mutex> lock(pool.mutex);
        generation_ = pool.generation;
        int best = -1;
        for (int i = 0; i < pool.used; ++i)
            if (pool.free[i].second >= bytes
                    && (best < 0
                            || pool.free[i].second < pool.free[best].second))
                best = i;
        if (best >= 0) {
            const std::pair<float *, size_t> b = take_slot(pool, best);
            buf_ = b.first;
            bytes_ = b.second;
            return buf_;
        }
    }
    buf_ = static_cast<float *>(zendnnl_aligned_alloc(64, bytes));
    bytes_ = buf_ != nullptr ? bytes : 0;
    return buf_;
}

void release_native_f16_sources() {
    std::array<std::pair<float *, size_t>, kNativeF16KeptSourceSlots> drop;
    int dropped = 0;
    f16_source_pool_t &pool = f16_source_pool();
    {
        const std::lock_guard<std::mutex> lock(pool.mutex);
        drop = pool.free;
        dropped = pool.used;
        pool.used = 0;
        pool.kept = 0;
        ++pool.generation;
    }
    for (int i = 0; i < dropped; ++i)
        zendnnl_aligned_free(drop[i].first);
}

size_t native_f16_kept_source_bytes() {
    f16_source_pool_t &pool = f16_source_pool();
    const std::lock_guard<std::mutex> lock(pool.mutex);
    return pool.kept;
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
