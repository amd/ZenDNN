/*******************************************************************************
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

#include "lowoha_operators/matmul/backends/aocl/aocl_kernel.hpp"
#include <atomic> // one-shot in-place-refused warning latch
#include <cstdint>
#include <cstdlib>
#include <cstring> // std::memcpy (WC=2 in-place reorder write-back)
#include <mutex>
#include "common/op_config.hpp"
#include "lowoha_operators/common/omp_thread_control.hpp"
#include "lowoha_operators/matmul/backends/aocl/aocl_postop.hpp"
#include "lowoha_operators/matmul/lowoha_matmul_utils.hpp"
#include "lowoha_operators/matmul/lru_cache/lowoha_cache.hpp"
#include "lowoha_operators/matmul/unreorder_cache.hpp"
#include <unordered_map>
#include <unordered_set> // in-place mutation registry

namespace zendnnl {
namespace lowoha {
namespace matmul {

using zendnnl::common::matmul_config_t;
using zendnnl::lowoha::resolve_num_threads;
using zendnnl::lowoha::thread_guard;

dlp_metadata_t *aocl_dlp_hints_metadata(dlp_metadata_t *postop_md,
        dlp_gemm_hints_t &hints_storage, dlp_metadata_t &fallback_md,
        int32_t requested_num_threads) {
    const int64_t m_hint = matmul_config_t::instance().get_dlp_m_hint();
    if (m_hint <= 0) { return postop_md; }

    const int32_t nt = (requested_num_threads != 0)
            ? resolve_num_threads(
                      requested_num_threads, thread_guard::max_threads())
            : omp_get_max_threads();
    hints_storage.m_hint = m_hint;
    hints_storage.nt_hint = nt;

    dlp_metadata_t *md = postop_md;
    if (!md) {
        fallback_md = {};
        md = &fallback_md;
    }
    apilog_verbose("[AOCL.hints] attaching gemm_hints (m_hint=",
            hints_storage.m_hint, " nt_hint=", hints_storage.nt_hint,
            " requested_nt=", requested_num_threads,
            " md=", (postop_md ? "postop" : "fallback"), ")");
    md->gemm_hints = &hints_storage;
    return md;
}

// Extract nibble from packed 4-bit byte (low nibble if is_low_nibble=true, else high nibble)
// For s4 (signed int4): sign-extends from bit 3, yielding range [-8, 7]
// For u4 (unsigned int4): returns raw nibble, yielding range [0, 15]
inline int8_t extract_4bit_nibble(
        int8_t packed_byte, bool is_low_nibble, data_type_t dt) {
    uint8_t ubyte = static_cast<uint8_t>(packed_byte);
    int8_t value = is_low_nibble ? (ubyte & 0x0F) : ((ubyte >> 4) & 0x0F);
    if (dt == data_type_t::s4 && (value & 0x08)) { value |= 0xF0; }
    return value;
}

void cvt_4bit_to_bf16(const int8_t *weights, bfloat16_t *wei_bf16, int k, int n,
        int ldb, bool is_transposed, data_type_t wei_dt, const void *scales,
        const std::vector<int64_t> &scale_dims, data_type_t scale_dt,
        const void *zp, const std::vector<int64_t> &zp_dims,
        data_type_t zp_dt) {
    const size_t scale_size
            = scale_dims.size() > 0 ? get_num_elements(scale_dims) : 0;
    const size_t zp_size = zp_dims.size() > 0 ? get_num_elements(zp_dims) : 0;

    // Cache per-tensor scale/zp values for efficiency
    const float per_tensor_scale = (scale_size == 1)
            ? read_and_cast<float>(scales, scale_dt, 0)
            : 0.0f;
    const float per_tensor_zp
            = (zp_size == 1) ? read_and_cast<float>(zp, zp_dt, 0) : 0.0f;
    bool is_float_domain_u4
            = zp_dt == data_type_t::bf16 && wei_dt == data_type_t::u4;

    // Determine quantization granularity for group size calculation
    int num_groups = 1;
    int group_size = k;
    if (scale_size > 1 && scale_size != static_cast<size_t>(n)) {
        // Per-group quantization: scale_size = G * N
        num_groups = scale_size / n;
        if (num_groups > 0) { group_size = k / num_groups; }
    }

    // Helper lambda to compute scale/zp offset based on logical (row, col) position
    // For per-tensor:  offset = 0
    // For per-channel: offset = col (N dimension)
    // For per-group:   offset = group * n + col
    auto compute_quant_offset = [&](int row, int col, size_t qsize) -> size_t {
        if (qsize == 0) {
            return 0; // No quantization
        } else if (qsize == 1) {
            return 0; // Per-tensor
        } else if (qsize == static_cast<size_t>(n)) {
            return col; // Per-channel
        } else {
            // Per-group
            int group = row / group_size;
            return group * n + col;
        }
    };

// Iterate over logical K×N elements
// Output is always in K×N layout for subsequent reorder
#pragma omp parallel for collapse(2)
    for (int row = 0; row < k; ++row) {
        for (int col = 0; col < n; ++col) {
            // Calculate physical index in packed S4 buffer based on transpose
            // For non-transposed (ab): physical element at row*ldb + col
            // For transposed (ba):     physical element at col*ldb + row
            size_t physical_idx = is_transposed
                    ? (static_cast<size_t>(col) * ldb + row)
                    : (static_cast<size_t>(row) * ldb + col);
            size_t packed_byte_idx = physical_idx / 2;
            bool is_low_nibble = (physical_idx % 2) == 0;

            // Extract 4-bit value (signed or unsigned based on wei_dt)
            int8_t s4_value = extract_4bit_nibble(
                    weights[packed_byte_idx], is_low_nibble, wei_dt);
            float dequant_value = static_cast<float>(s4_value);

            float scale_value = 1.0f;
            if (scale_size == 1) {
                scale_value = per_tensor_scale;
            } else {
                size_t scale_offset
                        = compute_quant_offset(row, col, scale_size);
                scale_value
                        = read_and_cast<float>(scales, scale_dt, scale_offset);
            }

            float zp_value = 0.0f;
            if (zp_size == 1) {
                zp_value = per_tensor_zp;
            } else if (zp_size > 1) {
                size_t zp_offset = compute_quant_offset(row, col, zp_size);
                zp_value = read_and_cast<float>(zp, zp_dt, zp_offset);
            }
            // WOQ FLOAT DOMAIN U4
            if (is_float_domain_u4) {
                dequant_value = (dequant_value - 8) * scale_value + zp_value;
            } else {
                dequant_value = (dequant_value - zp_value) * scale_value;
            }

            // Store in K×N output layout (row-major, non-transposed)
            size_t out_idx = static_cast<size_t>(row) * n + col;
            wei_bf16[out_idx] = bfloat16_t(dequant_value);
        }
    }
}

// W4A8: widen packed s4 to K×N s8 (sign-extended nibble codes, no dequant).
void cvt_s4_to_s8(const int8_t *weights, int8_t *wei_s8, int k, int n, int ldb,
        bool is_transposed) {
#pragma omp parallel for collapse(2)
    for (int row = 0; row < k; ++row) {
        for (int col = 0; col < n; ++col) {
            // Packed s4 index (ab: row*ldb+col; ba: col*ldb+row).
            size_t physical_idx = is_transposed
                    ? (static_cast<size_t>(col) * ldb + row)
                    : (static_cast<size_t>(row) * ldb + col);
            size_t packed_byte_idx = physical_idx / 2;
            bool is_low_nibble = (physical_idx % 2) == 0;

            int8_t s8_value = extract_4bit_nibble(
                    weights[packed_byte_idx], is_low_nibble, data_type_t::s4);
            size_t out_idx = static_cast<size_t>(row) * n + col;
            wei_s8[out_idx] = s8_value;
        }
    }
}

namespace {

template <typename T>
lru_cache_t<Key_matmul, void *> &get_aocl_weight_cache() {
    static lru_cache_t<Key_matmul, void *> c;
    return c;
}
template <typename T>
std::mutex &get_aocl_weight_cache_mutex() {
    static std::mutex m;
    return m;
}
lru_cache_t<Key_matmul, void *> &get_aocl_symquant_weight_cache() {
    static lru_cache_t<Key_matmul, void *> c;
    return c;
}
std::mutex &get_aocl_symquant_weight_cache_mutex() {
    static std::mutex m;
    return m;
}
lru_cache_t<Key_matmul, void *> &get_aocl_woq_weight_cache() {
    static lru_cache_t<Key_matmul, void *> c;
    return c;
}
std::mutex &get_aocl_woq_weight_cache_mutex() {
    static std::mutex m;
    return m;
}
// Simulated W4A8 blocked cache (s4 widened to s8).
lru_cache_t<Key_matmul, void *> &get_w4a8_reorder_blocked_cache() {
    static lru_cache_t<Key_matmul, void *> c;
    return c;
}
std::mutex &get_w4a8_reorder_blocked_cache_mutex() {
    static std::mutex m;
    return m;
}

// Native W4A8 blocked cache (packed s4).
lru_cache_t<Key_matmul, void *> &get_w4a8_native_reorder_cache() {
    static lru_cache_t<Key_matmul, void *> c;
    return c;
}
std::mutex &get_w4a8_native_reorder_cache_mutex() {
    static std::mutex m;
    return m;
}

static lru_cache_t<Key_matmul, void *> &get_w4a8_plain_cache() {
    static lru_cache_t<Key_matmul, void *> c;
    return c;
}
static std::mutex &get_w4a8_plain_cache_mutex() {
    static std::mutex m;
    return m;
}

} // namespace

void w4a8_cvt_and_cache_plain_s8(Key_matmul key, const int8_t *weights,
        void *&s8_plain, int k, int n, int ldb, bool is_transposed) {
    // NOTE: no is_weights_const gate — W4A8 weights are always model constants
    // (framework contract).  The LRU key includes the original s4 pointer, so
    // buffer reuse with different data (non-const semantics) would produce a
    // different key on a new allocation anyway.  Omitting the gate keeps the
    // API simple without correctness risk for the W4A8 use case.
    auto &cache = get_w4a8_plain_cache();
    auto &mtx = get_w4a8_plain_cache_mutex();

    std::lock_guard<std::mutex> lock(mtx);

    void *cached = nullptr;
    if (cache.try_get(key, cached)) {
        apilog_verbose(
                "[W4A8.PLAIN HIT] plain s8 cache hit — reusing cached s4→s8 "
                "(K=",
                k, " N=", n, ")");
        s8_plain = cached;
        return;
    }

    apilog_verbose(
            "[W4A8.PLAIN MISS] plain s8 cache miss — converting s4→s8 "
            "(K=",
            k, " N=", n, " size=", k * n, " bytes)");
    const size_t alignment = 64;
    const size_t buf_size
            = (static_cast<size_t>(k) * n * sizeof(int8_t) + alignment - 1)
            & ~(alignment - 1);
    int8_t *buf
            = static_cast<int8_t *>(zendnnl_aligned_alloc(alignment, buf_size));
    if (!buf) {
        s8_plain = nullptr;
        return;
    }

    cvt_s4_to_s8(weights, buf, k, n, ldb, is_transposed);
    cache.add(key, buf);
    s8_plain = buf;
}

// Loop over all experts
bool w4a8_populate_plain_s8_cache(const std::vector<const void *> &weight,
        const std::vector<int> &K, const std::vector<int> &N,
        const std::vector<int> &ldb, const std::vector<bool> &transB,
        const std::vector<matmul_params> &params,
        const std::vector<bool> &is_weights_const, int num_ops,
        std::vector<void *> &w4a8_s8_out, bool &any_w4a8) {

    w4a8_s8_out.assign(num_ops, nullptr);
    any_w4a8 = false;

    auto &cache = get_w4a8_plain_cache();
    auto &mtx = get_w4a8_plain_cache_mutex();
    std::lock_guard<std::mutex> lock(mtx);

    for (int e = 0; e < num_ops; ++e) {
        if (static_cast<size_t>(e) >= weight.size()) break;
        if (weight[e] == nullptr || K[e] <= 0 || N[e] <= 0 || ldb[e] <= 0)
            continue;
        if (!is_w4a8_config(params[e])) continue;
        // An AOCL-prepacked S4 pointer is already a blocked full-weight image,
        // not raw nibble storage. CK preparation owns its inverse conversion;
        // if CK declines, n_tile_execute sends the untouched image to the
        // full-N AOCL fallback. Never feed it to cvt_s4_to_s8().
        if (is_aocl_prepacked_weight(params[e])) continue;

        if (static_cast<size_t>(e) < is_weights_const.size()
                && !is_weights_const[e]) {
            apilog_error("[W4A8.PLAIN] expert ", e,
                    " is W4A8 with is_weights_const=false. Refusing the "
                    "grouped call before the plain-s8 cache.");
            w4a8_s8_out.assign(num_ops, nullptr);
            any_w4a8 = false;
            return false;
        }

        const auto &wei_sc = params[e].quant_params.wei_scale;
        const bool wei_per_group
                = wei_sc.dims.size() == 2 && wei_sc.dims[0] > 1;

        const int64_t group_size = wei_per_group
                ? static_cast<int64_t>(K[e]) / wei_sc.dims[0]
                : static_cast<int64_t>(K[e]);

        Key_matmul w4a8_key(transB[e], K[e], N[e], ldb[e], weight[e],
                static_cast<uint32_t>(matmul_algo_t::aocl_dlp_blocked),
                std::hash<int64_t> {}(group_size));

        void *cached_ptr = nullptr;
        if (cache.try_get(w4a8_key, cached_ptr)) {
            apilog_verbose(
                    "[W4A8.PLAIN HIT] plain s8 cache hit — reusing "
                    "cached s4→s8 (K=",
                    K[e], " N=", N[e], ")");
            w4a8_s8_out[e] = cached_ptr;
            if (cached_ptr != nullptr) any_w4a8 = true;
            continue;
        }

        apilog_verbose(
                "[W4A8.PLAIN MISS] plain s8 cache miss — converting "
                "s4→s8 (K=",
                K[e], " N=", N[e], " size=", static_cast<size_t>(K[e]) * N[e],
                " bytes)");
        const size_t alignment = 64;
        const size_t buf_size
                = (static_cast<size_t>(K[e]) * N[e] * sizeof(int8_t) + alignment
                          - 1)
                & ~(alignment - 1);
        int8_t *buf = static_cast<int8_t *>(
                zendnnl_aligned_alloc(alignment, buf_size));
        if (!buf) continue;

        cvt_s4_to_s8(static_cast<const int8_t *>(weight[e]), buf, K[e], N[e],
                ldb[e], transB[e]);
        cache.add(w4a8_key, buf);
        w4a8_s8_out[e] = buf;
        any_w4a8 = true;
    }
    return true;
}

template <typename T>
void clear_aocl_typed_weight_cache_under_lock() {
    std::lock_guard<std::mutex> lock(get_aocl_weight_cache_mutex<T>());
    get_aocl_weight_cache<T>().clear();
}
void clear_aocl_woq_weight_cache_under_lock() {
    std::lock_guard<std::mutex> lock(get_aocl_woq_weight_cache_mutex());
    get_aocl_woq_weight_cache().clear();
}
void clear_aocl_w4a8_weight_cache_under_lock() {
    std::lock_guard<std::mutex> lock(get_w4a8_reorder_blocked_cache_mutex());
    get_w4a8_reorder_blocked_cache().clear();
}
void clear_aocl_w4a8_native_weight_cache_under_lock() {
    std::lock_guard<std::mutex> lock(get_w4a8_native_reorder_cache_mutex());
    get_w4a8_native_reorder_cache().clear();
}
void clear_w4a8_plain_s8_cache_under_lock() {
    std::lock_guard<std::mutex> lock(get_w4a8_plain_cache_mutex());
    get_w4a8_plain_cache().clear();
}

void clear_aocl_symquant_weight_cache_under_lock() {
    std::lock_guard<std::mutex> lock(get_aocl_symquant_weight_cache_mutex());
    get_aocl_symquant_weight_cache().clear();
}

// ── In-place mutation registry ──────────────────────────────────────────
//
// A WC=2 reorder rewrites the caller's weight buffer and records `nullptr`
// against the key it reordered under, meaning "the blocked bytes now live in
// the caller's buffer".  Every later lookup of THAT key hits and is correct.
// A lookup of any OTHER key misses, and a miss reorders FROM `weights` --
// which no longer holds raw weights.  The reordered image has the same size as
// the raw one, so no downstream check distinguishes them.
//
// Keys legitimately differ between the mutation and a later call on the same
// buffer.  The AOCL per-tile keys embed the N split, and for the families
// carrying unified DLP metadata the key embeds `nt_hint`, which moves with the
// call's thread count.  Rather than enumerate every such divergence -- and
// re-derive it whenever a field is added to the key -- record which buffers
// have been mutated and REFUSE to reorder from one.
//
// The refusal is counted, not thrown: `run_dlp` returns void and sits inside
// OMP regions.  The group-matmul layer snapshots the counter around a call and
// raises an `error_` execution_path sentinel when it moved, which
// `group_matmul_direct` turns into `status_t::failure` -- so the caller never
// consumes a dst derived from a buffer we could not reorder.
namespace {
std::mutex &mutated_wei_mutex() {
    static std::mutex m;
    return m;
}
std::unordered_set<const void *> &mutated_wei_set() {
    static std::unordered_set<const void *> s;
    return s;
}
std::unordered_map<const void *, uint64_t> &mutated_wei_conflicts() {
    static std::unordered_map<const void *, uint64_t> counts;
    return counts;
}
std::atomic<uint64_t> g_mutated_source_conflicts {0};
} // namespace

void aocl_mark_weight_buffer_mutated(const void *weights) {
    if (weights == nullptr) { return; }
    record_weights_rewritten_in_place(weights, weight_rewriter::aocl);
    // SCOPE: grouped AUTO mixed in-place only.  A refusal is actionable only
    // where a caller converts it into a failed call, which today is the
    // grouped dispatcher.  Registering a buffer from an entry point that does
    // not compare the counter would refuse the reorder without failing the
    // call, so the registry stays inside the regime that acts on it.
    // The process mixed flag is sticky to protect stale WC=2 snapshots, so it
    // cannot scope this registry by itself. Only the grouped AUTO dispatcher
    // that authorized the mutation enables this call-local guard.
    if (!is_grp_auto_mutation_tracking_active()) { return; }
    std::lock_guard<std::mutex> lock(mutated_wei_mutex());
    mutated_wei_set().insert(weights);
}

bool aocl_weight_buffer_is_mutated(const void *weights) {
    if (weights == nullptr) { return false; }
    std::lock_guard<std::mutex> lock(mutated_wei_mutex());
    return mutated_wei_set().count(weights) != 0;
}

uint64_t aocl_mutated_source_conflict_count(
        const std::vector<const void *> &weights,
        const std::vector<const void *> *secondary_weights,
        const std::vector<int> *active_rows) {
    // Zero-cost common path: conflict accounting is never populated during a
    // correct run. The map lock/weight scan is paid only after some refusal
    // has occurred in the process (normally a terminal integration error).
    if (g_mutated_source_conflicts.load(std::memory_order_relaxed) == 0) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(mutated_wei_mutex());
    uint64_t total = 0;
    auto accumulate = [&](const std::vector<const void *> &pool) {
        for (size_t i = 0; i < pool.size(); ++i) {
            if (active_rows != nullptr
                    && (i >= active_rows->size() || (*active_rows)[i] <= 0)) {
                continue;
            }
            const auto it = mutated_wei_conflicts().find(pool[i]);
            if (it != mutated_wei_conflicts().end()) { total += it->second; }
        }
    };
    accumulate(weights);
    if (secondary_weights != nullptr) { accumulate(*secondary_weights); }
    return total;
}

uint64_t aocl_mutated_source_conflict_count(const void *weight) {
    if (weight == nullptr
            || g_mutated_source_conflicts.load(std::memory_order_relaxed)
                    == 0) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(mutated_wei_mutex());
    const auto it = mutated_wei_conflicts().find(weight);
    return it == mutated_wei_conflicts().end() ? 0 : it->second;
}

bool aocl_refuse_reorder_from_mutated(const void *weights, const char *site) {
    {
        std::lock_guard<std::mutex> lock(mutated_wei_mutex());
        if (weights == nullptr || mutated_wei_set().count(weights) == 0) {
            return false;
        }
        ++mutated_wei_conflicts()[weights];
        g_mutated_source_conflicts.fetch_add(1, std::memory_order_relaxed);
    }
    static std::atomic<bool> s_warned {false};
    if (!s_warned.exchange(true, std::memory_order_relaxed)) {
        apilog_error("[AOCL.reorder REFUSED] ", site,
                ": weight-cache miss on a buffer an earlier in-place (WC=2) "
                "reorder already rewrote.  The raw weights are gone, so "
                "reordering from it would silently produce a wrong layout.  "
                "Refusing, and failing the call closed.  This means a key "
                "diverged between the in-place mutation and this lookup -- an "
                "N split or a thread-count (nt_hint) change on the same "
                "weight buffer are the two ways that happens.");
    }
    return true;
}

void clear_aocl_matmul_weight_caches() {
    // The registry tracks raw pointers, so it MUST be cleared with the caches
    // it describes: once the caches are gone a later allocation can reuse an
    // address and would otherwise inherit a stale "mutated" verdict.
    {
        std::lock_guard<std::mutex> lock(mutated_wei_mutex());
        mutated_wei_set().clear();
        mutated_wei_conflicts().clear();
        g_mutated_source_conflicts.store(0, std::memory_order_relaxed);
    }
    forget_weights_rewritten_in_place(weight_rewriter::aocl);
    // Lock only the mutex paired with each cache so clear does not interleave
    // reorderAndCacheWeights* between find_key() and get()/add(), without
    // blocking all dtypes for the entire teardown.
    clear_aocl_typed_weight_cache_under_lock<float>();
    clear_aocl_typed_weight_cache_under_lock<int16_t>();
    clear_aocl_typed_weight_cache_under_lock<uint16_t>();
    clear_aocl_typed_weight_cache_under_lock<int8_t>();
    clear_aocl_symquant_weight_cache_under_lock();
    clear_aocl_woq_weight_cache_under_lock();
    clear_aocl_w4a8_weight_cache_under_lock();
    clear_aocl_w4a8_native_weight_cache_under_lock();
    clear_w4a8_plain_s8_cache_under_lock();
    clear_zp_compensation_cache();
    clear_aocl_ck_weight_cache();
    clear_native_aocl_weight_cache();
}

template <typename T>
bool reorderAndCacheWeights(Key_matmul key, const void *weights,
        void *&reorder_weights, const int k, const int n, const int ldb,
        const char order, const char trans, char mem_format_b,
        get_reorder_buff_size_func_ptr get_reorder_buf_size,
        reorder_func_ptr<T> reorder_func, int weight_cache_type,
        size_t wei_buffer_capacity_bytes, dlp_metadata_t *reorder_metadata) {
    dlp_metadata_t *reorder_meta = reorder_metadata;
    // Weight caching
    lru_cache_t<Key_matmul, void *> &matmul_weight_cache
            = get_aocl_weight_cache<T>();
    std::mutex &weight_cache_mutex = get_aocl_weight_cache_mutex<T>();

    // Weights are already reordered and algo is aocl_dlp_blocked
    // Add the key into map and value as nullptr
    // Modify the reorder_weight as weight.
    if (mem_format_b == 'r') {
        // Sentinel insert honours weight_cache_type.
        if (weight_cache_type != 0) { matmul_weight_cache.add(key, nullptr); }
        reorder_weights = const_cast<void *>(weights);
        return true;
    }

    // The three per-call cache-event lines below are demoted to
    // apilog_verbose: they fire per-expert from inside the ALGO 3 /
    // ALGO 1 OMP region (when called via group_matmul) and can amplify
    // to thousands of lines per benchmark iteration.  Info level
    // (`ZENDNNL_API_LOG_LEVEL=3`) keeps the consolidated
    // [GRP_MATMUL.PREPACK] / [GRP_MATMUL.PROBE] summary lines instead;
    // verbose level (=4) brings the per-event detail back.
    if (weight_cache_type == 0) {
        apilog_verbose(
                "[AOCL.reorder] WEIGHT_CACHE_DISABLE — out-of-place reorder");
        size_t b_reorder_buf_siz_req
                = get_reorder_buf_size(order, trans, 'B', k, n, reorder_meta);
        size_t alignment = 64;
        size_t reorder_size
                = (b_reorder_buf_siz_req + alignment - 1) & ~(alignment - 1);
        reorder_weights = (T *)zendnnl_aligned_alloc(alignment, reorder_size);
        reorder_func(order, trans, 'B', (T *)weights, (T *)reorder_weights, k,
                n, ldb, reorder_meta);
    }
    // Out-of-place reordering
    else if (weight_cache_type == 1) {
        std::lock_guard<std::mutex> lock(weight_cache_mutex);
        void *cached_ptr = nullptr;
        bool found_obj = matmul_weight_cache.try_get(key, cached_ptr);
        if (!found_obj) {
            // A miss here on an already-mutated buffer would reorder blocked
            // bytes as if they were raw.  Refuse; the group-matmul layer
            // turns the counted refusal into a failed call.
            if (aocl_refuse_reorder_from_mutated(
                        weights, "reorderAndCacheWeights WC=1")) {
                reorder_weights = const_cast<void *>(weights);
                return false;
            }
            apilog_verbose(
                    "[AOCL.reorder MISS] weight cache miss — packing weights");
            size_t b_reorder_buf_siz_req = get_reorder_buf_size(
                    order, trans, 'B', k, n, reorder_meta);
            size_t alignment = 64;
            size_t reorder_size = (b_reorder_buf_siz_req + alignment - 1)
                    & ~(alignment - 1);
            reorder_weights
                    = (T *)zendnnl_aligned_alloc(alignment, reorder_size);
            if (reorder_weights == nullptr) {
                apilog_error("AOCL out-of-place reorder: aligned_alloc failed");
                return false;
            }
            reorder_func(order, trans, 'B', (T *)weights, (T *)reorder_weights,
                    k, n, ldb, reorder_meta);
            // Create new entry
            matmul_weight_cache.add(key, reorder_weights);
        } else {
            // The same cache key may already hold a nullptr from the prepacked
            // mem_format_b == 'r' path above, or from an earlier in-place reorder.
            // In both cases the caller's weight buffer is the reordered buffer.
            if (cached_ptr == nullptr) {
                apilog_info(
                        "Read AOCL cached weights WEIGHT_CACHE_OUT_OF_PLACE "
                        "(reusing user buffer)");
                reorder_weights = const_cast<void *>(weights);
            } else {
                apilog_info(
                        "Read AOCL cached weights WEIGHT_CACHE_OUT_OF_PLACE");
                reorder_weights = cached_ptr;
            }
        }
    }
    // In-place reordering: the user's weight buffer is reused as the reorder
    // destination, so the cache only needs to remember that the reorder has
    // been performed; the reordered bytes already live in the user's buffer.
    // We therefore store @c nullptr as the cache value (the same convention
    // used by the @c mem_format_b == 'r' early-return path above): this
    // avoids the LRU eviction path treating the cached entry as an owned
    // allocation and calling @c std::free on the user's weight buffer.
    //
    // If the reordered layout cannot fit inside the user's allocation we
    // transparently fall back to an out-of-place allocation; in that case the
    // cache stores the actual reordered buffer pointer just like
    // @c weight_cache_type == 1. The cache-hit branch distinguishes the two
    // by inspecting whether the stored pointer is null.
    else if (weight_cache_type == 2) {
        std::lock_guard<std::mutex> lock(weight_cache_mutex);
        void *cached_ptr = nullptr;
        if (matmul_weight_cache.try_get(key, cached_ptr)) {
            if (cached_ptr == nullptr) {
                apilog_info(
                        "Read AOCL cached weights WEIGHT_CACHE_IN_PLACE "
                        "(reusing user buffer)");
                reorder_weights = const_cast<void *>(weights);
            } else {
                apilog_info(
                        "Read AOCL cached weights WEIGHT_CACHE_IN_PLACE "
                        "(fall-back out-of-place buffer)");
                reorder_weights = cached_ptr;
            }
            return true;
        }

        // Missing on a buffer a previous in-place reorder already rewrote:
        // every sub-path below reorders FROM `weights`, which no longer holds
        // raw bytes.  Refuse rather than mutate or pack a second time.
        if (aocl_refuse_reorder_from_mutated(
                    weights, "reorderAndCacheWeights WC=2")) {
            reorder_weights = const_cast<void *>(weights);
            return false;
        }

        size_t b_reorder_buf_siz_req
                = get_reorder_buf_size(order, trans, 'B', k, n, reorder_meta);
        // Two-part gate for engaging the in-place path:
        //
        //   1. b_reorder_buf_siz_req == plain_size
        //      Strict size equality matches the old library's
        //      WEIGHT_CACHE_INPLACE branch (zendnn_reorder_cache.cpp).
        //      Any padding/internal blocking changes the size and means the
        //      in-place mutation cannot be safely re-derived from the user's
        //      buffer on a later call.
        //   2. reorder_size == plain_size
        //      The out-of-place path allocates @c reorder_size bytes (rounded
        //      up to the 64-byte alignment) so AOCL's SIMD-aware kernels can
        //      safely overscan the blocked layout. The user's weight
        //      allocation is only guaranteed to be @c plain_size bytes; if
        //      @c reorder_size > plain_size, an in-place mutation would leave
        //      0..63 bytes of overscan reading past the user's allocation.
        //      Requiring @c plain_size to already be 64-byte aligned closes
        //      that window.
        //
        // When either part fails, fall through to allocating a fresh
        // out-of-place cache buffer and leave the user's buffer untouched.
        size_t plain_size
                = static_cast<size_t>(k) * static_cast<size_t>(n) * sizeof(T);
        size_t alignment = 64;
        size_t reorder_size
                = (b_reorder_buf_siz_req + alignment - 1) & ~(alignment - 1);

        // Reduces to the historical strict equality while no caller
        // declares a capacity; see `wei_inplace_fits` in lowoha_common.hpp
        // for why int8 needs the opt-in and bf16 does not.
        // Contiguity, as the custom-kernel pack requires for the same
        // reason: the write-back below is a flat memcpy of the blocked
        // image, so a strided view (ldb beyond the minor dim) would have
        // its padding or its neighbouring rows overwritten.  `plain_size`
        // is computed from the LOGICAL k*n and cannot see that.
        const bool inplace_layout_ok = (ldb == ((trans == 't') ? k : n));
        if (inplace_layout_ok
                && wei_inplace_fits(b_reorder_buf_siz_req, reorder_size,
                        plain_size, wei_buffer_capacity_bytes)) {
            apilog_info("AOCL reorder weights WEIGHT_CACHE_IN_PLACE");
            T *interim = (T *)zendnnl_aligned_alloc(alignment, reorder_size);
            if (!interim) {
                apilog_error(
                        "AOCL in-place reorder: aligned_alloc failed, "
                        "falling back to out-of-place");
                reorder_weights
                        = (T *)zendnnl_aligned_alloc(alignment, reorder_size);
                if (!reorder_weights) { return false; }
                reorder_func(order, trans, 'B', (T *)weights,
                        (T *)reorder_weights, k, n, ldb, reorder_meta);
                matmul_weight_cache.add(key, reorder_weights);
                return true;
            }
            reorder_func(order, trans, 'B', (T *)weights, interim, k, n, ldb,
                    reorder_meta);
            weight_rewrite_guard rewrite_guard;
            std::memcpy(const_cast<void *>(weights), interim,
                    b_reorder_buf_siz_req);
            zendnnl_aligned_free(interim);
            reorder_weights = const_cast<void *>(weights);
            // Store nullptr sentinel: the user buffer itself holds the
            // reordered bytes. This keeps the LRU evictor from free()-ing the
            // user's buffer. Caller contract: do not clear/evict this cache
            // while reusing the in-place-mutated weight buffer.
            matmul_weight_cache.add(key, nullptr);
            // The raw weights are gone from here on.  Only THIS key can be
            // served from the buffer; any other key must fail rather than
            // reorder the blocked bytes again.
            aocl_mark_weight_buffer_mutated(weights);
        } else {
            apilog_info(
                    "AOCL reorder weights WEIGHT_CACHE_IN_PLACE "
                    "falling back to out-of-place: ",
                    (!inplace_layout_ok ? "weight is STRIDED (in-place needs a "
                                          "contiguous ldb)"
                                    : (wei_buffer_capacity_bytes == 0)
                                    ? "no capacity declared (assumed exactly "
                                      "k*n)"
                                    : "declared capacity is SHORT"),
                    " k=", k, " n=", n, " ldb=", ldb, " trans=", trans,
                    " plain=", plain_size,
                    " blocked_req=", b_reorder_buf_siz_req,
                    " needs=", reorder_size,
                    " declared=", wei_buffer_capacity_bytes);
            reorder_weights
                    = (T *)zendnnl_aligned_alloc(alignment, reorder_size);
            if (reorder_weights == nullptr) {
                apilog_error(
                        "AOCL in-place reorder fall-back: aligned_alloc "
                        "failed");
                return false;
            }
            reorder_func(order, trans, 'B', (T *)weights, (T *)reorder_weights,
                    k, n, ldb, reorder_meta);
            matmul_weight_cache.add(key, reorder_weights);
        }
    }
    return true;
}

template bool reorderAndCacheWeights<int16_t>(Key_matmul, const void *, void *&,
        int, int, int, char, char, char, get_reorder_buff_size_func_ptr,
        reorder_func_ptr<int16_t>, int, size_t, dlp_metadata_t *);
template bool reorderAndCacheWeights<float>(Key_matmul, const void *, void *&,
        int, int, int, char, char, char, get_reorder_buff_size_func_ptr,
        reorder_func_ptr<float>, int, size_t, dlp_metadata_t *);
template bool reorderAndCacheWeights<int8_t>(Key_matmul, const void *, void *&,
        int, int, int, char, char, char, get_reorder_buff_size_func_ptr,
        reorder_func_ptr<int8_t>, int, size_t, dlp_metadata_t *);
template bool reorderAndCacheWeights<uint16_t>(Key_matmul, const void *,
        void *&, int, int, int, char, char, char,
        get_reorder_buff_size_func_ptr, reorder_func_ptr<uint16_t>, int, size_t,
        dlp_metadata_t *);

template <typename T>
bool reorderAndCacheWeightsSymQuant(Key_matmul key, const void *weights,
        void *&reorder_weights, const int k, const int n, const int ldb,
        const char order, const char trans, char mem_format_b,
        get_reorder_buf_size_sym_quant_func_ptr get_reorder_buf_size,
        reorder_sym_quant_func_ptr<T> reorder_func, dlp_metadata_t *symq_meta,
        int weight_cache_type, size_t wei_buffer_capacity_bytes) {

    lru_cache_t<Key_matmul, void *> &matmul_weight_cache
            = get_aocl_symquant_weight_cache();
    std::mutex &weight_cache_mutex = get_aocl_symquant_weight_cache_mutex();

    if (mem_format_b == 'r') {
        // Sentinel insert honours weight_cache_type.
        if (weight_cache_type != 0) { matmul_weight_cache.add(key, nullptr); }
        reorder_weights = const_cast<void *>(weights);
        return true;
    }

    if (weight_cache_type == 0) {
        apilog_verbose(
                "[AOCL.reorder symquant] WEIGHT_CACHE_DISABLE — "
                "out-of-place reorder for s8 weights (GEMM = s8s8_sym_quant)");
        size_t b_reorder_buf_siz_req
                = get_reorder_buf_size(order, trans, 'B', k, n, symq_meta);
        size_t alignment = 64;
        size_t reorder_size
                = (b_reorder_buf_siz_req + alignment - 1) & ~(alignment - 1);
        reorder_weights = (T *)zendnnl_aligned_alloc(alignment, reorder_size);
        if (!reorder_weights) {
            apilog_error(
                    "AOCL sym_quant reorder weights: aligned_alloc failed");
            return false;
        }
        reorder_func(order, trans, 'B', (T *)weights, (T *)reorder_weights, k,
                n, ldb, symq_meta);
    } else if (weight_cache_type == 1) {
        std::lock_guard<std::mutex> lock(weight_cache_mutex);
        void *cached_ptr = nullptr;
        bool found_obj = matmul_weight_cache.try_get(key, cached_ptr);
        if (!found_obj) {
            if (aocl_refuse_reorder_from_mutated(
                        weights, "reorderAndCacheWeightsSymQuant WC=1")) {
                reorder_weights = const_cast<void *>(weights);
                return false;
            }
            apilog_verbose(
                    "[AOCL.reorder symquant MISS] weight cache miss — packing");
            size_t b_reorder_buf_siz_req
                    = get_reorder_buf_size(order, trans, 'B', k, n, symq_meta);
            size_t alignment = 64;
            size_t reorder_size = (b_reorder_buf_siz_req + alignment - 1)
                    & ~(alignment - 1);
            reorder_weights
                    = (T *)zendnnl_aligned_alloc(alignment, reorder_size);
            reorder_func(order, trans, 'B', (T *)weights, (T *)reorder_weights,
                    k, n, ldb, symq_meta);
            matmul_weight_cache.add(key, reorder_weights);
        } else {
            // See reorderAndCacheWeights: nullptr means a prior prepack or
            // in-place path made the caller's weight buffer the reordered buffer.
            if (cached_ptr == nullptr) {
                apilog_verbose(
                        "[AOCL.reorder symquant HIT] cached "
                        "(reusing user buffer)");
                reorder_weights = const_cast<void *>(weights);
            } else {
                apilog_verbose("[AOCL.reorder symquant HIT] cached");
                reorder_weights = cached_ptr;
            }
        }
    }
    // In-place reordering for the sym_quant path. Mirrors the standard
    // reorderAndCacheWeights in-place branch: reorder into a temporary
    // buffer, memcpy the result back into the user's weight buffer, and
    // record the reorder by adding @c nullptr to the cache (the user buffer
    // itself holds the reordered bytes). On the fall-back path (reorder
    // doesn't fit in the user's buffer) the cache stores the actual reorder
    // buffer just like the out-of-place branch.
    else if (weight_cache_type == 2) {
        std::lock_guard<std::mutex> lock(weight_cache_mutex);
        void *cached_ptr = nullptr;
        if (matmul_weight_cache.try_get(key, cached_ptr)) {
            if (cached_ptr == nullptr) {
                apilog_verbose(
                        "[AOCL.reorder symquant HIT] cached in-place "
                        "(reusing user buffer)");
                reorder_weights = const_cast<void *>(weights);
            } else {
                apilog_verbose(
                        "[AOCL.reorder symquant HIT] cached in-place "
                        "(fall-back out-of-place buffer)");
                reorder_weights = cached_ptr;
            }
            return true;
        }

        if (aocl_refuse_reorder_from_mutated(
                    weights, "reorderAndCacheWeightsSymQuant WC=2")) {
            reorder_weights = const_cast<void *>(weights);
            return false;
        }

        size_t b_reorder_buf_siz_req
                = get_reorder_buf_size(order, trans, 'B', k, n, symq_meta);
        // See reorderAndCacheWeights for the rationale -- two-part gate:
        // (1) blocked size equals the plain k*n size (old library's
        //     WEIGHT_CACHE_INPLACE check), and
        // (2) plain_size is already 64-byte aligned so the user's
        //     allocation is large enough to absorb any SIMD overscan the
        //     AOCL kernel may perform on the blocked layout.
        size_t plain_size
                = static_cast<size_t>(k) * static_cast<size_t>(n) * sizeof(T);
        size_t alignment = 64;
        size_t reorder_size
                = (b_reorder_buf_siz_req + alignment - 1) & ~(alignment - 1);

        // The memcpy below writes the FULL blocked size, so a caller-declared
        // capacity that covers it keeps the int8 compensation row at exactly
        // the offset the sym-quant GEMM reads it from -- inside the caller's
        // buffer.  Undeclared, this reduces to the historical equality.
        // Contiguity, as the custom-kernel pack requires for the same
        // reason: the write-back below is a flat memcpy of the blocked
        // image, so a strided view (ldb beyond the minor dim) would have
        // its padding or its neighbouring rows overwritten.  `plain_size`
        // is computed from the LOGICAL k*n and cannot see that.
        const bool inplace_layout_ok = (ldb == ((trans == 't') ? k : n));
        if (inplace_layout_ok
                && wei_inplace_fits(b_reorder_buf_siz_req, reorder_size,
                        plain_size, wei_buffer_capacity_bytes)) {
            apilog_info("AOCL sym_quant reorder weights WEIGHT_CACHE_IN_PLACE");
            T *interim = (T *)zendnnl_aligned_alloc(alignment, reorder_size);
            if (!interim) {
                apilog_error(
                        "AOCL sym_quant in-place reorder: aligned_alloc "
                        "failed, "
                        "falling back to out-of-place");
                reorder_weights
                        = (T *)zendnnl_aligned_alloc(alignment, reorder_size);
                if (!reorder_weights) { return false; }
                reorder_func(order, trans, 'B', (T *)weights,
                        (T *)reorder_weights, k, n, ldb, symq_meta);
                matmul_weight_cache.add(key, reorder_weights);
                return true;
            }
            reorder_func(order, trans, 'B', (T *)weights, interim, k, n, ldb,
                    symq_meta);
            weight_rewrite_guard rewrite_guard;
            std::memcpy(const_cast<void *>(weights), interim,
                    b_reorder_buf_siz_req);
            zendnnl_aligned_free(interim);
            reorder_weights = const_cast<void *>(weights);
            // See reorderAndCacheWeights: nullptr means the user buffer holds
            // the reordered bytes and must remain associated with this cache
            // entry while the buffer is reused.
            matmul_weight_cache.add(key, nullptr);
            // Raw weights gone: only this key may be served from the buffer.
            aocl_mark_weight_buffer_mutated(weights);
        } else {
            // Name the failing precondition and show the numbers.  There are
            // THREE ways to land here and the old text asserted one of them,
            // which sent every investigation after the wrong quantity: a
            // framework that has padded correctly and is still being refused
            // needs to know whether its capacity never arrived, arrived too
            // small, or was discarded because the weight is strided.
            apilog_info(
                    "AOCL sym_quant reorder weights WEIGHT_CACHE_IN_PLACE "
                    "falling back to out-of-place: ",
                    (!inplace_layout_ok ? "weight is STRIDED (in-place needs a "
                                          "contiguous ldb)"
                                    : (wei_buffer_capacity_bytes == 0)
                                    ? "no capacity declared (assumed exactly "
                                      "k*n)"
                                    : "declared capacity is SHORT"),
                    " k=", k, " n=", n, " ldb=", ldb, " trans=", trans,
                    " plain=", plain_size,
                    " blocked_req=", b_reorder_buf_siz_req,
                    " needs=", reorder_size,
                    " declared=", wei_buffer_capacity_bytes);
            reorder_weights
                    = (T *)zendnnl_aligned_alloc(alignment, reorder_size);
            if (!reorder_weights) { return false; }
            reorder_func(order, trans, 'B', (T *)weights, (T *)reorder_weights,
                    k, n, ldb, symq_meta);
            matmul_weight_cache.add(key, reorder_weights);
        }
    }
    return true;
}

template bool reorderAndCacheWeightsSymQuant<int8_t>(Key_matmul, const void *,
        void *&, int, int, int, char, char, char,
        get_reorder_buf_size_sym_quant_func_ptr,
        reorder_sym_quant_func_ptr<int8_t>, dlp_metadata_t *, int, size_t);

void woqReorderAndCacheWeightsAocl(Key_matmul key, const int8_t *weights,
        void *&reorder_weights, const int k, const int n, const int ldb,
        const bool is_weights_const, const char order, const char trans,
        char mem_format_b, const matmul_quantization_params_t &quant_params,
        data_type_t wei_dt, int weight_cache_type,
        dlp_metadata_t *reorder_metadata) {
    // WOQ always converts 4-bit weights to bf16 before reordering, so the
    // reordered buffer is strictly larger than the caller's 4-bit weight
    // buffer. In-place caching is therefore not feasible for the WOQ path; the
    // caller (run_dlp) downgrades weight_cache_type == 2 to 1 before invoking
    // this function so the cache, allocation and cleanup logic all stay
    // consistent.
    lru_cache_t<Key_matmul, void *> &matmul_weight_cache_woq
            = get_aocl_woq_weight_cache();
    std::mutex &woq_cache_mutex = get_aocl_woq_weight_cache_mutex();

    bool is_transposed = (trans == 't');

    // Use lock guard to protect the entire check-compute-cache operation
    std::lock_guard<std::mutex> lock(woq_cache_mutex);
    // Short-circuit: only consult (and timestamp-bump) the cache when weights
    // are const. When !is_weights_const the value is recomputed regardless, so
    // skipping the lookup preserves the original no-bump behavior of that path.
    void *cached_woq = nullptr;
    bool found_obj = is_weights_const
            && matmul_weight_cache_woq.try_get(key, cached_woq);

    if (!found_obj) {
        apilog_verbose(
                "[AOCL.reorder WOQ MISS] simulated WOQ reorder "
                "(weight_cache_type=",
                weight_cache_type, ")");
        size_t alignment = 64;
        size_t cvt_weights_size = (sizeof(bfloat16_t) * k * n + alignment - 1)
                & ~(alignment - 1);
        bfloat16_t *cvt_weights = (bfloat16_t *)zendnnl_aligned_alloc(
                alignment, cvt_weights_size);
        cvt_4bit_to_bf16(weights, cvt_weights, k, n, ldb, is_transposed, wei_dt,
                quant_params.wei_scale.buff, quant_params.wei_scale.dims,
                quant_params.wei_scale.dt, quant_params.wei_zp.buff,
                quant_params.wei_zp.dims, quant_params.wei_zp.dt);
        // After cvt_4bit_to_bf16, weights are in K×N layout (non-transposed), ldb_cvt = n
        int ldb_cvt = n;
        size_t b_reorder_buf_siz_req
                = aocl_get_reorder_buf_size_bf16bf16f32of32(
                        order, 'n', 'B', k, n, reorder_metadata);
        size_t reorder_size
                = (b_reorder_buf_siz_req + alignment - 1) & ~(alignment - 1);
        reorder_weights
                = (int16_t *)zendnnl_aligned_alloc(alignment, reorder_size);
        aocl_reorder_bf16bf16f32of32(order, 'n', 'B', (int16_t *)cvt_weights,
                (int16_t *)reorder_weights, k, n, ldb_cvt, reorder_metadata);
        zendnnl_aligned_free(cvt_weights);
        if (is_weights_const && weight_cache_type == 1) {
            // Create new entry
            matmul_weight_cache_woq.add(key, reorder_weights);
        }
    } else {
        apilog_verbose(
                "[AOCL.reorder WOQ HIT] simulated WOQ cache hit — "
                "reusing cached pack");
        reorder_weights = cached_woq;
    }
}

// b_quant_op.group_size for sym-quant reorder; 0 means one group over K.
static void init_w4a8_symq_meta(dlp_metadata_t &meta,
        dlp_quant_op_t &b_quant_op, int k, int sym_quant_group_size) {
    b_quant_op.quant_op_kind = DLP_QUANT_OP_QUANTIZE;
    b_quant_op.group_size = sym_quant_group_size > 0 ? sym_quant_group_size : k;
    meta.b_quant_op = &b_quant_op;
}

// Native W4A8: packed s4 -> aocl_reorder_s8s4s32os32 (separate LRU).
static void w4a8ReorderNativeS4(Key_matmul key, const int8_t *weights,
        void *&reorder_weights, const int k, const int n, const int ldb,
        const bool is_weights_const, const char order, const char trans,
        int weight_cache_type, int sym_quant_group_size) {
    std::lock_guard<std::mutex> lock(get_w4a8_native_reorder_cache_mutex());
    lru_cache_t<Key_matmul, void *> &cache = get_w4a8_native_reorder_cache();

    void *cached = nullptr;
    if (weight_cache_type == 1 && is_weights_const
            && cache.try_get(key, cached)) {
        apilog_verbose(
                "[W4A8.REORDER.S4 HIT] native s8s4 reorder cache hit — "
                "reusing cached pack");
        reorder_weights = cached;
        return;
    }

    apilog_verbose(
            "[W4A8.REORDER.S4 MISS] native s8s4 reorder "
            "(weight_cache_type=",
            weight_cache_type, " K=", k, " N=", n, ")");

    dlp_metadata_t symq_meta = {};
    dlp_quant_op_t symq_b_quant_op = {};
    init_w4a8_symq_meta(symq_meta, symq_b_quant_op, k, sym_quant_group_size);

    // Size query returns 0 on unsupported ISA or invalid group size.
    const size_t b_reorder_buf_siz_req = aocl_get_reorder_buf_size_s8s4s32os32(
            order, trans, 'B', k, n, &symq_meta);
    if (b_reorder_buf_siz_req == 0) {
        apilog_error(
                "[W4A8.REORDER.S4] aocl_get_reorder_buf_size_s8s4s32os32 "
                "returned 0 (unsupported ISA or group size); group_size=",
                symq_b_quant_op.group_size, " K=", k);
        reorder_weights = nullptr;
        return;
    }

    const size_t alignment = 64;
    const size_t reorder_size
            = (b_reorder_buf_siz_req + alignment - 1) & ~(alignment - 1);
    int8_t *buf = static_cast<int8_t *>(
            zendnnl_aligned_alloc(alignment, reorder_size));
    if (!buf) {
        apilog_error("[W4A8.REORDER.S4] failed to allocate reorder weights");
        reorder_weights = nullptr;
        return;
    }

    // Packed s4 reorder is in-place; transB n/t both OK.
    apilog_verbose("Calling aocl_reorder_s8s4s32os32");
    aocl_reorder_s8s4s32os32(
            order, trans, 'B', weights, buf, k, n, ldb, &symq_meta);

    reorder_weights = buf;
    if (is_weights_const && weight_cache_type == 1) { cache.add(key, buf); }
}

// W4A8 aocl_dlp: s4->s8 + sym-quant reorder; blocked DLP delegates native s4.
void w4a8ReorderAndCacheWeightsAocl(Key_matmul key, const int8_t *weights,
        void *&reorder_weights, const int k, const int n, const int ldb,
        const bool is_weights_const, const char order, const char trans,
        data_type_t wei_dt, data_type_t src_dt, int weight_cache_type,
        int sym_quant_group_size, matmul_algo_t algo) {
    lru_cache_t<Key_matmul, void *> &matmul_weight_cache_w4a8
            = get_w4a8_reorder_blocked_cache();
    std::mutex &w4a8_cache_mutex = get_w4a8_reorder_blocked_cache_mutex();

    bool is_transposed = (trans == 't');

    if (w4a8_uses_native_s4(algo)) {
        if (wei_dt != data_type_t::s4) {
            apilog_error(
                    "[AOCL.reorder W4A8] aocl_dlp_blocked requires s4 weights");
            reorder_weights = nullptr;
            return;
        }
        w4a8ReorderNativeS4(key, weights, reorder_weights, k, n, ldb,
                is_weights_const, order, trans, weight_cache_type,
                sym_quant_group_size);
        return;
    }

    if (wei_dt != data_type_t::s4) {
        apilog_error("[AOCL.reorder W4A8] simulated path requires s4 weights");
        reorder_weights = nullptr;
        return;
    }
    if (src_dt != data_type_t::s8) {
        apilog_error(
                "[AOCL.reorder W4A8] supports only s8 source; "
                "src_dt is unsupported");
        reorder_weights = nullptr;
        return;
    }

    // A call that disabled caching (0) reads neither cache below: a weight
    // rewritten at the same address is converted and reordered again.
    // The plain-s8 entry holds the s4->s8 widening, so it is only reusable
    // for const weights.
    const bool read_cache = weight_cache_type != 0;

    // Check plain-s8 cache before blocked lock.
    int8_t *cvt_weights = nullptr;
    bool own_cvt_buf = false;
    if (is_weights_const && read_cache) {
        auto &plain_cache = get_w4a8_plain_cache();
        auto &plain_mtx = get_w4a8_plain_cache_mutex();
        std::lock_guard<std::mutex> plain_lock(plain_mtx);
        void *plain_hit = nullptr;
        if (plain_cache.try_get(key, plain_hit) && plain_hit != nullptr) {
            cvt_weights = static_cast<int8_t *>(plain_hit);
            apilog_verbose(
                    "[W4A8.REORDER] plain HIT — using cached plain s8 "
                    "(K=",
                    k, " N=", n, ")");
        }
    }

    std::lock_guard<std::mutex> lock(w4a8_cache_mutex);
    void *cached_w4a8 = nullptr;
    bool found_obj = is_weights_const && read_cache
            && matmul_weight_cache_w4a8.try_get(key, cached_w4a8);

    if (!found_obj) {
        apilog_verbose(
                "[W4A8.REORDER MISS] blocked reorder cache miss "
                "(weight_cache_type=",
                weight_cache_type, ", src_dt=", static_cast<int>(src_dt), ")");
        size_t alignment = 64;

        if (cvt_weights == nullptr) {
            apilog_verbose(
                    "[W4A8.REORDER] plain MISS — allocating temp s4→s8 "
                    "(K=",
                    k, " N=", n, ")");
            size_t cvt_weights_size = (sizeof(int8_t) * k * n + alignment - 1)
                    & ~(alignment - 1);
            cvt_weights = (int8_t *)zendnnl_aligned_alloc(
                    alignment, cvt_weights_size);
            if (!cvt_weights) {
                apilog_error(
                        "[W4A8.REORDER] failed to allocate convert weights");
                reorder_weights = nullptr;
                return;
            }
            cvt_s4_to_s8(weights, cvt_weights, k, n, ldb, is_transposed);
            own_cvt_buf = true;
        }

        // Full convert -> K×n row-major (ldb=n).
        const int ldb_cvt = n;
        const char trans_cvt = 'n';

        size_t b_reorder_buf_siz_req = 0;
        size_t reorder_size = 0;
        // Carry the B-side quantization group size through dlp_metadata_t's
        // b_quant_op (new AOCL DLP reorder API); the standalone
        // DLP_SYMM_STAT_QUANT struct was removed.
        dlp_metadata_t symq_meta = {};
        dlp_quant_op_t symq_b_quant_op = {};
        init_w4a8_symq_meta(
                symq_meta, symq_b_quant_op, k, sym_quant_group_size);
        b_reorder_buf_siz_req = aocl_get_reorder_buf_size_s8s8s32os32_sym_quant(
                order, trans_cvt, 'B', k, n, &symq_meta);
        reorder_size
                = (b_reorder_buf_siz_req + alignment - 1) & ~(alignment - 1);
        reorder_weights
                = (int8_t *)zendnnl_aligned_alloc(alignment, reorder_size);
        if (!reorder_weights) {
            apilog_error("[W4A8.REORDER] failed to allocate reorder weights");
            if (own_cvt_buf) zendnnl_aligned_free(cvt_weights);
            reorder_weights = nullptr;
            return;
        }
        apilog_verbose("Calling aocl_reorder_s8s8s32os32_sym_quant");
        aocl_reorder_s8s8s32os32_sym_quant(order, trans_cvt, 'B', cvt_weights,
                (int8_t *)reorder_weights, k, n, ldb_cvt, &symq_meta);
        if (own_cvt_buf) zendnnl_aligned_free(cvt_weights);

        if (is_weights_const && weight_cache_type == 1) {
            matmul_weight_cache_w4a8.add(key, reorder_weights);
        }
    } else {
        apilog_verbose(
                "[W4A8.REORDER HIT] blocked reorder cache hit — "
                "reusing cached pack");
        reorder_weights = cached_w4a8;
    }
}

void run_dlp(char layout, char transA, char transB, int M, int N, int K,
        float alpha, float beta, int lda, int ldb, int ldc, char mem_format_a,
        char mem_format_b, const void *A, const void *B, void *C,
        const matmul_data_types &dtypes, const matmul_params &lowoha_param,
        const void *bias, zendnnl::common::matmul_algo_t kernel,
        bool is_weights_const) {

    bool is_weight_blocked = false;
    void *reordered_mem = nullptr;
    bool simulated_woq_free_buff = false;
    // Capture caller-supplied prepacking before runtime reorder changes the
    // format marker. U8-source prepacks append the weight-sum buffer; runtime
    // reorders do not.
    const bool weights_prepacked = (mem_format_b == 'r');
    matmul_config_t &matmul_config = matmul_config_t::instance();
    int32_t weight_cache_type
            = effective_weight_cache_type(lowoha_param.weight_cache_type);

    // Grouped AUTO mixed-in-place mode keeps the process WC at 2, but in that
    // mode exactly ONE layout may mutate the weight buffer in place: the
    // full-weight (prompt) AOCL reorder.  That is safe because it runs LAST —
    // cross-warm first packs every decode layout (CK pack, AOCL per-tile)
    // OUT-OF-PLACE from the RAW weights, so by the time the full-weight reorder
    // mutates the buffer nothing else still needs the raw bytes.
    //
    // Which dtypes may BE that mutator comes down to which have an
    // in-place-safe pre-warm.  bf16 always does.  int8 does once the caller
    // declares a writable extent: `wei_buffer_capacity_bytes` lifts the exact
    // assumption ("a weight buffer is exactly K*N") that used to leave no room
    // for its compensation row, and a declared weight then takes the same
    // cross-warm-then-mutate ordering bf16 takes (`mixed_inplace_for_wei` in
    // prepack.cpp).
    //
    // f16 is deliberately NOT exempted here even though it IS an in-place
    // family under mixed mode.  Its mutation is performed by the PREPACK
    // warmer, which calls the reorder directly with
    // `warm_wct_for_full_weight(...)` and never comes through here, and mixed
    // mode requires PREPACK.  A runtime lookup downgraded to WC=1 still serves
    // that warmed entry correctly -- the WC=1 hit branch reuses the caller's
    // buffer on the `nullptr` sentinel -- and a miss on an already-mutated
    // buffer fails closed in `aocl_refuse_reorder_from_mutated`.  Exempting
    // f16 by dtype alone would instead admit a CK-REFUSED f16, which prepack
    // deliberately left on the unlocked out-of-place path: a concurrent caller
    // that skipped the in-flight warm via `already_warmed()` could then
    // rewrite the buffer in place here while the first caller is still
    // reading it as raw.
    //
    // Everything else is forced out-of-place here.  f32, for one, has no warmer
    // at all, so leaving it at WC=2 would let this reorder mutate the buffer
    // lazily at runtime, after which a later / concurrent out-of-place reorder
    // of the SAME buffer would read corrupted bytes.
    //
    // Gated on is_grp_auto_mixed_inplace_active() (process WC==2 AND the grouped
    // AUTO mixed flag, which only the grouped dispatcher sets), so this is INERT
    // for single matmul / BMM and for pinned WC=2 -- none of those set the mixed
    // flag, so the branch never fires for them.
    // A DECLARED writable capacity is what licenses int8 to mutate, so it
    // exempts a weight from this downgrade -- but it must NOT exempt f16.
    // Whether an f16 weight may be mutated is decided per call by
    // `ck_eligible_f16` in prepack, and a CK-REFUSED f16 is deliberately left
    // on the unlocked out-of-place path.  Letting a declared capacity keep
    // WC=2 here would hand that refused call the lazy in-place rewrite anyway,
    // which is the same race the dtype exemption had.  f16's mutation is
    // performed by the prepack warmer, never here, so forcing WC=1 costs
    // nothing: the warmed entry is still served through the WC=1 hit branch.
    const bool capacity_may_license = lowoha_param.wei_buffer_capacity_bytes > 0
            && dtypes.wei != data_type_t::f16;
    if (weight_cache_type == 2 && dtypes.wei != data_type_t::bf16
            && !capacity_may_license && is_grp_auto_mixed_inplace_active()) {
        weight_cache_type = 1;
    }

    // The guard above is conditioned on the grouped-AUTO mixed flag, which the
    // dispatcher clears WITHOUT downgrading WC on the pinned-ALGO branch.  A
    // pinned ALGO at the default WC=2 therefore reaches here with int8 still
    // eligible for in-place, leaving the generic reorder-size equality test as
    // the only thing between it and a mutated weight buffer.  Sym-quant happens
    // to fail that test (its blocked layout carries a compensation row, so it
    // is larger than plain) but the plain s8 blocked layout carries no such
    // guarantee, and that is the layout an asymmetric int8 call reorders into.
    //
    // Mutating B is only safe if nothing later re-derives from the raw bytes.
    // Zero-point compensation does exactly that: it sums the weight columns of
    // B, and it is only computed once and reused when it is cacheable, i.e.
    // `wei_zp == 0 && is_weights_const && get_zp_comp_cache()` (see the
    // `is_cacheable` test at the compensation site below).  When it is NOT
    // cacheable it is recomputed from B on every call, so call 2+ would sum
    // over reordered bytes and produce wrong output with no error raised.
    //
    // Keyed on buffer presence rather than the decoded values, which are read
    // further down: refusing in-place for a zero-point buffer that holds zero
    // is merely conservative, whereas reading the values this early would
    // duplicate the decode.  Scoped to int8 so single-matmul and BMM callers
    // keep in-place wherever it is provably safe.
    if (weight_cache_type == 2 && dtypes.wei == data_type_t::s8) {
        const auto &qp = lowoha_param.quant_params;
        const bool zp_comp_needed
                = (qp.src_zp.buff != nullptr || qp.wei_zp.buff != nullptr);
        const bool zp_comp_cacheable = (qp.wei_zp.buff == nullptr)
                && is_weights_const && matmul_config.get_zp_comp_cache();
        if (zp_comp_needed && !zp_comp_cacheable) {
            weight_cache_type = 1;
            static std::atomic<bool> s_int8_inplace_refused {false};
            if (!s_int8_inplace_refused.exchange(
                        true, std::memory_order_relaxed)) {
                apilog_warning(
                        "[AOCL.WEIGHT_CACHE] int8 weight_cache_type=2 "
                        "(in-place) refused: zero-point compensation must be "
                        "re-derived from the raw weights on later calls "
                        "(wei_zp set, non-const weights, or "
                        "ZENDNNL_ZP_COMP_CACHE=0), which an in-place reorder "
                        "would corrupt.  Using out-of-place for this call; "
                        "kernel selection unchanged.");
            }
        }
    }

    size_t run_src_scale_nelems
            = get_num_elements(lowoha_param.quant_params.src_scale.dims);

    const bool src_scale_sym_quant = src_scale_selects_sym_quant(
            lowoha_param.quant_params, run_src_scale_nelems, M, N);

    // s8×s8 sym_quant uses a distinct blocked weight layout.  Fired by a
    // non-scalar src scale (per-token {M}/{M,1} or per-group {M,G}); B-side
    // group_size comes from wei {G,N} via sym_quant_group_size, so
    // per-token src + per-group wei is valid.  bf16/f32 src still runs
    // bf16s8/f32s8 GEMMs with standard s8 blocked weights + a_pre/a_post.
    const bool is_s8_sym_quant_scales = dtypes.wei == data_type_t::s8
            && !lowoha_param.quant_params.src_zp.buff && src_scale_sym_quant
            && (dtypes.dst == data_type_t::f32
                    || dtypes.dst == data_type_t::bf16)
            && dtypes.src == data_type_t::s8;

    // Packed s4 weights with the same per-group (or per-token) source scales.
    // Distinct from W4A8: that path requires a bf16 destination.  GGML Q4_0
    // keeps nibbles and lands here for an f32 (or non-W4A8 bf16) destination.
    const bool is_s4_sym_quant_scales = dtypes.wei == data_type_t::s4
            && !lowoha_param.quant_params.src_zp.buff && src_scale_sym_quant
            && (dtypes.dst == data_type_t::f32
                    || dtypes.dst == data_type_t::bf16)
            && dtypes.src == data_type_t::s8;

    // W4A8: s4 wei + dynamic-quant s8 src. Used to skip WOQ s4 reorder below.
    const bool is_w4a8 = (kernel == zendnnl::common::matmul_algo_t::aocl_dlp
                                 || kernel
                                         == zendnnl::common::matmul_algo_t::
                                                 aocl_dlp_blocked)
            && is_w4a8_config(lowoha_param);

    // W4A8 aocl_dlp reports s8 B; blocked DLP keeps packed s4.
    // Caller-prepacked native s8s4 (mem_format_b='r') must use blocked DLP.
    matmul_algo_t w4a8_algo = matmul_algo_t::none;
    if (is_w4a8) {
        w4a8_algo = (mem_format_b == 'r') ? matmul_algo_t::aocl_dlp_blocked
                                          : w4a8_algo_for(kernel);
    }
    matmul_data_types dtypes_for_postop = dtypes;
    if (is_w4a8 && w4a8_algo == matmul_algo_t::aocl_dlp) {
        dtypes_for_postop.wei = data_type_t::s8;
    }

    // Paths that share one metadata object across reorder + GEMM so DLP sees
    // identical hints/post-op wiring on both calls:
    //   * bf16×bf16 and WOQ (bf16 src × s4/u4)
    //   * INT8 pure (u8/s8 src × s8 wei), excluding s8×s8 sym-quant
    // A column tile opts out: the hints describe a whole-weight reorder
    // feeding a full-team GEMM, and a tile is reordered and multiplied by one
    // thread.  Gating the shared predicate covers the key, the reorder
    // metadata and the GEMM metadata in one place, so a tile is unhinted on
    // every side and matches what the per-tile warm-pack builds.
    const bool uses_unified_dlp_metadata = !lowoha_param.wei_is_column_tile
            && aocl_uses_unified_dlp_metadata(
                    dtypes.src, dtypes.wei, is_s8_sym_quant_scales);

    // Storage the hints hang off; dlp_fallback_md is only used when
    // dlp_base_md is null and there is nothing else to attach them to.
    dlp_gemm_hints_t dlp_hints {};
    dlp_metadata_t dlp_fallback_md {};
    const bool dlp_hints_active = uses_unified_dlp_metadata
            && aocl_dlp_hints_metadata(/*postop_md=*/nullptr, dlp_hints,
                       dlp_fallback_md, lowoha_param.num_threads)
                    != nullptr;

    // Sym-quant blocked cache keys include group_size.
    size_t cache_extra_hash = 0;
    if (is_s8_sym_quant_scales || is_s4_sym_quant_scales) {
        cache_extra_hash = std::hash<int64_t> {}(
                sym_quant_group_size(lowoha_param.quant_params, M, N, K));
    }
    // Only folded when hints are live, so unhinted keys stay byte-identical to
    // the ones the group-matmul warm-pack builds.
    if (dlp_hints_active) {
        cache_extra_hash = zendnnl::common::hash_combine(
                cache_extra_hash, dlp_hints.m_hint);
        cache_extra_hash = zendnnl::common::hash_combine(
                cache_extra_hash, dlp_hints.nt_hint);
    }
    Key_matmul cache_key(transB == 't', K, N, ldb, B,
            static_cast<uint32_t>(matmul_algo_t::aocl_dlp_blocked),
            cache_extra_hash);

    // Compute zero-point compensation for INT8 (with caching for 1D case)
    //
    // This MUST run BEFORE the weight reorder below. The compensation term is
    // derived from the ORIGINAL plain-layout weights B (zp_comp[n] =
    // -src_zp * sum(weights[:, n])). Under WEIGHT_CACHE=2 the reorder can mutate
    // B in place (see reorderAndCacheWeights in-place branch), replacing the
    // plain weights with the blocked layout. Computing the compensation after
    // that would sum over reordered bytes and produce wildly wrong output
    //
    // TODO: two below paths will fail and not yet covered by the
    // gtest (test_weight_cache_inplace.cpp):
    //   (a) Asymmetric weights (wei_zp != 0): the 2D "both" compensation
    //       recomputes the weight column-sums from B on every call and is never
    //       cached, so under WEIGHT_CACHE=2 call 2+ reads the in-place-mutated
    //       weights. Hoisting it here fixes the first call, but reuse still needs
    //       compensation cached (or the plain weights preserved).
    //   (b) ZP-comp caching disabled (ZENDNNL_ZP_COMP_CACHE=0) + the 1D case: the
    //       compensation is recomputed every call, again reading the mutated
    //       buffer on call 2+.

    int32_t *zp_comp_acc = nullptr;
    int zp_comp_ndim = 0;
    int32_t src_zp = 0;
    int32_t wei_zp = 0;
    const int32_t *reorder_colsum = nullptr;
    int32_t colsum_neg_src_zp = 0;
    bool is_int8 = dtypes.wei == data_type_t::s8;
    if (is_int8) {
        // Extract zero-point values
        if (lowoha_param.quant_params.src_zp.buff
                && dtypes.src != data_type_t::bf16
                && dtypes.src != data_type_t::f32) {
            src_zp = read_and_cast<int32_t>(
                    lowoha_param.quant_params.src_zp.buff,
                    lowoha_param.quant_params.src_zp.dt);
        }
        if (lowoha_param.quant_params.wei_zp.buff) {
            wei_zp = read_and_cast<int32_t>(
                    lowoha_param.quant_params.wei_zp.buff,
                    lowoha_param.quant_params.wei_zp.dt);
        }

        // Compute or retrieve cached zero-point compensation
        if (src_zp != 0 || wei_zp != 0) {
            const int32_t *prepacked_colsum = nullptr;
            if (weights_prepacked && src_zp != 0
                    && dtypes.src == data_type_t::u8) {
                const size_t colsum_off
                        = static_quant_colsum_offset('r', transB, K, N);
                prepacked_colsum = reinterpret_cast<const int32_t *>(
                        static_cast<const int8_t *>(B) + colsum_off);
            }

            if (prepacked_colsum && wei_zp == 0) {
                reorder_colsum = prepacked_colsum;
                colsum_neg_src_zp = -src_zp;
                apilog_info(
                        "INT8 ZP compensation: prepacked colsum path, src_zp=",
                        src_zp, ", neg_src_zp=", colsum_neg_src_zp);
            } else {
                zp_comp_acc = cache_or_compute_zp_compensation(cache_key, M, N,
                        K, A, B, src_zp, wei_zp, transA == 't', transB == 't',
                        lda, ldb, dtypes.src, is_weights_const,
                        weight_cache_type, zp_comp_ndim, prepacked_colsum);

                if (zp_comp_acc) {
                    bool is_cacheable = (wei_zp == 0 && is_weights_const
                            && weight_cache_type != 0
                            && matmul_config.get_zp_comp_cache());
                    apilog_info("INT8 ZP compensation: src_zp=", src_zp,
                            ", wei_zp=", wei_zp, ", ndim=", zp_comp_ndim,
                            ", cacheable=", (is_cacheable ? "yes" : "no"));
                }
            }
        }
    }

    // Base metadata: bias, post-ops and quantization. Built before the reorder
    // so the same dlp_metadata_t flows through reorder (when applicable) and
    // the GEMM dispatch below. May be null when the call has none of those.
    dlp_metadata_t *dlp_base_md = create_dlp_post_op(lowoha_param, bias,
            dtypes_for_postop, N, K, M, zp_comp_acc, zp_comp_ndim, kernel, B,
            is_weights_const, reorder_colsum, colsum_neg_src_zp, w4a8_algo);

    // What the GEMM gets: dlp_base_md with gemm_hints attached on the paths
    // that support them, otherwise dlp_base_md untouched.
    dlp_metadata_t *dlp_exec_md = uses_unified_dlp_metadata
            ? aocl_dlp_hints_metadata(dlp_base_md, dlp_hints, dlp_fallback_md,
                      lowoha_param.num_threads)
            : dlp_base_md;

    // What the reorder gets: the same object as the GEMM, but only once hints
    // are actually attached -- an unhinted reorder must stay unhinted.
    dlp_metadata_t *dlp_reorder_md
            = (dlp_exec_md && dlp_exec_md->gemm_hints) ? dlp_exec_md : nullptr;

    // AOCL blocked kernel reordering for 2D MatMul
    if (kernel == zendnnl::common::matmul_algo_t::aocl_dlp_blocked
            && is_weights_const && !is_w4a8) {
        //call reorder and cache function
        bool blocked_flag = false;
        if (lowoha_param.dtypes.wei == data_type_t::f32) {
            blocked_flag = reorderAndCacheWeights<float>(cache_key, B,
                    reordered_mem, K, N, ldb, 'r', transB, mem_format_b,
                    aocl_get_reorder_buf_size_f32f32f32of32,
                    aocl_reorder_f32f32f32of32, weight_cache_type,
                    lowoha_param.wei_buffer_capacity_bytes,
                    uses_unified_dlp_metadata ? dlp_reorder_md : nullptr);
        } else if (lowoha_param.dtypes.wei == data_type_t::bf16) {
            blocked_flag = reorderAndCacheWeights<int16_t>(cache_key, B,
                    reordered_mem, K, N, ldb, 'r', transB, mem_format_b,
                    aocl_get_reorder_buf_size_bf16bf16f32of32,
                    aocl_reorder_bf16bf16f32of32, weight_cache_type,
                    lowoha_param.wei_buffer_capacity_bytes,
                    uses_unified_dlp_metadata ? dlp_reorder_md : nullptr);
        } else if (lowoha_param.dtypes.wei == data_type_t::f16) {
            blocked_flag = reorderAndCacheWeights<uint16_t>(cache_key, B,
                    reordered_mem, K, N, ldb, 'r', transB, mem_format_b,
                    aocl_get_reorder_buf_size_f16f16f16of16,
                    aocl_reorder_f16f16f16of16, weight_cache_type,
                    lowoha_param.wei_buffer_capacity_bytes,
                    uses_unified_dlp_metadata ? dlp_reorder_md : nullptr);
        } else if (lowoha_param.dtypes.wei == data_type_t::s4
                && is_s4_sym_quant_scales) {
            // Packed s4 × s8 per-group.  Same sym-quant LRU and key as s8,
            // but the reorder reads nibble-packed B and writes the s8×s4
            // blocked image.  Not the bf16×s4 WOQ reorder below.
            const int64_t wei_grp
                    = sym_quant_group_size(lowoha_param.quant_params, M, N, K);
            dlp_metadata_t symq_meta = {};
            dlp_quant_op_t symq_b_quant_op = {};
            symq_b_quant_op.quant_op_kind = DLP_QUANT_OP_QUANTIZE;
            symq_b_quant_op.group_size = static_cast<int>(wei_grp);
            symq_meta.b_quant_op = &symq_b_quant_op;
            blocked_flag = reorderAndCacheWeightsSymQuant<int8_t>(cache_key, B,
                    reordered_mem, K, N, ldb, 'r', transB, mem_format_b,
                    aocl_get_reorder_buf_size_s8s4s32os32,
                    aocl_reorder_s8s4s32os32, &symq_meta, weight_cache_type,
                    lowoha_param.wei_buffer_capacity_bytes);
        } else if (lowoha_param.dtypes.wei == data_type_t::s4
                || lowoha_param.dtypes.wei == data_type_t::u4) {
            blocked_flag = reorderAndCacheWeights<int8_t>(cache_key, B,
                    reordered_mem, K, N, ldb, 'r', transB, mem_format_b,
                    aocl_get_reorder_buf_size_bf16s4f32of32,
                    aocl_reorder_bf16s4f32of32,
                    (weight_cache_type == 2) ? 1 : weight_cache_type,
                    lowoha_param.wei_buffer_capacity_bytes,
                    uses_unified_dlp_metadata ? dlp_reorder_md : nullptr);
        } else if (lowoha_param.dtypes.wei == data_type_t::s8) {
            if (is_s8_sym_quant_scales) {
                // B-side K-group size from wei {G,N}, independent of src
                // granularity (per-token src still uses this wei group size).
                const int64_t wei_grp = sym_quant_group_size(
                        lowoha_param.quant_params, M, N, K);
                // Carry the B-side quantization group size through dlp_metadata_t's
                // b_quant_op (new AOCL DLP reorder API); the standalone
                // DLP_SYMM_STAT_QUANT struct was removed.
                dlp_metadata_t symq_meta = {};
                dlp_quant_op_t symq_b_quant_op = {};
                symq_b_quant_op.quant_op_kind = DLP_QUANT_OP_QUANTIZE;
                symq_b_quant_op.group_size = static_cast<int>(wei_grp);
                symq_meta.b_quant_op = &symq_b_quant_op;
                blocked_flag = reorderAndCacheWeightsSymQuant<int8_t>(cache_key,
                        B, reordered_mem, K, N, ldb, 'r', transB, mem_format_b,
                        aocl_get_reorder_buf_size_s8s8s32os32_sym_quant,
                        aocl_reorder_s8s8s32os32_sym_quant, &symq_meta,
                        weight_cache_type,
                        lowoha_param.wei_buffer_capacity_bytes);
            } else if (lowoha_param.dtypes.src == data_type_t::s8
                    || lowoha_param.dtypes.src == data_type_t::bf16
                    || lowoha_param.dtypes.src == data_type_t::f32) {
                blocked_flag = reorderAndCacheWeights<int8_t>(cache_key, B,
                        reordered_mem, K, N, ldb, 'r', transB, mem_format_b,
                        aocl_get_reorder_buf_size_s8s8s32os32,
                        aocl_reorder_s8s8s32os32, weight_cache_type,
                        lowoha_param.wei_buffer_capacity_bytes,
                        uses_unified_dlp_metadata ? dlp_reorder_md : nullptr);
            } else if (lowoha_param.dtypes.src == data_type_t::u8) {
                blocked_flag = reorderAndCacheWeights<int8_t>(cache_key, B,
                        reordered_mem, K, N, ldb, 'r', transB, mem_format_b,
                        aocl_get_reorder_buf_size_u8s8s32os32,
                        aocl_reorder_u8s8s32os32, weight_cache_type,
                        lowoha_param.wei_buffer_capacity_bytes,
                        uses_unified_dlp_metadata ? dlp_reorder_md : nullptr);
            }
        }
        if (blocked_flag) {
            is_weight_blocked = true;
            mem_format_b = 'r';
        } else if (lowoha_param.dtypes.wei == data_type_t::s4
                || lowoha_param.dtypes.wei == data_type_t::u4) {
            // AOCL DLP has no GEMM over raw 4-bit weights.
            log_error("[AOCL.run_dlp] 4-bit weight reorder failed");
            cleanup_dlp_post_op(dlp_base_md);
            return;
        }
    } else if (kernel == zendnnl::common::matmul_algo_t::aocl_dlp
            && (dtypes.wei == data_type_t::s4 || dtypes.wei == data_type_t::u4)
            && dtypes.src == data_type_t::bf16) {
        // WOQ expands the 4-bit input into a bf16-blocked layout, so the
        // reordered buffer cannot fit inside the caller's weight buffer.
        // Treat in-place caching the same as out-of-place caching for this path.
        //
        // bf16 src only: WOQ path; W4A8 (s8 src) is handled in the kernel section.
        int32_t woq_weight_cache_type
                = (weight_cache_type == 2) ? 1 : weight_cache_type;
        //call woq reorder and cache function
        woqReorderAndCacheWeightsAocl(cache_key, static_cast<const int8_t *>(B),
                reordered_mem, K, N, ldb, is_weights_const, 'r', transB,
                mem_format_b, lowoha_param.quant_params, dtypes.wei,
                woq_weight_cache_type,
                uses_unified_dlp_metadata ? dlp_reorder_md : nullptr);
        is_weight_blocked = true;
        mem_format_b = 'r';
        simulated_woq_free_buff
                = !is_weights_const || woq_weight_cache_type != 1;
    }

    if (dtypes.src == data_type_t::f32 && dtypes.wei == data_type_t::f32
            && dtypes.dst == data_type_t::f32) {
        aocl_gemm_f32f32f32of32(layout, transA, transB, M, N, K, alpha,
                static_cast<const float *>(A), lda, mem_format_a,
                is_weight_blocked ? (float *)reordered_mem
                                  : static_cast<const float *>(B),
                ldb, mem_format_b, beta, static_cast<float *>(C), ldc,
                dlp_base_md);
    }
    // WOQ s4 blocked path (bf16 activation, not W4A8 and not packed-s4
    // sym-quant).  GGML Q4_0 is s8 × s4 and must fall through to
    // aocl_gemm_s8s4s32of32 below.
    else if (dtypes.wei == data_type_t::s4
            && kernel == zendnnl::common::matmul_algo_t::aocl_dlp_blocked
            && !is_w4a8 && !is_s4_sym_quant_scales) {
        if (dtypes.dst == data_type_t::bf16) {
            aocl_gemm_bf16s4f32obf16(layout, transA, transB, M, N, K, alpha,
                    static_cast<const int16_t *>(A), lda, mem_format_a,
                    is_weight_blocked ? (int8_t *)reordered_mem
                                      : static_cast<const int8_t *>(B),
                    ldb, mem_format_b, beta, static_cast<int16_t *>(C), ldc,
                    dlp_base_md);
        } else if (dtypes.dst == data_type_t::f32) {
            aocl_gemm_bf16s4f32of32(layout, transA, transB, M, N, K, alpha,
                    static_cast<const int16_t *>(A), lda, mem_format_a,
                    is_weight_blocked ? (int8_t *)reordered_mem
                                      : static_cast<const int8_t *>(B),
                    ldb, mem_format_b, beta, static_cast<float *>(C), ldc,
                    dlp_base_md);
        } else {
            log_error("Unsupported data type for matmul");
        }
    }
    // U4 blocked AOCL-DLP kernel path (skip this path for non-blocked kernels)
    else if (dtypes.wei == data_type_t::u4
            && kernel == zendnnl::common::matmul_algo_t::aocl_dlp_blocked) {
        if (dtypes.dst == data_type_t::bf16) {
            aocl_gemm_bf16u4f32obf16(layout, transA, transB, M, N, K, alpha,
                    static_cast<const int16_t *>(A), lda, mem_format_a,
                    is_weight_blocked ? (uint8_t *)reordered_mem
                                      : static_cast<const uint8_t *>(B),
                    ldb, mem_format_b, beta, static_cast<int16_t *>(C), ldc,
                    dlp_base_md);
        } else if (dtypes.dst == data_type_t::f32) {
            aocl_gemm_bf16u4f32of32(layout, transA, transB, M, N, K, alpha,
                    static_cast<const int16_t *>(A), lda, mem_format_a,
                    is_weight_blocked ? (uint8_t *)reordered_mem
                                      : static_cast<const uint8_t *>(B),
                    ldb, mem_format_b, beta, static_cast<float *>(C), ldc,
                    dlp_base_md);
        } else {
            log_error("Unsupported data type for matmul");
        }
    }
    // W4A8: reorder s4->s8, sym_quant GEMM.
    else if (is_w4a8) {
        // Group size comes from wei scale {G,N}; src may be per-token.
        const int64_t wei_grp
                = sym_quant_group_size(lowoha_param.quant_params, M, N, K);
        const Key_matmul w4a8_cache_key(transB == 't', K, N, ldb, B,
                static_cast<uint32_t>(matmul_algo_t::aocl_dlp_blocked),
                std::hash<int64_t> {}(wei_grp));

        void *w4a8_reordered_mem = nullptr;
        const int32_t w4a8_weight_cache_type
                = (weight_cache_type == 2) ? 1 : weight_cache_type;
        const int w4a8_sym_group_size = static_cast<int>(wei_grp);
        const bool w4a8_prepacked_native
                = mem_format_b == 'r' && w4a8_uses_native_s4(w4a8_algo);
        if (mem_format_b == 'r' && !w4a8_prepacked_native) {
            log_error(
                    "[AOCL.run_dlp W4A8] prepacked W4A8 weights "
                    "(mem_format_b='r') "
                    "require aocl_dlp_blocked inner kernel; the "
                    "aocl_dlp path cannot consume native-prepacked blocked "
                    "s4");
            cleanup_dlp_post_op(dlp_base_md);
            return;
        }
        if (w4a8_prepacked_native) {
            // Reuse caller's native prepacked s8s4 buffer.
            w4a8_reordered_mem = const_cast<void *>(B);
        } else {
            w4a8ReorderAndCacheWeightsAocl(w4a8_cache_key,
                    static_cast<const int8_t *>(B), w4a8_reordered_mem, K, N,
                    ldb, is_weights_const, 'r', transB, dtypes.wei, dtypes.src,
                    w4a8_weight_cache_type, w4a8_sym_group_size, w4a8_algo);
        }
        if (w4a8_reordered_mem == nullptr) {
            apilog_error("[AOCL.run_dlp W4A8] weight reorder failed");
            cleanup_dlp_post_op(dlp_base_md);
            return;
        }

        if (dtypes.dst == data_type_t::f32 && w4a8_uses_native_s4(w4a8_algo)) {
            apilog_verbose("[W4A8.GEMM] native aocl_gemm_s8s4s32of32");
            aocl_gemm_s8s4s32of32(layout, transA, transB, M, N, K, alpha,
                    static_cast<const int8_t *>(A), lda, mem_format_a,
                    static_cast<const int8_t *>(w4a8_reordered_mem), ldb, 'r',
                    beta, static_cast<float *>(C), ldc, dlp_base_md);
        } else if (dtypes.dst == data_type_t::f32) {
            apilog_verbose(
                    "[W4A8.GEMM] simulated aocl_gemm_s8s8s32of32_sym_quant");
            apilog_info(
                    "[AOCL.run_dlp.SYM_GEMM] calling "
                    "aocl_gemm_s8s8s32of32_sym_quant (simulated W4A8) M=",
                    M, " K=", K, " N=", N);
            aocl_gemm_s8s8s32of32_sym_quant(layout, transA, transB, M, N, K,
                    alpha, static_cast<const int8_t *>(A), lda, mem_format_a,
                    static_cast<const int8_t *>(w4a8_reordered_mem), ldb, 'r',
                    beta, static_cast<float *>(C), ldc, dlp_base_md);
        } else if (dtypes.dst != data_type_t::bf16) {
            log_error(
                    "Unsupported output data type for W4A8; expected bf16 or "
                    "f32");
        } else if (w4a8_uses_native_s4(w4a8_algo)) {
            apilog_verbose("[W4A8.GEMM] native aocl_gemm_s8s4s32obf16");
            aocl_gemm_s8s4s32obf16(layout, transA, transB, M, N, K, alpha,
                    static_cast<const int8_t *>(A), lda, mem_format_a,
                    static_cast<const int8_t *>(w4a8_reordered_mem), ldb, 'r',
                    beta, static_cast<int16_t *>(C), ldc, dlp_base_md);
        } else {
            apilog_verbose(
                    "[W4A8.GEMM] simulated aocl_gemm_s8s8s32obf16_sym_quant");
            apilog_info(
                    "[AOCL.run_dlp.SYM_GEMM] calling "
                    "aocl_gemm_s8s8s32obf16_sym_quant (simulated W4A8) M=",
                    M, " K=", K, " N=", N);
            aocl_gemm_s8s8s32obf16_sym_quant(layout, transA, transB, M, N, K,
                    alpha, static_cast<const int8_t *>(A), lda, mem_format_a,
                    static_cast<const int8_t *>(w4a8_reordered_mem), ldb, 'r',
                    beta, static_cast<int16_t *>(C), ldc, dlp_base_md);
        }

        cleanup_dlp_post_op(dlp_base_md);
        if (!w4a8_prepacked_native
                && (!is_weights_const || w4a8_weight_cache_type != 1)) {
            zendnnl_aligned_free(w4a8_reordered_mem);
        }
        return;
    }
    // BF16 kernels: bf16 source and weight or simulated WOQ S4 weights
    else if (dtypes.src == data_type_t::bf16
            && (dtypes.wei == data_type_t::bf16
                    || (dtypes.wei == data_type_t::s4
                            || dtypes.wei == data_type_t::u4))) {
        if (dtypes.dst == data_type_t::bf16) {
            aocl_gemm_bf16bf16f32obf16(layout, transA, transB, M, N, K, alpha,
                    static_cast<const int16_t *>(A), lda, mem_format_a,
                    is_weight_blocked ? (int16_t *)reordered_mem
                                      : static_cast<const int16_t *>(B),
                    ldb, mem_format_b, beta, static_cast<int16_t *>(C), ldc,
                    dlp_exec_md);
        } else if (dtypes.dst == data_type_t::f32) {
            aocl_gemm_bf16bf16f32of32(layout, transA, transB, M, N, K, alpha,
                    static_cast<const int16_t *>(A), lda, mem_format_a,
                    is_weight_blocked ? (int16_t *)reordered_mem
                                      : static_cast<const int16_t *>(B),
                    ldb, mem_format_b, beta, static_cast<float *>(C), ldc,
                    dlp_exec_md);
        }
    } else if (dtypes.src == data_type_t::bf16
            && dtypes.wei == data_type_t::s8) {
        switch (dtypes.dst) {
            case data_type_t::bf16:
                aocl_gemm_bf16s8s32obf16(layout, transA, transB, M, N, K, alpha,
                        static_cast<const int16_t *>(A), lda, mem_format_a,
                        is_weight_blocked ? (int8_t *)reordered_mem
                                          : static_cast<const int8_t *>(B),
                        ldb, mem_format_b, beta, static_cast<int16_t *>(C), ldc,
                        dlp_base_md);
                break;
            case data_type_t::s8:
                aocl_gemm_bf16s8s32os8(layout, transA, transB, M, N, K, alpha,
                        static_cast<const int16_t *>(A), lda, mem_format_a,
                        is_weight_blocked ? (int8_t *)reordered_mem
                                          : static_cast<const int8_t *>(B),
                        ldb, mem_format_b, beta, static_cast<int8_t *>(C), ldc,
                        dlp_base_md);
                break;
            case data_type_t::u8:
                aocl_gemm_bf16s8s32ou8(layout, transA, transB, M, N, K, alpha,
                        static_cast<const int16_t *>(A), lda, mem_format_a,
                        is_weight_blocked ? (int8_t *)reordered_mem
                                          : static_cast<const int8_t *>(B),
                        ldb, mem_format_b, beta, static_cast<uint8_t *>(C), ldc,
                        dlp_base_md);
                break;
            case data_type_t::f32:
                aocl_gemm_bf16s8s32of32(layout, transA, transB, M, N, K, alpha,
                        static_cast<const int16_t *>(A), lda, mem_format_a,
                        is_weight_blocked ? (int8_t *)reordered_mem
                                          : static_cast<const int8_t *>(B),
                        ldb, mem_format_b, beta, static_cast<float *>(C), ldc,
                        dlp_base_md);
                break;
            default:
                log_error(
                        "Unsupported output data type for bf16 source and s8 "
                        "weight");
                break;
        }
    } else if (dtypes.src == data_type_t::f32
            && dtypes.wei == data_type_t::s8) {
        switch (dtypes.dst) {
            case data_type_t::f32:
                aocl_gemm_f32s8s32of32(layout, transA, transB, M, N, K, alpha,
                        static_cast<const float *>(A), lda, mem_format_a,
                        is_weight_blocked ? (int8_t *)reordered_mem
                                          : static_cast<const int8_t *>(B),
                        ldb, mem_format_b, beta, static_cast<float *>(C), ldc,
                        dlp_base_md);
                break;
            case data_type_t::s8:
                aocl_gemm_f32s8s32os8(layout, transA, transB, M, N, K, alpha,
                        static_cast<const float *>(A), lda, mem_format_a,
                        is_weight_blocked ? (int8_t *)reordered_mem
                                          : static_cast<const int8_t *>(B),
                        ldb, mem_format_b, beta, static_cast<int8_t *>(C), ldc,
                        dlp_base_md);
                break;
            case data_type_t::u8:
                aocl_gemm_f32s8s32ou8(layout, transA, transB, M, N, K, alpha,
                        static_cast<const float *>(A), lda, mem_format_a,
                        is_weight_blocked ? (int8_t *)reordered_mem
                                          : static_cast<const int8_t *>(B),
                        ldb, mem_format_b, beta, static_cast<uint8_t *>(C), ldc,
                        dlp_base_md);
                break;
            case data_type_t::bf16:
                aocl_gemm_f32s8s32obf16(layout, transA, transB, M, N, K, alpha,
                        static_cast<const float *>(A), lda, mem_format_a,
                        is_weight_blocked ? (int8_t *)reordered_mem
                                          : static_cast<const int8_t *>(B),
                        ldb, mem_format_b, beta, static_cast<int16_t *>(C), ldc,
                        dlp_base_md);
                break;
            default:
                log_error(
                        "Unsupported output data type for f32 source and s8 "
                        "weight");
                break;
        }
    }
    // INT8 kernels: u8 source
    else if (dtypes.src == data_type_t::u8 && dtypes.wei == data_type_t::s8) {
        const int8_t *weight_ptr = is_weight_blocked
                ? static_cast<int8_t *>(reordered_mem)
                : static_cast<const int8_t *>(B);
        switch (dtypes.dst) {
            case data_type_t::u8:
                aocl_gemm_u8s8s32ou8(layout, transA, transB, M, N, K, alpha,
                        static_cast<const uint8_t *>(A), lda, mem_format_a,
                        weight_ptr, ldb, mem_format_b, beta,
                        static_cast<uint8_t *>(C), ldc, dlp_exec_md);
                break;
            case data_type_t::s8:
                aocl_gemm_u8s8s32os8(layout, transA, transB, M, N, K, alpha,
                        static_cast<const uint8_t *>(A), lda, mem_format_a,
                        weight_ptr, ldb, mem_format_b, beta,
                        static_cast<int8_t *>(C), ldc, dlp_exec_md);
                break;
            case data_type_t::s32:
                aocl_gemm_u8s8s32os32(layout, transA, transB, M, N, K, alpha,
                        static_cast<const uint8_t *>(A), lda, mem_format_a,
                        weight_ptr, ldb, mem_format_b, beta,
                        static_cast<int32_t *>(C), ldc, dlp_exec_md);
                break;
            case data_type_t::f32:
                aocl_gemm_u8s8s32of32(layout, transA, transB, M, N, K, alpha,
                        static_cast<const uint8_t *>(A), lda, mem_format_a,
                        weight_ptr, ldb, mem_format_b, beta,
                        static_cast<float *>(C), ldc, dlp_exec_md);
                break;
            case data_type_t::bf16:
                aocl_gemm_u8s8s32obf16(layout, transA, transB, M, N, K, alpha,
                        static_cast<const uint8_t *>(A), lda, mem_format_a,
                        weight_ptr, ldb, mem_format_b, beta,
                        static_cast<int16_t *>(C), ldc, dlp_exec_md);
                break;
            case data_type_t::f16:
                aocl_gemm_u8s8s32of16(layout, transA, transB, M, N, K, alpha,
                        static_cast<const uint8_t *>(A), lda, mem_format_a,
                        weight_ptr, ldb, mem_format_b, beta,
                        static_cast<uint16_t *>(C), ldc, dlp_exec_md);
                break;
            default:
                log_error("Unsupported output data type for u8 source");
                break;
        }
    }
    // INT8 kernels: s8 source
    else if (dtypes.src == data_type_t::s8 && dtypes.wei == data_type_t::s8) {
        const int8_t *weight_ptr = is_weight_blocked
                ? static_cast<int8_t *>(reordered_mem)
                : static_cast<const int8_t *>(B);
        if (is_s8_sym_quant_scales) {
            switch (dtypes.dst) {
                case data_type_t::f32:
                    apilog_info(
                            "[AOCL.run_dlp.SYM_GEMM] calling "
                            "aocl_gemm_s8s8s32of32_sym_quant M=",
                            M, " K=", K, " N=", N);
                    aocl_gemm_s8s8s32of32_sym_quant(layout, transA, transB, M,
                            N, K, alpha, static_cast<const int8_t *>(A), lda,
                            mem_format_a, weight_ptr, ldb, mem_format_b, beta,
                            static_cast<float *>(C), ldc, dlp_base_md);
                    break;
                case data_type_t::bf16:
                    apilog_info(
                            "[AOCL.run_dlp.SYM_GEMM] calling "
                            "aocl_gemm_s8s8s32obf16_sym_quant M=",
                            M, " K=", K, " N=", N);
                    aocl_gemm_s8s8s32obf16_sym_quant(layout, transA, transB, M,
                            N, K, alpha, static_cast<const int8_t *>(A), lda,
                            mem_format_a, weight_ptr, ldb, mem_format_b, beta,
                            static_cast<int16_t *>(C), ldc, dlp_base_md);
                    break;
                default:
                    log_error(
                            "Unsupported output data type for sym_quant s8 "
                            "source");
                    break;
            }
        } else {
            switch (dtypes.dst) {
                case data_type_t::u8:
                    aocl_gemm_s8s8s32ou8(layout, transA, transB, M, N, K, alpha,
                            static_cast<const int8_t *>(A), lda, mem_format_a,
                            weight_ptr, ldb, mem_format_b, beta,
                            static_cast<uint8_t *>(C), ldc, dlp_exec_md);
                    break;
                case data_type_t::s8:
                    aocl_gemm_s8s8s32os8(layout, transA, transB, M, N, K, alpha,
                            static_cast<const int8_t *>(A), lda, mem_format_a,
                            weight_ptr, ldb, mem_format_b, beta,
                            static_cast<int8_t *>(C), ldc, dlp_exec_md);
                    break;
                case data_type_t::s32:
                    aocl_gemm_s8s8s32os32(layout, transA, transB, M, N, K,
                            alpha, static_cast<const int8_t *>(A), lda,
                            mem_format_a, weight_ptr, ldb, mem_format_b, beta,
                            static_cast<int32_t *>(C), ldc, dlp_exec_md);
                    break;
                case data_type_t::f32:
                    aocl_gemm_s8s8s32of32(layout, transA, transB, M, N, K,
                            alpha, static_cast<const int8_t *>(A), lda,
                            mem_format_a, weight_ptr, ldb, mem_format_b, beta,
                            static_cast<float *>(C), ldc, dlp_exec_md);
                    break;
                case data_type_t::bf16:
                    aocl_gemm_s8s8s32obf16(layout, transA, transB, M, N, K,
                            alpha, static_cast<const int8_t *>(A), lda,
                            mem_format_a, weight_ptr, ldb, mem_format_b, beta,
                            static_cast<int16_t *>(C), ldc, dlp_exec_md);
                    break;
                case data_type_t::f16:
                    aocl_gemm_s8s8s32of16(layout, transA, transB, M, N, K,
                            alpha, static_cast<const int8_t *>(A), lda,
                            mem_format_a, weight_ptr, ldb, mem_format_b, beta,
                            static_cast<uint16_t *>(C), ldc, dlp_exec_md);
                    break;
                default:
                    log_error("Unsupported output data type for s8 source");
                    break;
            }
        }
    } else if (dtypes.src == data_type_t::s8 && dtypes.wei == data_type_t::s4
            && is_s4_sym_quant_scales) {
        const int8_t *weight_ptr = is_weight_blocked
                ? static_cast<int8_t *>(reordered_mem)
                : static_cast<const int8_t *>(B);
        switch (dtypes.dst) {
            case data_type_t::f32:
                apilog_info(
                        "[AOCL.run_dlp.SYM_GEMM] calling "
                        "aocl_gemm_s8s4s32of32 M=",
                        M, " K=", K, " N=", N);
                aocl_gemm_s8s4s32of32(layout, transA, transB, M, N, K, alpha,
                        static_cast<const int8_t *>(A), lda, mem_format_a,
                        weight_ptr, ldb, mem_format_b, beta,
                        static_cast<float *>(C), ldc, dlp_base_md);
                break;
            case data_type_t::bf16:
                apilog_info(
                        "[AOCL.run_dlp.SYM_GEMM] calling "
                        "aocl_gemm_s8s4s32obf16 M=",
                        M, " K=", K, " N=", N);
                aocl_gemm_s8s4s32obf16(layout, transA, transB, M, N, K, alpha,
                        static_cast<const int8_t *>(A), lda, mem_format_a,
                        weight_ptr, ldb, mem_format_b, beta,
                        static_cast<int16_t *>(C), ldc, dlp_base_md);
                break;
            default:
                log_error(
                        "Unsupported output data type for sym_quant s4 "
                        "weight");
                break;
        }
    } else if (dtypes.src == data_type_t::f16
            && dtypes.wei == data_type_t::f16) {
        const uint16_t alpha_f16 = common::float16_t::f32_to_f16_val(alpha);
        const uint16_t beta_f16 = common::float16_t::f32_to_f16_val(beta);
        switch (dtypes.dst) {
            case data_type_t::f16:
                aocl_gemm_f16f16f16of16(layout, transA, transB, M, N, K,
                        alpha_f16, static_cast<const uint16_t *>(A), lda,
                        mem_format_a,
                        is_weight_blocked ? (uint16_t *)reordered_mem
                                          : static_cast<const uint16_t *>(B),
                        ldb, mem_format_b, beta_f16, static_cast<uint16_t *>(C),
                        ldc, dlp_base_md);
                break;
            case data_type_t::f32:
                aocl_gemm_f16f16f16of32(layout, transA, transB, M, N, K,
                        alpha_f16, static_cast<const uint16_t *>(A), lda,
                        mem_format_a,
                        is_weight_blocked ? (uint16_t *)reordered_mem
                                          : static_cast<const uint16_t *>(B),
                        ldb, mem_format_b, beta_f16, static_cast<float *>(C),
                        ldc, dlp_base_md);
                break;
            default:
                log_error("Unsupported output data type for f16 source");
                break;
        }
    } else {
        apilog_info("Data type not supported");
    }
    // Free reordered buffer for AOCL blocked non-cached
    bool weight_cache_disabled = (weight_cache_type == 0
            && reordered_mem != nullptr && lowoha_param.mem_format_b != 'r'
            && kernel == zendnnl::common::matmul_algo_t::aocl_dlp_blocked);
    if (weight_cache_disabled || simulated_woq_free_buff) {
        zendnnl_aligned_free(reordered_mem);
        reordered_mem = nullptr;
    }
    // Free zero-point compensation buffer (only if not cached)
    // 1D compensation (wei_zp == 0) of constant weights is cached unless the
    // call disabled weight caching, 2D compensation is always freed.
    // The buffer comes from zendnnl_aligned_alloc, so it must be released with
    // zendnnl_aligned_free (_aligned_free on Windows), never std::free.
    const bool zp_comp_cached = wei_zp == 0 && is_weights_const
            && weight_cache_type != 0 && matmul_config.get_zp_comp_cache();
    if (zp_comp_acc && !zp_comp_cached) { zendnnl_aligned_free(zp_comp_acc); }
    // Per-call teardown for the metadata returned by create_dlp_post_op().
    // No-op for cached holders (the common case); frees the per-call
    // holder + its heap-owned inv_scales[] for the BF16/INT8 per-token-sym
    // path. Safe with nullptr.
    cleanup_dlp_post_op(dlp_base_md);
}

void matmul_batch_gemm_wrapper(char layout, char transA, char transB, int M,
        int N, int K, float alpha, const void *A, int lda, const void *B,
        int ldb, float beta, void *C, int ldc, matmul_data_types &dtypes,
        int batch_count, int Batch_A, int Batch_B, char mem_format_a,
        char mem_format_b, size_t src_stride, size_t weight_stride,
        size_t dst_stride, const matmul_params &lowoha_param, const void *bias,
        int num_threads, bool is_weights_const) {

    dlp_metadata_t *metadata_array = create_dlp_post_op(lowoha_param, bias,
            dtypes, N, K, /*M=*/0, /*zp_comp_acc=*/nullptr,
            /*zp_comp_ndim=*/0, zendnnl::common::matmul_algo_t::aocl_dlp, B,
            is_weights_const);
    md_t m_ = M;
    md_t n_ = N;
    md_t k_ = K;
    md_t lda_ = lda;
    md_t ldb_ = ldb;
    md_t ldc_ = ldc;
    md_t group_size = batch_count;

    // Helper lambda for batch index calculation (handles broadcasting)
    auto get_batch_idx = [](int b, int batch_size) {
        return (batch_size == 1) ? 0 : (b % batch_size);
    };

    // Prepare pointer arrays for matrices
    std::vector<const void *> a_ptrs(batch_count);
    std::vector<const void *> b_ptrs(batch_count);
    std::vector<void *> c_ptrs(batch_count);

// Set up pointers for each batch (with broadcasting support)
#pragma omp parallel for num_threads(num_threads)
    for (int b = 0; b < batch_count; ++b) {
        a_ptrs[b] = static_cast<const uint8_t *>(A)
                + get_batch_idx(b, Batch_A) * src_stride;
        b_ptrs[b] = static_cast<const uint8_t *>(B)
                + get_batch_idx(b, Batch_B) * weight_stride;
        c_ptrs[b] = static_cast<uint8_t *>(C) + b * dst_stride;
    }

    // Call appropriate batch GEMM based on data types
    if (dtypes.src == data_type_t::f32 && dtypes.dst == data_type_t::f32) {
        apilog_info("executing aocl_batch_gemm_f32f32f32of32");
        aocl_batch_gemm_f32f32f32of32(&layout, &transA, &transB, &m_, &n_, &k_,
                &alpha, reinterpret_cast<const float **>(a_ptrs.data()), &lda_,
                reinterpret_cast<const float **>(b_ptrs.data()), &ldb_, &beta,
                reinterpret_cast<float **>(c_ptrs.data()), &ldc_,
                1, // single group
                &group_size, &mem_format_a, &mem_format_b, &metadata_array);
    } else if (dtypes.src == data_type_t::bf16
            && dtypes.dst == data_type_t::f32) {
        dlp_gemm_hints_t bf16_hints {};
        dlp_metadata_t bf16_hints_md {};
        dlp_metadata_t *bf16_po = aocl_dlp_hints_metadata(
                metadata_array, bf16_hints, bf16_hints_md, num_threads);
        apilog_info("executing aocl_batch_gemm_bf16bf16f32of32");
        aocl_batch_gemm_bf16bf16f32of32(&layout, &transA, &transB, &m_, &n_,
                &k_, &alpha, reinterpret_cast<const bfloat16 **>(a_ptrs.data()),
                &lda_, reinterpret_cast<const bfloat16 **>(b_ptrs.data()),
                &ldb_, &beta, reinterpret_cast<float **>(c_ptrs.data()), &ldc_,
                1, // single group
                &group_size, &mem_format_a, &mem_format_b, &bf16_po);
    } else if (dtypes.src == data_type_t::bf16
            && dtypes.dst == data_type_t::bf16) {
        dlp_gemm_hints_t bf16_hints {};
        dlp_metadata_t bf16_hints_md {};
        dlp_metadata_t *bf16_po = aocl_dlp_hints_metadata(
                metadata_array, bf16_hints, bf16_hints_md, num_threads);
        apilog_info("executing aocl_batch_gemm_bf16bf16f32obf16");
        aocl_batch_gemm_bf16bf16f32obf16(&layout, &transA, &transB, &m_, &n_,
                &k_, &alpha, reinterpret_cast<const bfloat16 **>(a_ptrs.data()),
                &lda_, reinterpret_cast<const bfloat16 **>(b_ptrs.data()),
                &ldb_, &beta, reinterpret_cast<bfloat16 **>(c_ptrs.data()),
                &ldc_,
                1, // single group
                &group_size, &mem_format_a, &mem_format_b, &bf16_po);
    } else if (dtypes.src == data_type_t::f16
            && dtypes.dst == data_type_t::f16) {
        const uint16_t alpha_f16 = common::float16_t::f32_to_f16_val(alpha);
        const uint16_t beta_f16 = common::float16_t::f32_to_f16_val(beta);
        apilog_info("executing aocl_batch_gemm_f16f16f16of16");
        aocl_batch_gemm_f16f16f16of16(&layout, &transA, &transB, &m_, &n_, &k_,
                &alpha_f16, reinterpret_cast<const float16 **>(a_ptrs.data()),
                &lda_, reinterpret_cast<const float16 **>(b_ptrs.data()), &ldb_,
                &beta_f16, reinterpret_cast<float16 **>(c_ptrs.data()), &ldc_,
                1, // single group
                &group_size, &mem_format_a, &mem_format_b, &metadata_array);
    } else if (dtypes.src == data_type_t::f16
            && dtypes.dst == data_type_t::f32) {
        const uint16_t alpha_f16 = common::float16_t::f32_to_f16_val(alpha);
        const uint16_t beta_f16 = common::float16_t::f32_to_f16_val(beta);
        apilog_info("executing aocl_batch_gemm_f16f16f16of32");
        aocl_batch_gemm_f16f16f16of32(&layout, &transA, &transB, &m_, &n_, &k_,
                &alpha_f16, reinterpret_cast<const float16 **>(a_ptrs.data()),
                &lda_, reinterpret_cast<const float16 **>(b_ptrs.data()), &ldb_,
                &beta_f16, reinterpret_cast<float **>(c_ptrs.data()), &ldc_,
                1, // single group
                &group_size, &mem_format_a, &mem_format_b, &metadata_array);
    } else {
        log_error("Unsupported data type combination for batch GEMM");
    }
    // Per-call teardown for the metadata returned by create_dlp_post_op().
    // No-op for cached holders (the common case); frees the per-call
    // holder + its heap-owned inv_scales[] for the BF16/INT8 per-token-sym
    // path. Safe with nullptr.
    cleanup_dlp_post_op(metadata_array);
}

} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
