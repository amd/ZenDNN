/*******************************************************************************
# * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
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

#include "unreorder_cache.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <memory>
#include <mutex>
#include <new>

#include "common/zendnnl_compat.hpp"
#include "common/zendnnl_global.hpp"
#include "lowoha_operators/matmul/backends/aocl/aocl_postop.hpp"
#include "lowoha_operators/matmul/group_matmul/custom_kernel/pack.hpp"
#include "lowoha_operators/matmul/lru_cache/lru_cache.hpp"
#include "lowoha_operators/matmul/lru_cache/zendnnl_key.hpp"
#include "lowoha_operators/matmul/matmul_native/native_matmul.hpp"
#include "lowoha_operators/reorder/lowoha_reorder.hpp"
#include "lowoha_operators/reorder/prepack/lowoha_prepack.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {

namespace {

constexpr size_t kWeightAlignment = 64;
using cache_value_t = std::shared_ptr<void>;

lru_cache_t<Key_matmul, cache_value_t> &aocl_ck_weight_cache() {
    static lru_cache_t<Key_matmul, cache_value_t> cache;
    return cache;
}

lru_cache_t<Key_matmul, cache_value_t> &native_aocl_weight_cache() {
    // A native-cache clear may run from an exit hook registered before this
    // cache's first use.  Keep the state alive until process termination so
    // that late clear never reaches a destroyed function-static object.
    static auto *cache = new lru_cache_t<Key_matmul, cache_value_t>;
    return *cache;
}

std::array<std::mutex, 64> &unreorder_mutexes() {
    static std::array<std::mutex, 64> mutexes;
    return mutexes;
}

struct aligned_deleter {
    void operator()(void *ptr) const noexcept {
        if (ptr != nullptr) zendnnl_aligned_free(ptr);
    }
};

using aligned_ptr_t = std::unique_ptr<void, aligned_deleter>;

enum class derived_ck_family : uint8_t {
    bf16,
    f16,
    int8_u8s8,
    int8_sym,
    s4_w4a8
};

enum class packed_source : uint8_t { aocl_dlp, native_brgemm };

aligned_ptr_t allocate_buffer(size_t bytes) {
    if (bytes == 0
            || bytes > std::numeric_limits<size_t>::max()
                            - (kWeightAlignment - 1)) {
        return {};
    }
    const size_t aligned_bytes
            = (bytes + kWeightAlignment - 1) & ~(kWeightAlignment - 1);
    return aligned_ptr_t(
            zendnnl_aligned_alloc(kWeightAlignment, aligned_bytes));
}

} // namespace

static status_t get_or_cache_ck_weight_impl(const void *source_packed, int K,
        int N, int ldb, bool transB, int32_t num_threads, int pack_nr,
        bool interleave_split_halves, std::shared_ptr<void> &ck_weight,
        bool *was_hit, int32_t weight_cache_mode, derived_ck_family family,
        packed_source source, int group_size = 0) {
    ck_weight.reset();
    if (was_hit != nullptr) *was_hit = false;
    if (source_packed == nullptr || K <= 0 || N <= 0 || ldb <= 0) {
        return status_t::failure;
    }
    const bool is_f16 = family == derived_ck_family::f16;
    const bool is_static_int8 = family == derived_ck_family::int8_u8s8;
    const bool is_sym_int8 = family == derived_ck_family::int8_sym;
    const bool is_s4 = family == derived_ck_family::s4_w4a8;
    const bool is_int8 = is_static_int8 || is_sym_int8;
    const data_type_t src_dtype = is_static_int8
            ? data_type_t::u8
            : ((is_sym_int8 || is_s4) ? data_type_t::s8
                                      : (is_f16 ? data_type_t::f16
                                                : data_type_t::bf16));
    const data_type_t wei_dtype = is_s4
            ? data_type_t::s4
            : (is_int8 ? data_type_t::s8
                       : (is_f16 ? data_type_t::f16 : data_type_t::bf16));
    if ((is_sym_int8 || is_s4)
            && (group_size <= 0 || group_size > K || K % group_size != 0)) {
        return status_t::unimplemented;
    }
    auto &config = zendnnl::common::matmul_config_t::instance();
    const int32_t effective_cache_mode = weight_cache_mode >= 0
            ? effective_weight_cache_type(weight_cache_mode)
            : config.get_weight_cache();
    // Weight-cache mode 0 promises no persistent pointer-keyed state. Build a
    // call-scoped derivative in that mode, but neither read nor populate the
    // cache.
    const bool cacheable
            = effective_cache_mode != 0 && config.get_lru_cache_capacity() != 0;
    if (source == packed_source::aocl_dlp && !cacheable) {
        return status_t::unimplemented;
    }
    // AOCL derives the blocked panel width from the pair (m_hint, nt_hint).
    // Scalar weight prepack currently exposes only mem_format_b='r', so the
    // original prepack thread hint is not available here. The CK call's
    // current num_threads may differ and cannot safely stand in for it.
    // Decline the derived route when M-hint packing is active; AOCL can still
    // consume its original blocked buffer directly.
    const bool uses_m_hint
            = family == derived_ck_family::bf16 || is_static_int8;
    if (source == packed_source::aocl_dlp && uses_m_hint
            && config.get_dlp_m_hint() > 0) {
        return status_t::unimplemented;
    }

    const auto build_candidate = [&](cache_value_t &candidate) -> status_t {
        reorder::reorder_params_t params;
        params.is_unreorder = true;
        params.num_threads = num_threads;
        params.prepack.format_tag.format = source == packed_source::aocl_dlp
                ? packed_format::aocl_dlp
                : packed_format::native_brgemm;
        params.prepack.wei_dtype = wei_dtype;
        params.prepack.src_dtype = src_dtype;
        params.prepack.K = K;
        params.prepack.N = N;
        params.prepack.ldb = ldb;
        params.prepack.transposed = transB;
        params.prepack.sym_group_size = group_size;

        const size_t raw_bytes = reorder::weight_unreorder_size(params);
        size_t ck_bytes = custom_kernel::packed_weight_size_bf16(K, N, pack_nr);
        if (is_s4) {
            ck_bytes = custom_kernel::packed_weight_size_w4(
                    K, N, pack_nr, group_size);
        } else if (is_int8) {
            ck_bytes = custom_kernel::packed_weight_size_int8(K, N, pack_nr);
        } else if (is_f16) {
            ck_bytes = custom_kernel::packed_weight_size_f16(K, N, pack_nr);
        }
        if (raw_bytes == 0 || ck_bytes == 0) return status_t::unimplemented;

        aligned_ptr_t raw_temporary = allocate_buffer(raw_bytes);
        aligned_ptr_t ck_arena = allocate_buffer(ck_bytes);
        if (!raw_temporary || !ck_arena) return status_t::failure;

        const status_t unreorder_status = reorder::reorder_direct(
                source_packed, raw_temporary.get(), params);
        if (unreorder_status != status_t::success) return unreorder_status;

        status_t pack_status = status_t::failure;
        if (is_s4) {
            pack_status = custom_kernel::prepack_weight_into_w4(
                    static_cast<const int8_t *>(raw_temporary.get()), K, N, ldb,
                    pack_nr, transB, interleave_split_halves, group_size,
                    ck_arena.get());
        } else if (is_int8) {
            pack_status = custom_kernel::prepack_weight_into_int8(
                    static_cast<const int8_t *>(raw_temporary.get()), K, N, ldb,
                    pack_nr, transB, interleave_split_halves, ck_arena.get());
        } else if (is_f16) {
            pack_status = custom_kernel::prepack_weight_into_f16(
                    static_cast<const float16_t *>(raw_temporary.get()), K, N,
                    ldb, pack_nr, transB, interleave_split_halves,
                    ck_arena.get());
        } else {
            pack_status = custom_kernel::prepack_weight_into_bf16(
                    static_cast<const bfloat16_t *>(raw_temporary.get()), K, N,
                    ldb, pack_nr, transB, interleave_split_halves,
                    ck_arena.get());
        }
        if (pack_status != status_t::success) return pack_status;
        candidate = cache_value_t(ck_arena.release(), aligned_deleter {});
        return status_t::success;
    };

    if (!cacheable) {
        cache_value_t candidate;
        const status_t st = build_candidate(candidate);
        if (st == status_t::success) ck_weight = std::move(candidate);
        return st;
    }

    size_t cache_extra_hash = 0;
    cache_extra_hash = zendnnl::common::hash_combine(
            cache_extra_hash, static_cast<size_t>(pack_nr));
    cache_extra_hash = zendnnl::common::hash_combine(
            cache_extra_hash, interleave_split_halves);
    cache_extra_hash = zendnnl::common::hash_combine(
            cache_extra_hash, static_cast<size_t>(family));
    cache_extra_hash = zendnnl::common::hash_combine(
            cache_extra_hash, static_cast<size_t>(src_dtype));
    cache_extra_hash = zendnnl::common::hash_combine(
            cache_extra_hash, static_cast<size_t>(wei_dtype));
    cache_extra_hash = zendnnl::common::hash_combine(
            cache_extra_hash, static_cast<size_t>(group_size));
    cache_extra_hash = zendnnl::common::hash_combine(
            cache_extra_hash, static_cast<size_t>(source));

    const Key_matmul key(transB, static_cast<unsigned int>(K),
            static_cast<unsigned int>(N), static_cast<unsigned int>(ldb),
            source_packed,
            static_cast<uint32_t>(matmul_algo_t::moe_custom_kernel),
            cache_extra_hash);
    auto &cache = aocl_ck_weight_cache();
    if (cache.try_get(key, ck_weight)) {
        if (was_hit != nullptr) *was_hit = true;
        return status_t::success;
    }
    auto &stripes = unreorder_mutexes();
    auto &stripe = stripes[std::hash<Key_matmul> {}(key) % stripes.size()];
    std::lock_guard<std::mutex> lock(stripe);
    if (cache.try_get(key, ck_weight)) {
        if (was_hit != nullptr) *was_hit = true;
        return status_t::success;
    }
    cache_value_t candidate;
    const status_t st = build_candidate(candidate);
    if (st != status_t::success) return st;
    ck_weight = cache.get_or_add(key, candidate);
    return ck_weight ? status_t::success : status_t::failure;
}

status_t get_or_cache_aocl_ck_weight(const void *aocl_packed, int K, int N,
        int ldb, bool transB, int32_t num_threads, int pack_nr,
        bool interleave_split_halves, std::shared_ptr<void> &ck_weight,
        bool *was_hit, int32_t weight_cache_mode) {
    return get_or_cache_ck_weight_impl(aocl_packed, K, N, ldb, transB,
            num_threads, pack_nr, interleave_split_halves, ck_weight, was_hit,
            weight_cache_mode, derived_ck_family::bf16,
            packed_source::aocl_dlp);
}

status_t get_or_cache_aocl_ck_weight_f16(const void *aocl_packed, int K, int N,
        int ldb, bool transB, int32_t num_threads, int pack_nr,
        bool interleave_split_halves, std::shared_ptr<void> &ck_weight,
        bool *was_hit, int32_t weight_cache_mode) {
    return get_or_cache_ck_weight_impl(aocl_packed, K, N, ldb, transB,
            num_threads, pack_nr, interleave_split_halves, ck_weight, was_hit,
            weight_cache_mode, derived_ck_family::f16, packed_source::aocl_dlp);
}

status_t get_or_cache_aocl_ck_weight_int8(const void *aocl_packed, int K, int N,
        int ldb, bool transB, int32_t num_threads, int pack_nr,
        bool interleave_split_halves, std::shared_ptr<void> &ck_weight,
        bool *was_hit, int32_t weight_cache_mode) {
    return get_or_cache_ck_weight_impl(aocl_packed, K, N, ldb, transB,
            num_threads, pack_nr, interleave_split_halves, ck_weight, was_hit,
            weight_cache_mode, derived_ck_family::int8_u8s8,
            packed_source::aocl_dlp);
}

status_t get_or_cache_aocl_ck_weight_int8_sym(const void *aocl_packed, int K,
        int N, int ldb, bool transB, int32_t num_threads, int pack_nr,
        bool interleave_split_halves, int group_size,
        std::shared_ptr<void> &ck_weight, bool *was_hit,
        int32_t weight_cache_mode) {
    return get_or_cache_ck_weight_impl(aocl_packed, K, N, ldb, transB,
            num_threads, pack_nr, interleave_split_halves, ck_weight, was_hit,
            weight_cache_mode, derived_ck_family::int8_sym,
            packed_source::aocl_dlp, group_size);
}

status_t get_or_cache_aocl_ck_weight_s4(const void *aocl_packed, int K, int N,
        int ldb, bool transB, int32_t num_threads, int pack_nr,
        bool interleave_split_halves, int group_size,
        std::shared_ptr<void> &ck_weight, bool *was_hit,
        int32_t weight_cache_mode) {
    return get_or_cache_ck_weight_impl(aocl_packed, K, N, ldb, transB,
            num_threads, pack_nr, interleave_split_halves, ck_weight, was_hit,
            weight_cache_mode, derived_ck_family::s4_w4a8,
            packed_source::aocl_dlp, group_size);
}

status_t get_or_cache_native_ck_weight(const void *native_packed, int K, int N,
        int ldb, bool transB, int32_t num_threads, int pack_nr,
        bool interleave_split_halves, std::shared_ptr<void> &ck_weight,
        bool *was_hit, int32_t weight_cache_mode) {
    return get_or_cache_ck_weight_impl(native_packed, K, N, ldb, transB,
            num_threads, pack_nr, interleave_split_halves, ck_weight, was_hit,
            weight_cache_mode, derived_ck_family::bf16,
            packed_source::native_brgemm);
}

status_t get_or_cache_native_ck_weight_f16(const void *native_packed, int K,
        int N, int ldb, bool transB, int32_t num_threads, int pack_nr,
        bool interleave_split_halves, std::shared_ptr<void> &ck_weight,
        bool *was_hit, int32_t weight_cache_mode) {
    return get_or_cache_ck_weight_impl(native_packed, K, N, ldb, transB,
            num_threads, pack_nr, interleave_split_halves, ck_weight, was_hit,
            weight_cache_mode, derived_ck_family::f16,
            packed_source::native_brgemm);
}

status_t get_or_cache_native_ck_weight_int8(const void *native_packed, int K,
        int N, int ldb, bool transB, int32_t num_threads, int pack_nr,
        bool interleave_split_halves, std::shared_ptr<void> &ck_weight,
        bool *was_hit, int32_t weight_cache_mode) {
    return get_or_cache_ck_weight_impl(native_packed, K, N, ldb, transB,
            num_threads, pack_nr, interleave_split_halves, ck_weight, was_hit,
            weight_cache_mode, derived_ck_family::int8_u8s8,
            packed_source::native_brgemm);
}

status_t get_or_cache_native_ck_weight_s4(const void *native_packed, int K,
        int N, int ldb, bool transB, int32_t num_threads, int pack_nr,
        bool interleave_split_halves, int group_size,
        std::shared_ptr<void> &ck_weight, bool *was_hit,
        int32_t weight_cache_mode) {
    return get_or_cache_ck_weight_impl(native_packed, K, N, ldb, transB,
            num_threads, pack_nr, interleave_split_halves, ck_weight, was_hit,
            weight_cache_mode, derived_ck_family::s4_w4a8,
            packed_source::native_brgemm, group_size);
}

status_t get_or_cache_native_aocl_weight(const void *native_packed, int K,
        int N, int ldb, bool transB, int32_t num_threads,
        const matmul_params &params, bool is_weights_const,
        std::shared_ptr<void> &aocl_weight, bool *was_hit,
        bool allow_group_fallback, int M) {
    aocl_weight.reset();
    if (was_hit != nullptr) *was_hit = false;
    if (native_packed == nullptr || K <= 0 || N <= 0 || ldb <= 0)
        return status_t::failure;
    const bool woq = params.dtypes.src == data_type_t::bf16
            && (params.dtypes.wei == data_type_t::s4
                    || params.dtypes.wei == data_type_t::u4)
            && !params.dynamic_quant;
    if (!woq && !allow_group_fallback) { return status_t::unimplemented; }
    const native::native_layout_query_t q
            = native::native_layout_query_for(params, K, N, ldb, transB);
    const auto &src_scale = params.quant_params.src_scale;
    const bool pending_dynamic_sym_scale = params.dynamic_quant
            && params.dtypes.compute == data_type_t::s8
            && src_scale.buff == nullptr && M == 1 && src_scale.dims.size() == 2
            && src_scale.dims[0] == M && src_scale.dims[1] == 1
            && (has_per_group_wei_scale(params.quant_params, N)
                    || has_per_channel_wei_scale(params.quant_params, N));
    const bool s8_sym_quant = params.dtypes.wei == data_type_t::s8
            && q.src_dt == data_type_t::s8
            && params.quant_params.src_zp.buff == nullptr
            && (params.dtypes.dst == data_type_t::f32
                    || params.dtypes.dst == data_type_t::bf16)
            && (src_scale_selects_sym_quant(params.quant_params,
                        get_num_elements(src_scale.dims), M, N)
                    || pending_dynamic_sym_scale);
    const int aocl_group_size = s8_sym_quant
            ? static_cast<int>(
                      sym_quant_group_size(params.quant_params, M, N, K))
            : q.wei_dt == data_type_t::s4 ? std::max(q.wei_group_size, 0)
                                          : 0;
    if (s8_sym_quant && !quant_group_size_is_whole_quads(K, aocl_group_size)) {
        return status_t::unimplemented;
    }
    size_t extra = 0;
    extra = zendnnl::common::hash_combine(extra, static_cast<size_t>(q.src_dt));
    extra = zendnnl::common::hash_combine(extra, static_cast<size_t>(q.wei_dt));
    extra = zendnnl::common::hash_combine(
            extra, static_cast<size_t>(aocl_group_size));
    extra = zendnnl::common::hash_combine(extra, s8_sym_quant);
    extra = zendnnl::common::hash_combine(
            extra, static_cast<size_t>(num_threads));
    extra = zendnnl::common::hash_combine(extra,
            static_cast<size_t>(zendnnl::common::matmul_config_t::instance()
                                        .get_dlp_m_hint()));
    const Key_matmul key(transB, static_cast<unsigned int>(K),
            static_cast<unsigned int>(N), static_cast<unsigned int>(ldb),
            native_packed,
            static_cast<uint32_t>(matmul_algo_t::aocl_dlp_blocked), extra);

    const int32_t cache_mode
            = effective_weight_cache_type(params.weight_cache_type);
    const bool cacheable = is_weights_const && cache_mode != 0
            && zendnnl::common::matmul_config_t::instance()
                            .get_lru_cache_capacity()
                    != 0;
    auto &cache = native_aocl_weight_cache();
    if (cacheable && cache.try_get(key, aocl_weight)) {
        if (was_hit != nullptr) *was_hit = true;
        return status_t::success;
    }

    auto &stripes = unreorder_mutexes();
    auto &stripe = stripes[std::hash<Key_matmul> {}(key) % stripes.size()];
    std::lock_guard<std::mutex> lock(stripe);
    if (cacheable && cache.try_get(key, aocl_weight)) {
        if (was_hit != nullptr) *was_hit = true;
        return status_t::success;
    }

    reorder::reorder_params_t native;
    native.is_unreorder = true;
    native.num_threads = num_threads;
    native.prepack.format_tag = params.reorder_format;
    native.prepack.format_tag.format = packed_format::native_brgemm;
    native.prepack.wei_dtype = params.dtypes.wei;
    native.prepack.K = K;
    native.prepack.N = N;
    native.prepack.ldb = ldb;
    native.prepack.transposed = transB;

    reorder::reorder_params_t aocl;
    aocl.is_prepack = true;
    aocl.num_threads = num_threads;
    aocl.prepack.format_tag.format = packed_format::aocl_dlp;
    aocl.prepack.wei_dtype = params.dtypes.wei;
    aocl.prepack.src_dtype = q.src_dt;
    aocl.prepack.K = K;
    aocl.prepack.N = N;
    aocl.prepack.ldb = ldb;
    aocl.prepack.transposed = transB;
    if ((q.wei_dt == data_type_t::s8 && q.src_dt != data_type_t::u8)
            || (q.wei_dt == data_type_t::s4 && q.src_dt == data_type_t::s8))
        aocl.prepack.sym_group_size = aocl_group_size;

    const size_t raw_bytes = reorder::weight_unreorder_size(native);
    const size_t aocl_bytes = reorder::weight_prepack_size(aocl);
    if (raw_bytes == 0 || aocl_bytes == 0) return status_t::unimplemented;
    aligned_ptr_t raw = allocate_buffer(raw_bytes);
    aligned_ptr_t packed = allocate_buffer(aocl_bytes);
    if (!raw || !packed) return status_t::failure;
    status_t st = reorder::reorder_direct(native_packed, raw.get(), native);
    if (st != status_t::success) return st;
    st = reorder::weight_prepack_into(raw.get(), aocl, packed.get());
    if (st != status_t::success) return st;

    try {
        cache_value_t candidate(packed.release(), aligned_deleter {});
        if (!cacheable) {
            aocl_weight = std::move(candidate);
            return status_t::success;
        }
        aocl_weight = cache.get_or_add(key, candidate);
        return aocl_weight ? status_t::success : status_t::failure;
    } catch (const std::bad_alloc &) {
        aocl_weight.reset();
        return status_t::failure;
    }
}

void clear_aocl_ck_weight_cache() {
    aocl_ck_weight_cache().clear();
}

void clear_native_aocl_weight_cache() {
    native_aocl_weight_cache().clear();
}

} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
