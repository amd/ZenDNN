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

#ifndef ZENDNNL_LOWOHA_REORDER_FORMAT_TAG_HPP
#define ZENDNNL_LOWOHA_REORDER_FORMAT_TAG_HPP

#define ZENDNNL_HAS_REORDER_FORMAT_TAG 1

#include <cstdint>

#include "common/data_types.hpp"
#include "common/op_config.hpp"

namespace zendnnl {
namespace lowoha {

/**
 * @brief Physical layout selector/provenance of a prepacked weight.
 *
 * Values describe bytes, not execution policy. The descriptor is input-only:
 * callers pass the same value to reorder and MatMul. @c any is resolved
 * independently by both APIs from the effective source/weight contract.
 */
enum class packed_format : uint32_t {
    aocl_dlp = 0, ///< AOCL-DLP blocked weight layout.
    native_brgemm = 1, ///< Native BRGEMM NR32 weight layout.
    moe_custom_kernel = 2, ///< Group-matmul custom-kernel weight layout.
    any = 3, ///< Matching env algo; A16W4 AOCL, otherwise native BRGEMM.
    unspecified = 4, ///< Explicit invalid/unknown provenance sentinel.
    moe_custom_kernel_split_halves = 5, ///< CK pack derived from [gate | up].
};

constexpr bool is_moe_custom_kernel_format(packed_format format) noexcept {
    return format == packed_format::moe_custom_kernel
            || format == packed_format::moe_custom_kernel_split_halves;
}

constexpr bool is_valid_packed_format(packed_format format) noexcept {
    switch (format) {
        case packed_format::aocl_dlp:
        case packed_format::native_brgemm:
        case packed_format::moe_custom_kernel:
        case packed_format::moe_custom_kernel_split_halves:
        case packed_format::any: return true;
        case packed_format::unspecified: break;
    }
    return false;
}

constexpr const char *packed_format_name(packed_format format) noexcept {
    switch (format) {
        case packed_format::aocl_dlp: return "aocl_dlp";
        case packed_format::native_brgemm: return "native_brgemm";
        case packed_format::moe_custom_kernel: return "moe_custom_kernel";
        case packed_format::moe_custom_kernel_split_halves:
            return "moe_custom_kernel_split_halves";
        case packed_format::any: return "any";
        case packed_format::unspecified: return "unspecified";
    }
    return "unknown";
}

/**
 * @brief Physical-format provenance for a prepacked weight buffer.
 *
 * Producer and consumer defaults are @c any. Reorder never rewrites this
 * object. Dimensions, strides, quantization, threading and capacity stay in
 * their existing reorder/MatMul parameters rather than being duplicated here.
 * For any, supported ZENDNNL_MATMUL_ALGO values select the matching
 * format; otherwise BF16-source S4/U4 WOQ resolves AOCL-DLP and every other
 * supported contract resolves native BRGEMM. The runtime resolver also falls
 * back to AOCL-DLP when the host cannot execute the implicit native default.
 */
struct reorder_format_tag {
    packed_format format = packed_format::any;

    constexpr bool valid() const noexcept {
        return is_valid_packed_format(format);
    }

    constexpr bool concrete() const noexcept {
        return valid() && format != packed_format::any;
    }
};

constexpr packed_format resolve_packed_format(packed_format format,
        common::data_type_t wei_dtype, common::data_type_t src_dtype) noexcept {
    if (format != packed_format::any) return format;
    if (src_dtype == common::data_type_t::bf16
            && (wei_dtype == common::data_type_t::s4
                    || wei_dtype == common::data_type_t::u4))
        return packed_format::aocl_dlp;
    return packed_format::native_brgemm;
}

/// Backward-compatible dtype-only query. Without a source contract this cannot
/// identify A16W4 and therefore returns the generic weight-family default.
constexpr packed_format resolve_packed_format(
        packed_format format, common::data_type_t wei_dtype) noexcept {
    return resolve_packed_format(format, wei_dtype, common::data_type_t::none);
}

constexpr packed_format resolve_packed_format(const reorder_format_tag &tag,
        common::data_type_t wei_dtype, common::data_type_t src_dtype) noexcept {
    return resolve_packed_format(tag.format, wei_dtype, src_dtype);
}

constexpr packed_format resolve_packed_format(
        const reorder_format_tag &tag, common::data_type_t wei_dtype) noexcept {
    return resolve_packed_format(tag, wei_dtype, common::data_type_t::none);
}

constexpr bool is_format_directed_matmul_algo(
        common::matmul_algo_t algo) noexcept {
    return algo == common::matmul_algo_t::aocl_dlp_blocked
            || algo == common::matmul_algo_t::native_brgemm_blocked
            || algo == common::matmul_algo_t::moe_custom_kernel;
}

constexpr packed_format packed_format_for_matmul_algo(
        common::matmul_algo_t algo) noexcept {
    switch (algo) {
        case common::matmul_algo_t::aocl_dlp_blocked:
            return packed_format::aocl_dlp;
        case common::matmul_algo_t::native_brgemm_blocked:
            return packed_format::native_brgemm;
        case common::matmul_algo_t::moe_custom_kernel:
            return packed_format::moe_custom_kernel;
        default: return packed_format::unspecified;
    }
}

constexpr common::matmul_algo_t matmul_algo_for_packed_format(
        packed_format format) noexcept {
    switch (format) {
        case packed_format::aocl_dlp:
            return common::matmul_algo_t::aocl_dlp_blocked;
        case packed_format::native_brgemm:
            return common::matmul_algo_t::native_brgemm_blocked;
        case packed_format::moe_custom_kernel:
        case packed_format::moe_custom_kernel_split_halves:
            return common::matmul_algo_t::moe_custom_kernel;
        case packed_format::any:
        case packed_format::unspecified: return common::matmul_algo_t::none;
    }
    return common::matmul_algo_t::none;
}

constexpr bool packed_format_matches_matmul_algo(
        packed_format format, common::matmul_algo_t algo) noexcept {
    return (algo == common::matmul_algo_t::moe_custom_kernel
                   && is_moe_custom_kernel_format(format))
            || packed_format_for_matmul_algo(algo) == format;
}

constexpr packed_format resolve_packed_format(const reorder_format_tag &tag,
        common::data_type_t wei_dtype, common::data_type_t src_dtype,
        common::matmul_algo_t configured_algo) noexcept {
    if (tag.format != packed_format::any)
        return resolve_packed_format(tag, wei_dtype, src_dtype);
    const packed_format configured
            = packed_format_for_matmul_algo(configured_algo);
    return configured != packed_format::unspecified
            ? configured
            : resolve_packed_format(tag, wei_dtype, src_dtype);
}

constexpr packed_format resolve_packed_format(const reorder_format_tag &tag,
        common::data_type_t wei_dtype,
        common::matmul_algo_t configured_algo) noexcept {
    return resolve_packed_format(
            tag, wei_dtype, common::data_type_t::none, configured_algo);
}

} // namespace lowoha
} // namespace zendnnl

#endif // ZENDNNL_LOWOHA_REORDER_FORMAT_TAG_HPP
