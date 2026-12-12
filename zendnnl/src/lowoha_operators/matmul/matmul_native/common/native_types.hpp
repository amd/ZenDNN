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

#ifndef MATMUL_NATIVE_COMMON_NATIVE_TYPES_HPP
#define MATMUL_NATIVE_COMMON_NATIVE_TYPES_HPP

#include <cstddef>
#include <cstdint>

#include "common/data_types.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

using zendnnl::common::data_type_t;

// The ids of the weight formats, the GGML formats, the flags of the machine
// model and the scale types, for the kernels' headers, which take them
// without the tables (native_format.hpp).  The id enums are the one shared
// file a new format or flag edits: its module and its registry row hold the
// rest.

/// How a weight is stored in the layout (native_format_desc_t).  count, kept
/// last, is the number of formats, not a format: the registry checks its
/// table against it (formats/native_formats.hpp).
enum class native_format_t : uint8_t { bf16, s8, s4, f32, f16, count };

/// The GGML block format of a weight the unpack normalized, which is stored as
/// a format of native_format_t (native_ggml_desc_t); none for every other
/// weight.  The values are stable and append-only: the rule feature ggml of a
/// tuning file holds them (native_tuning_file.cpp), so a new format takes the
/// next value, just before count, and no value is reused; each module pins
/// its own.  count, kept last, is not a format: the GGML registry checks its
/// table against it (formats/ggml/native_ggml_formats.hpp).
enum class native_ggml_t : uint8_t {
    none = 0,
    q4_0 = 1,
    q8_0 = 2,
    q4_k = 3,
    count
};

/// A flag of the machine model (UarchParams::flags): a fact of the CPU's
/// identity that no rate of the cost model gives, which the rules of a type
/// read.  The module of the type declares it and the registry lists it
/// (brgemm/families/native_uarch_flags.hpp); count, kept last, is not a flag.
enum class native_uarch_flag_t : uint8_t { int8_wide_dot, count };

/// The bit of flag f in a mask of flags.
constexpr uint32_t native_flag_bit(native_uarch_flag_t f) {
    return 1u << static_cast<unsigned>(f);
}

/// Whether flags, a mask of native_flag_bit, holds flag f.
constexpr bool native_has_flag(uint32_t flags, native_uarch_flag_t f) {
    return (flags & native_flag_bit(f)) != 0;
}

/// How a weight's scales are stored; the kernels and the tiles read each
/// exactly as f32.  A set of them is a mask of native_scale_bit.  Every
/// dispatch on one is a switch without a default, so a new scale type fails
/// to compile until each names it where switch warnings are errors (the GCC
/// and Clang builds); the cases that break fall to the 16-bit read, so a type
/// of another width or encoding takes a case of its own that returns, and its
/// bytes in native_scale_bytes.  The call checks refuse scales of a type
/// outside their format's contract (native_contract_t::scale_types), which
/// never holds none.
enum class native_scale_t : uint8_t { none, f32, f16, bf16 };

constexpr uint8_t native_scale_bit(native_scale_t s) {
    return static_cast<uint8_t>(1u << static_cast<unsigned>(s));
}

/// Bytes of one scale of type s.
constexpr size_t native_scale_bytes(native_scale_t s) {
    // One case per switch: the tiles' code of two tests, of f32 and of none.
    switch (s) {
        case native_scale_t::f32: return 4;
        case native_scale_t::f16:
        case native_scale_t::bf16:
        case native_scale_t::none: break;
    }
    switch (s) {
        case native_scale_t::none: return 0;
        case native_scale_t::f32:
        case native_scale_t::f16:
        case native_scale_t::bf16: break;
    }
    return 2;
}

/// The scale type of scales the call gives as dt; none for a type that no
/// scale type stores.
constexpr native_scale_t native_scale_of(data_type_t dt) {
    switch (dt) {
        case data_type_t::f32: return native_scale_t::f32;
        case data_type_t::f16: return native_scale_t::f16;
        case data_type_t::bf16: return native_scale_t::bf16;
        default: return native_scale_t::none;
    }
}

/// The data type a call gives scales of type s as, native_scale_of's
/// inverse; none for none.
constexpr data_type_t native_scale_dt(native_scale_t s) {
    switch (s) {
        case native_scale_t::f32: return data_type_t::f32;
        case native_scale_t::f16: return data_type_t::f16;
        case native_scale_t::bf16: return data_type_t::bf16;
        case native_scale_t::none: break;
    }
    return data_type_t::none;
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_COMMON_NATIVE_TYPES_HPP
