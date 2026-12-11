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

#ifndef MATMUL_NATIVE_BRGEMM_FAMILIES_INT8_INT8_UARCH_HPP
#define MATMUL_NATIVE_BRGEMM_FAMILIES_INT8_INT8_UARCH_HPP

#include <cstdint>

#include "lowoha_operators/matmul/matmul_native/common/native_uarch_flag_desc.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// int8_wide_dot: the machine's INT8 dot products issue well beyond the rate
/// of its other paths, faster than a call of 32 columns, which broadcasts or
/// flips its source once per two of them, keeps up with.  The CPUs measured so
/// have it by their identity.  Its readers, through native_int8_wide_dot: the
/// rules of the per-channel INT8 tile (int8_wide_min_m and int8_u8_src at -1,
/// which the INT4 plans take as they build on INT8's) and the group matmul's
/// u8 source where it measures no rates.
inline constexpr native_uarch_flag_desc_t kNativeInt8WideDotFlag
        = {native_uarch_flag_t::int8_wide_dot, "int8_wide_dot",
                {{kNativeExtCacheVendor, 0x1A, 0x50, 0x5F}}, 1};

/// Whether flags, a mask of the machine model's flags (UarchParams::flags),
/// holds int8_wide_dot.
constexpr bool native_int8_wide_dot(uint32_t flags) {
    return native_has_flag(flags, kNativeInt8WideDotFlag.id);
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_FAMILIES_INT8_INT8_UARCH_HPP
