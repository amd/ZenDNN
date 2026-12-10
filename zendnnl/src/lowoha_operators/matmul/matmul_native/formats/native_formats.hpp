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

#ifndef MATMUL_NATIVE_FORMATS_NATIVE_FORMATS_HPP
#define MATMUL_NATIVE_FORMATS_NATIVE_FORMATS_HPP

#include <cstddef>
#include <cstdint>
#include <iterator>

#include "lowoha_operators/matmul/matmul_native/common/native_format_desc.hpp"
#include "lowoha_operators/matmul/matmul_native/formats/bf16/bf16_format.hpp"
#include "lowoha_operators/matmul/matmul_native/formats/f16/f16_format.hpp"
#include "lowoha_operators/matmul/matmul_native/formats/f32/f32_format.hpp"
#include "lowoha_operators/matmul/matmul_native/formats/s4/s4_format.hpp"
#include "lowoha_operators/matmul/matmul_native/formats/s8/s8_format.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// The weight formats, the descriptors of their modules (formats/<fmt>/).
/// Indexed by native_format_t.
inline constexpr native_format_desc_t kNativeFormats[] = {kNativeBf16Format,
        kNativeS8Format, kNativeS4Format, kNativeF32Format, kNativeF16Format};

/// Whether row i of kNativeFormats is the descriptor of native_format_t(i),
/// for every row, so that a row added in the wrong place fails to compile.
constexpr bool native_formats_in_order() {
    for (size_t i = 0; i < std::size(kNativeFormats); ++i)
        if (kNativeFormats[i].id != static_cast<native_format_t>(i))
            return false;
    return true;
}
static_assert(native_formats_in_order(),
        "a row per format module, in native_format_t order");

/// A row per format: a new enumerator, which comes before count, fails to
/// compile on every compiler until its module's row is in kNativeFormats.
static_assert(std::size(kNativeFormats)
                == static_cast<size_t>(native_format_t::count),
        "a row of kNativeFormats per native_format_t");

/// No two rows store one weight type: a weight's format is found by its type
/// (native_format_of, native_geometry, the masks of the quantized and the
/// grouped types, the planner's problem, the weight cache key, the tuning
/// file's dtype key), so a format over the type of another fails to compile
/// until those take a format id.
constexpr bool native_formats_of_distinct_types() {
    for (size_t i = 0; i < std::size(kNativeFormats); ++i)
        for (size_t j = 0; j < i; ++j)
            if (kNativeFormats[j].wei_dt == kNativeFormats[i].wei_dt)
                return false;
    return true;
}
static_assert(native_formats_of_distinct_types(), "a weight type per format");

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_FORMATS_NATIVE_FORMATS_HPP
