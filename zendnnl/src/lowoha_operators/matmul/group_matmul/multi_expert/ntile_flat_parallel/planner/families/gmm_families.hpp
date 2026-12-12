/*******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *******************************************************************************/

/// The planner families, one per format of formats/formats.hpp and in its
/// order, checked at compile time: a format without a family, a family out of
/// order or one that builds on a family not listed fails to build.  A new
/// format adds its family here (planner/families/<family>/<family>_family.hpp).

#ifndef ZENDNNL_GROUP_MATMUL_NTILE_FLAT_PARALLEL_PLANNER_FAMILIES_GMM_FAMILIES_HPP
#define ZENDNNL_GROUP_MATMUL_NTILE_FLAT_PARALLEL_PLANNER_FAMILIES_GMM_FAMILIES_HPP

#include <iterator>

#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/formats/formats.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/planner/families/bf16/bf16_family.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/planner/families/f16/f16_family.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/planner/families/s4/s4_family.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/planner/families/s8/s8_family.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace ntile_flat_parallel {
namespace planner {

inline constexpr gmm_family_t kFamilies[] = {
        bf16_family(),
        f16_family(),
        s8_family(),
        s4_family(),
};

inline constexpr int kFamilyCount = static_cast<int>(std::size(kFamilies));

namespace families_detail {

constexpr bool same_name(const char *a, const char *b) {
    if (a == nullptr || b == nullptr) return a == b;
    for (; *a != '\0' && *a == *b; ++a, ++b) {}
    return *a == *b;
}

constexpr bool listed(const char *name) {
    for (const gmm_family_t &f : kFamilies)
        if (same_name(f.name, name)) return true;
    return false;
}

constexpr bool families_hold() {
    if (kFamilyCount != nr32::kFormatCount) return false;
    for (int i = 0; i < kFamilyCount; ++i) {
        if (!same_name(kFamilies[i].name, nr32::kFormats[i].name)) return false;
        if (kFamilies[i].builds_on != nullptr
                && !listed(kFamilies[i].builds_on))
            return false;
    }
    return true;
}

} // namespace families_detail

static_assert(families_detail::families_hold(),
        "one planner family per format, named and ordered as kFormats, "
        "building only on listed families");

/// The family of the format at `format` in kFormats; a row out of the table
/// plans with the first family's rules.
inline const gmm_family_t &family_of(const int format) {
    return kFamilies[format >= 0 && format < kFamilyCount ? format : 0];
}

} // namespace planner
} // namespace ntile_flat_parallel
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // ZENDNNL_GROUP_MATMUL_NTILE_FLAT_PARALLEL_PLANNER_FAMILIES_GMM_FAMILIES_HPP
