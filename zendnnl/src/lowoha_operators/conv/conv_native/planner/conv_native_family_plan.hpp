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

#ifndef LOWOHA_CONV_NATIVE_FAMILY_PLAN_HPP
#define LOWOHA_CONV_NATIVE_FAMILY_PLAN_HPP

#include <cstdint>

#include "lowoha_operators/conv/conv_native/planner/conv_native_planner.hpp"

namespace zendnnl {
namespace lowoha {
namespace conv {
namespace native {

/// A family's steps of the planner, the row its module gives
/// (families/<type>/<type>_plan.hpp): the tile width the heuristic takes of
/// a problem over ocb blocks of output channels, before the overrides and
/// the kernels' caps bound it.
struct conv_family_plan_t {
    conv_family_t family;
    int (*tile_nr)(const conv_problem_t &p, int64_t ocb);
};

/// The family's wide tile (conv_family_desc_t::wide_nr) over two blocks or
/// more; one block's below.
inline int conv_wide_tile_nr(const conv_problem_t &p, int64_t ocb) {
    return ocb >= 2 ? conv_family(p.family).wide_nr : 32;
}

} // namespace native
} // namespace conv
} // namespace lowoha
} // namespace zendnnl

#endif // LOWOHA_CONV_NATIVE_FAMILY_PLAN_HPP
