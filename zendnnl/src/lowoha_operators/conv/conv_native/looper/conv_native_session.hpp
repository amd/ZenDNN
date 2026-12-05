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

#ifndef LOWOHA_CONV_NATIVE_SESSION_HPP
#define LOWOHA_CONV_NATIVE_SESSION_HPP

#include "lowoha_operators/conv/conv_native/common/conv_native_families.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/looper/native_engine_session.hpp"

namespace zendnnl {
namespace lowoha {
namespace conv {
namespace native {

// The per-thread state of a plan's engine around the looper's units, held
// as the native BRGEMM's sessions hold it (native_engine_session_t):
// conv_engine_acquire before each unit a thread runs, with the plan's
// engine fields (once per thread, again only when the grid changes, as the
// session decides); conv_engine_release on every thread of the looper's
// region once its units are done.  The vector engine holds no state, and
// while the tables hold no family of another engine both are empty.  The
// looper calls them under kConvHasAccelFamilies (if constexpr): a call in
// an OpenMP region, even of an empty function, changes the code the
// compiler outlines for the region, and a plan of the vector engine runs
// the code it ran without them.  An engine with state defines its session
// where it is detected.

/// Acquires engine E's session for a plan of that engine.
template <matmul::native::native_engine_t E
        = matmul::native::native_engine_t::accel>
inline void conv_engine_acquire(
        const matmul::native::native_plan_engine_t &engine) {
    if constexpr (kConvHasAccelFamilies)
        if (engine.id == E)
            matmul::native::native_engine_session_t<E>::acquire(engine);
}

/// Releases engine E's session after a plan of that engine.
template <matmul::native::native_engine_t E
        = matmul::native::native_engine_t::accel>
inline void conv_engine_release(
        const matmul::native::native_plan_engine_t &engine) {
    if constexpr (kConvHasAccelFamilies)
        if (engine.id == E)
            matmul::native::native_engine_session_t<E>::release();
}

} // namespace native
} // namespace conv
} // namespace lowoha
} // namespace zendnnl

#endif // LOWOHA_CONV_NATIVE_SESSION_HPP
