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

#ifndef NATIVE_ALGO_COMPAT_HPP
#define NATIVE_ALGO_COMPAT_HPP

// build.sh defines this when the target worktree has the post-LibXSMM enum.
// Older comparison builds call the same blocked/caching implementation
// native_brgemm (ID 10); current builds call it native_brgemm_blocked (ID 3).
inline constexpr zendnnl::common::matmul_algo_t native_brgemm_blocked_compat() {
#ifdef ZENDNNL_HAS_NATIVE_BRGEMM_BLOCKED
    return zendnnl::common::matmul_algo_t::native_brgemm_blocked;
#else
    return zendnnl::common::matmul_algo_t::native_brgemm;
#endif
}

#endif
