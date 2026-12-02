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

#ifndef MATMUL_NATIVE_COMMON_NATIVE_NUMERICS_HPP
#define MATMUL_NATIVE_COMMON_NATIVE_NUMERICS_HPP

// The last include of every planning and cost TU, and of no header: the
// pragma below applies to every function defined after it in the TU.
// Each product of the cost arithmetic is rounded on its own (never fused
// into a multiply-add), so a plan does not depend on the compiler and
// matches the tuner's plan mirror.
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#endif // MATMUL_NATIVE_COMMON_NATIVE_NUMERICS_HPP
