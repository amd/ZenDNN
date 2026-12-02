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

#ifndef MATMUL_NATIVE_BRGEMM_LOOPER_NATIVE_FAMILY_EXEC_HPP
#define MATMUL_NATIVE_BRGEMM_LOOPER_NATIVE_FAMILY_EXEC_HPP

#include "lowoha_operators/matmul/matmul_native/brgemm/families/bf16/bf16_exec.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/families/f16/f16_exec.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/families/f32/f32_exec.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_exec.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/looper/native_exec.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/looper/native_family_traits.hpp"

// Every family's execution code (operands, preparation, block traits, M = 1
// kernels, inline in the family's <type>_exec.hpp) and traits: the looper's
// TU alone includes it, as the inline per-call code is compiled once.

#endif // MATMUL_NATIVE_BRGEMM_LOOPER_NATIVE_FAMILY_EXEC_HPP
