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

#include "lowoha_operators/matmul/matmul_native/common/kernel_cache.hpp"
#include "common/op_config.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/families/f16/f16_sources.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_bmm_pack_arena.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_epilogue.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_weight_cache.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

uint32_t get_weight_cache_capacity() {
    return common::matmul_config_t::instance().get_lru_cache_capacity();
}

void clear_all_weight_caches() {
    clear_native_weight_caches();
    release_native_bmm_pack_arenas();
    release_native_f16_sources();
    release_native_staged_rows();
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
