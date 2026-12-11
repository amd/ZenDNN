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

#ifndef MATMUL_NATIVE_BRGEMM_FAMILIES_NATIVE_UARCH_FLAGS_HPP
#define MATMUL_NATIVE_BRGEMM_FAMILIES_NATIVE_UARCH_FLAGS_HPP

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <string_view>

#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_uarch.hpp"
#include "lowoha_operators/matmul/matmul_native/common/cost_model.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_types.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_uarch_flag_desc.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// The flags of the machine model, the descriptors of the modules that declare
/// them.  Row i is native_uarch_flag_t(i).  The detection, the items of a
/// machine model, its error texts and the schema dump read the table, so a new
/// flag is its enumerator, its module's descriptor and its row here.
inline constexpr native_uarch_flag_desc_t kNativeUarchFlags[]
        = {kNativeInt8WideDotFlag};

/// Whether row i of flags is the flag of id i, each of a name of its own and
/// of CPUs listed as native_flag_cpus_valid takes them.
template <size_t N>
constexpr bool native_uarch_flags_agree(
        const native_uarch_flag_desc_t (&flags)[N]) {
    for (size_t i = 0; i < N; ++i) {
        const std::string_view name
                = flags[i].name != nullptr ? flags[i].name : "";
        if (flags[i].id != static_cast<native_uarch_flag_t>(i) || name.empty()
                || !native_flag_cpus_valid(flags[i]))
            return false;
        for (size_t j = 0; j < i; ++j)
            if (name == flags[j].name) return false;
    }
    return true;
}
static_assert(native_uarch_flags_agree(kNativeUarchFlags),
        "a row per flag of the machine model, in native_uarch_flag_t order, "
        "each of a name of its own and of its CPUs, their count the ranges "
        "it lists");

/// A row per flag: a new enumerator, which comes before count, fails to compile
/// on every compiler until its module's row is in kNativeUarchFlags.
static_assert(std::size(kNativeUarchFlags)
                == static_cast<size_t>(native_uarch_flag_t::count),
        "a row of kNativeUarchFlags per flag of native_uarch_flag_t");
static_assert(static_cast<size_t>(native_uarch_flag_t::count) <= 32,
        "UarchParams::flags holds a bit per flag");

/// The flag whose item is named name; null for none.
constexpr const native_uarch_flag_desc_t *native_uarch_flag_named(
        std::string_view name) {
    for (const native_uarch_flag_desc_t &f : kNativeUarchFlags)
        if (name == f.name) return &f;
    return nullptr;
}

/// The flags of the CPU of identity id (each flag's cpus), as
/// UarchParams::flags.
constexpr uint32_t native_cpu_flags(const native_cpuid_identity_t &id) {
    uint32_t flags = 0;
    for (const native_uarch_flag_desc_t &f : kNativeUarchFlags)
        if (native_flag_of_cpu(f, id)) flags |= native_flag_bit(f.id);
    return flags;
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_FAMILIES_NATIVE_UARCH_FLAGS_HPP
