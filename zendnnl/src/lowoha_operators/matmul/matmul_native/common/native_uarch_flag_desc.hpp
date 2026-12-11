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

#ifndef MATMUL_NATIVE_COMMON_NATIVE_UARCH_FLAG_DESC_HPP
#define MATMUL_NATIVE_COMMON_NATIVE_UARCH_FLAG_DESC_HPP

#include <cstdint>

#include "lowoha_operators/matmul/matmul_native/common/cost_model.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_types.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

// The description of a flag of the machine model (native_uarch_flag_desc_t),
// which the module of the type whose rules read it gives as a constant and
// the registry (brgemm/families/native_uarch_flags.hpp) gathers.

/// CPUs of one vendor and family: those whose CPUID leaf 0 EBX is
/// vendor_ebx, of family family and of a model in model_min to model_max
/// (native_cpuid_identity_t).
struct native_cpu_models_t {
    uint32_t vendor_ebx;
    int family;
    int model_min;
    int model_max;
};

/// Whether the CPU of identity id is one of cpus.
constexpr bool native_cpu_of(
        const native_cpu_models_t &cpus, const native_cpuid_identity_t &id) {
    return id.vendor_ebx == cpus.vendor_ebx && id.family == cpus.family
            && id.model >= cpus.model_min && id.model <= cpus.model_max;
}

/// The most ranges of CPUs a flag lists.
inline constexpr int kNativeMaxFlagCpus = 4;

/// A flag of the machine model (UarchParams::flags): its id, the name of its
/// item (<name>=0|1 of ZENDNNL_MATMUL_NATIVE_UARCH, of a tuning file's machine
/// model and of the schema dump's uarch), and the CPUs whose identity sets it
/// (detect_uarch): its first cpu_count ranges of cpus, the others zero.
struct native_uarch_flag_desc_t {
    native_uarch_flag_t id;
    const char *name;
    native_cpu_models_t cpus[kNativeMaxFlagCpus];
    int cpu_count;
};

/// Whether flag f lists its CPUs as the registry takes them: cpu_count
/// ranges from 0 to kNativeMaxFlagCpus, each of a vendor and of models in
/// order, and every entry past them zero, so that a range is never left out
/// of the count.
constexpr bool native_flag_cpus_valid(const native_uarch_flag_desc_t &f) {
    if (f.cpu_count < 0 || f.cpu_count > kNativeMaxFlagCpus) return false;
    for (int i = 0; i < kNativeMaxFlagCpus; ++i) {
        const native_cpu_models_t &c = f.cpus[i];
        if (i < f.cpu_count ? c.vendor_ebx == 0 || c.family < 0
                                || c.model_min < 0 || c.model_min > c.model_max
                            : c.vendor_ebx != 0 || c.family != 0
                                || c.model_min != 0 || c.model_max != 0)
            return false;
    }
    return true;
}

/// Whether the identity of the CPU id sets flag f: id is one of its CPUs.
constexpr bool native_flag_of_cpu(
        const native_uarch_flag_desc_t &f, const native_cpuid_identity_t &id) {
    for (int i = 0; i < f.cpu_count; ++i)
        if (native_cpu_of(f.cpus[i], id)) return true;
    return false;
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_COMMON_NATIVE_UARCH_FLAG_DESC_HPP
