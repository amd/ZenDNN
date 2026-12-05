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

#ifndef LOWOHA_CONV_NATIVE_CALL_HPP
#define LOWOHA_CONV_NATIVE_CALL_HPP

#include "lowoha_operators/conv/conv_native/looper/conv_native_looper.hpp"
#include "lowoha_operators/conv/lowoha_conv_common.hpp"

namespace zendnnl {
namespace lowoha {
namespace conv {
namespace native {

/// A family's steps of the call (native_conv.cpp), the row its module gives
/// (families/<type>/<type>_call.hpp): its quantization of the execution's
/// arguments from params (nullptr: none), and the type of the bias of a
/// call whose params give it none.
struct conv_family_call_t {
    conv_family_t family;
    void (*quantization)(const conv_params &params, conv_exec_args_t &args);
    data_type_t (*bias_dt)(const conv_params &params);
};

} // namespace native
} // namespace conv
} // namespace lowoha
} // namespace zendnnl

#endif // LOWOHA_CONV_NATIVE_CALL_HPP
