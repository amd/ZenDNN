/********************************************************************************
# * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# *
# * Licensed under the Apache License, Version 2.0 (the "License");
# * you may not use this file except in compliance with the License.
# * You may obtain a copy of the License at
# *
# *     http://www.apache.org/licenses/LICENSE-2.0
# *
# * Unless required by applicable law or agreed to in writing, software
# * distributed under the License is distributed on an "AS IS" BASIS,
# * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# * See the License for the specific language governing permissions and
# * limitations under the License.
# *******************************************************************************/
#ifndef _CONV_BENCHDNN_HPP_
#define _CONV_BENCHDNN_HPP_

#include <string>

#include "benchdnn.hpp"

namespace zendnnl {
namespace benchdnn {
namespace conv {

/**
 * @brief Benchmarks LOWOHA conv_direct over the convolutions of an input file
 *
 * Each line (CSV, '#' comments and blank lines ignored):
 *   name, n, ic, ih, iw, oc, kh, kw, sh, sw, ph, pw
 *   [, dt, post, algo, layout, threads, iters, warmup_iters]
 *   [, dil=D[:D]] [, groups=G] [, depthwise=1]
 * ph is P (top and bottom) or T:B, pw P or L:R. dt: u8s8u8 (default),
 * u8s8s8, u8s8f32, u8s8bf16, s8s8s8, s8s8u8, bf16 (bf16 output), bf16f32,
 * f32. post: none, relu (default), add, add_relu, sum, sum_relu (the
 * residual of a u8 or s8 output with its own scale and zero point), relu6,
 * silu, gelu_erf, gelu_tanh, sigmoid, hardswish, hardsigmoid. algo: native,
 * onednn, reference, or empty for ZENDNNL_CONV_ALGO. layout: oihw (default),
 * ohwi, hwio (the default of a grouped or depthwise filter). threads: 0 for
 * OpenMP's. The key=value fields go
 * anywhere after the twelfth: dil the dilation (1: dense), groups G groups
 * of IC / G inputs and OC / G outputs, depthwise one group per input
 * channel. Reports the average and best milliseconds per call and GFLOPS
 * (benchdnn/doc/conv.md).
 */
int bench(const std::string &in_filename, const std::string &out_filename,
        const InputMode inputMode, const global_options &options,
        const bool isLOWOHA, size_t cache_size);

} // namespace conv
} // namespace benchdnn
} // namespace zendnnl

#endif
