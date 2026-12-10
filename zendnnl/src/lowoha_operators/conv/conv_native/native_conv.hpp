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

#ifndef LOWOHA_CONV_NATIVE_NATIVE_CONV_HPP
#define LOWOHA_CONV_NATIVE_NATIVE_CONV_HPP

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include "lowoha_operators/conv/conv_native/common/conv_native_inplace.hpp"
#include "lowoha_operators/conv/lowoha_conv_common.hpp"

namespace zendnnl {
namespace lowoha {
namespace conv {
namespace native {

/// Runs a convolution on the native direct convolution. Success; or
/// unimplemented, with the reason in the API log, for a call it does not
/// take, which conv_kernel_wrapper hands to another algorithm; or failure.
status_t native_conv(const void *input, const void *filter, const void *bias,
        void *output, bool is_weights_const, const conv_params &params);

/// Calls native_conv has run on the calling thread.
uint64_t native_conv_runs();

/// The [CONV.NATIVE] line of the plan of params' convolution, without
/// running it; the reason after "declined:" for a call native_conv refuses;
/// empty for types or dims of no packed filter.
std::string native_plan_line(const conv_params &params);

/// Bytes of the packed filter of params' convolution; 0 for types other than
/// bf16 or u8 / s8 over s8, or dims of no packed filter.
size_t native_packed_bytes(const conv_params &params);

/// Packs filter (params.weight_layout, not native) into dst's
/// native_packed_bytes(params) bytes; failure where those are 0.
status_t native_prepack(
        const void *filter, void *dst, const conv_params &params);

/// Drops every cached packed filter (clear_conv_native_weight_caches).
void native_cache_clear();

/// The raw filter another algorithm reads for a call: the caller's own,
/// held from rewrites in place while this lives, or, where a native call
/// rewrote the filter's buffer in place, the raw filter rebuilt out of its
/// image: kept for the buffer (kept), or for this call alone (owned).
struct conv_raw_filter_t {
    const void *filter = nullptr;
    bool rebuilt = false;
    std::optional<conv_raw_hold_t> hold;
    std::shared_ptr<const void> kept;
    struct free_t {
        void operator()(void *p) const;
    };
    std::unique_ptr<void, free_t> owned;
};

/// The raw filter of params at filter for another algorithm (raw.filter);
/// with keep (a constant filter at weight cache mode 1 or 2), one rebuilt
/// out of an image written in place is kept (conv_cached_unpack). Failure,
/// logged, where its bytes lie in an image other than its own or hold a
/// damaged image, or where the rebuilt filter's buffer cannot be allocated.
status_t native_raw_filter(const conv_params &params, const void *filter,
        bool keep, conv_raw_filter_t &raw);

} // namespace native
} // namespace conv
} // namespace lowoha
} // namespace zendnnl

#endif // LOWOHA_CONV_NATIVE_NATIVE_CONV_HPP
