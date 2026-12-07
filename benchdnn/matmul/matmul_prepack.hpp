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

#ifndef _MATMUL_PREPACK_HPP_
#define _MATMUL_PREPACK_HPP_

#include <string>
#include <utility>
#include <vector>

#include "lowoha_operators/reorder/lowoha_reorder.hpp"
#include "matmul_lowoha.hpp"

namespace zendnnl {
namespace benchdnn {
namespace matmul {

using zendnnl::lowoha::packed_format;
using zendnnl::lowoha::reorder_format_tag;

/**
 * @brief What one prepack of a weight is made from: the layout and the
 *        prepack parameters the call must match.
 */
struct prepack_request_t {
    packed_format format = packed_format::any;
    data_type_t wei = data_type_t::none;
    data_type_t src = data_type_t::none; ///< Effective source of the call.
    int64_t K = 0;
    int64_t N = 0;
    int64_t ldb = 0;
    bool transposed = false;
    int sym_group_size = 0;

    /** @brief "native_brgemm, src s8, group 128": the layout @c any
     *         resolves to, the source and the group. */
    std::string describe() const;
};

/**
 * @brief A weight packed by reorder_direct into a buffer BenchDNN owns, so
 *        it can flush it by address. The call reads it where it lies.
 */
class packed_weight_t {
public:
    packed_weight_t() = default;
    ~packed_weight_t();
    packed_weight_t(const packed_weight_t &) = delete;
    packed_weight_t &operator=(const packed_weight_t &) = delete;
    packed_weight_t(packed_weight_t &&other) noexcept;
    packed_weight_t &operator=(packed_weight_t &&other) noexcept;

    /** @brief Packs @p raw for @p request; on failure stays empty and says why. */
    bool pack(const void *raw, const prepack_request_t &request,
            std::string &why);
    void reset();

    bool empty() const { return data_ == nullptr; }
    void *data() const { return data_; }
    size_t bytes() const { return bytes_; }
    const prepack_request_t &request() const { return request_; }

    /** @brief The kernel that reads this weight: the layout's
     *         format-directed reader, or @p requested for @c any. */
    matmul_algo_t reader(matmul_algo_t requested) const;

    /** @brief Points @p params at this weight: mem_format_b 'r', its tag,
     *         its capacity, its reader and no weight cache. */
    void apply(matmul_params &params) const;

private:
    void *data_ = nullptr;
    size_t bytes_ = 0;
    prepack_request_t request_;
};

/**
 * @brief Why a call cannot read prepacked weights at all, or an empty string.
 *
 * @param params The call's parameters, set for its raw weights.
 */
std::string prepack_refusal(const MatmulConfig &cfg,
        const global_options &options, const matmul_params &params);

/**
 * @brief The prepacks to try for a call, in order.
 *
 * The layout follows the call's kernel: a named blocked kernel fixes it;
 * weight-only S4/U4 runs on AOCL-DLP only, so it is packed for AOCL-DLP and
 * the library never derives a copy of its own; otherwise @c any, which
 * follows ZENDNNL_MATMUL_ALGO, then AOCL-DLP. The source type is the one the
 * kernel multiplies with (after dynamic quantization), and the symmetric
 * group follows the weight scale's shape, then 0.
 */
std::vector<prepack_request_t> prepack_candidates(const MatmulConfig &cfg,
        const matmul_params &params, int64_t K, int64_t N, int64_t ldb);

/**
 * @brief True when two outputs of the same call agree within the rounding of
 *        their type (a different kernel may sum in another order).
 *
 * @param n Number of elements.
 */
bool outputs_agree(const void *out, const void *ref, data_type_t dt, size_t n);

} // namespace matmul
} // namespace benchdnn
} // namespace zendnnl

#endif
