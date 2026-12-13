/*******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *******************************************************************************/

/// The planner's input: everything a call's plan reads.  A rule, a config
/// filter or a tuning-file match may read only what is here, so that a plan
/// dump given the same problem, machine and settings plans the same.

#ifndef ZENDNNL_GROUP_MATMUL_NTILE_FLAT_PARALLEL_PLANNER_GMM_PROBLEM_HPP
#define ZENDNNL_GROUP_MATMUL_NTILE_FLAT_PARALLEL_PLANNER_GMM_PROBLEM_HPP

#include "lowoha_operators/matmul/group_matmul/common/grp_matmul_constants.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/kernel/nr32_ukernel.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/planner/gmm_types.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace ntile_flat_parallel {
namespace planner {

struct gmm_problem_t {
    // The layer: fixed for a routed layer or a grouped call site.
    /// Its format's row in nr32::kFormats, as nr32::format_index gives it.
    int format = 0;
    api_kind api = api_kind::routed;
    /// W13's epilogue: the gated activation it fuses, or plain.
    nr32::epilogue ep = nr32::epilogue::plain;
    /// W2 runs after W13 in the same call.
    bool fused = false;
    /// The layer's experts, which the call's rows are spread over (a compact
    /// grouped call's operations are only some of them).
    int experts = 0;
    /// W13's K (the hidden size) and N (twice the intermediate size under a
    /// gated epilogue), and W2's K and N, zero when the call is not fused.
    int k13 = 0;
    int n13 = 0;
    int k2 = 0;
    int n2 = 0;

    // The call.
    /// The threads the call asks for.
    int threads = 0;
    /// A routed call's tokens and slots per token; a grouped call's tokens
    /// as its reduce counts them (its rows without one) and its reduce's
    /// slots (1 without one).
    int tokens = 0;
    int topk = 1;
    /// Rows over all experts, rows of the busiest expert, and experts with
    /// any row.
    int rows = 0;
    int max_rows = 0;
    int active = 0;
    /// Decode when no expert has more than kDecodeMaxM rows.
    grp_matmul_phase phase = grp_matmul_phase::decode;
};

/// The intermediate size: W2's K when the call is fused, else W13's output
/// columns.
constexpr int intermediate(const gmm_problem_t &p) {
    return p.fused ? p.k2 : nr32::gated(p.ep) ? p.n13 / 2 : p.n13;
}

/// W13's epilogue as the config's `act` filter names it.
constexpr const char *act_name(const nr32::epilogue ep) {
    switch (ep) {
        case nr32::epilogue::swiglu_pairs: return "swiglu_oai";
        case nr32::epilogue::silu_split: return "silu";
        case nr32::epilogue::gelu_split: return "gelu";
        default: return "none";
    }
}

/// Fills the call part of `p` that its `n` experts' row counts give, and the
/// phase they make.
inline void set_rows(gmm_problem_t &p, const int *rows, const int n) {
    p.rows = 0;
    p.max_rows = 0;
    p.active = 0;
    for (int e = 0; e < n; ++e) {
        p.rows += rows[e];
        p.max_rows = rows[e] > p.max_rows ? rows[e] : p.max_rows;
        p.active += rows[e] > 0 ? 1 : 0;
    }
    p.phase = classify_grp_matmul_phase(p.max_rows);
}

} // namespace planner
} // namespace ntile_flat_parallel
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // ZENDNNL_GROUP_MATMUL_NTILE_FLAT_PARALLEL_PLANNER_GMM_PROBLEM_HPP
