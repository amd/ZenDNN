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

#ifndef MATMUL_NATIVE_BRGEMM_PLANNER_NATIVE_COST_MODEL_HPP
#define MATMUL_NATIVE_BRGEMM_PLANNER_NATIVE_COST_MODEL_HPP

#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_config.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_machine.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_planner.hpp"
#include "lowoha_operators/matmul/matmul_native/common/cost_model.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// Threads of one L3 domain the plan of p takes: domain_threads, else
/// native_plan_domain_cores.
int native_plan_domain_threads(
        const UarchParams &uarch, const heuristic_params_t &hp);

/// Threads of one L3 domain whose link the memory terms divide: the cores
/// of a domain (native_plan_domain_cores) for a team on shared cores
/// (shared_cores), else native_plan_domain_threads.
int native_plan_link_threads(
        const UarchParams &uarch, const heuristic_params_t &hp);

/// Cycles per KiB one thread streams from memory while its L3 domain
/// streams: cm_mem_cycles, or, at 0, the machine's UarchParams::mem_cycles
/// (2400 where not measured) over the square root of
/// native_plan_link_threads.
double native_plan_mem_cycles(
        const UarchParams &uarch, const heuristic_params_t &hp);

/// Cycles per KiB one core streams weights at most: cm_stream_cycles, or, at
/// -1, the machine's UarchParams::stream_cycles (600 where not measured).
int native_plan_stream_cycles(
        const UarchParams &uarch, const heuristic_params_t &hp);

/// Percent more cycles per row a call of more than cm_short_rows rows
/// takes: cm_tall_pct, or, at -1, 12.5 per doubling of
/// native_plan_link_threads past 8, at most 50.
double native_plan_tall_pct(
        const UarchParams &uarch, const heuristic_params_t &hp);

/// The modeled time of a plan, in cycles of the busiest worker.
struct native_plan_cost_t {
    /// Kernel calls, slab re-reads of the later calls of each K pass and
    /// source rows a tile reads from L3.
    double core = 0;
    /// The weight tiles the worker streams, from memory or, for the second
    /// read of a tile in one L3 domain, from L3, and the time its weight
    /// stream idles behind the calls after the first of each K pass: of
    /// every tile, or of its first cm_sync_tiles tiles where one core
    /// streams faster than the link's time per KiB for the threads of its
    /// domain (the domain's other streams fill the link).
    double memory = 0;
    /// max(core, memory) plus cm_overlap_pct percent of the smaller.
    double cycles = 0;
    /// Of memory, the cycles of the worker's share of its domain's weight
    /// stream (and of its second reads from L3), without the idle.
    double stream = 0;
    /// KiB of that share.
    double stream_kib = 0;
};

/// What the core of the cost model gives a family's tile terms.
struct native_tile_inputs_t {
    double elem = 0; ///< bytes of a weight element of the format
    /// Bytes of a source element as the family multiplies it.
    double src_bytes = 0;
    double wei_bytes = 0; ///< native_plan_weight_bytes
    /// Percent of L1 a pass is weighed against: l1_pct, at -1 or 0 all of L1.
    int l1_pct = 100;
    /// l1d_bytes times l1_pct: compared with 100 times a byte count.
    int64_t l1_pct_bytes = 0;
};

/// What a family gives the cost model of its tile.
struct native_tile_terms_t {
    int slab_cols = 32; ///< columns of one call
    int pass_cols = 32; ///< columns of one K pass of the INT8 tile
    int mr = 1; ///< rows of one call
    int kc = 1; ///< K of one pass of rows calls
    int passes = 1; ///< K passes of rows calls
    /// Groups over K; each call adds per group one f32 multiply-add per row
    /// and output vector.
    int groups = 0;
    bool l1_fit = false; ///< a later call of a pass reads the slab from L1
    /// The L2 share a tile's source rows and slab over all of K must fit for
    /// the source rows to come back from L2.
    double l2_share = 0;
    /// The accumulator sets of a call of rows rows at nv vectors, over which
    /// a step takes the path's latency; null: one.
    int (*kernel_sets)(int rows, int nv) = nullptr;
    /// The K passes and their L1 fit of a tile of rows rows, which follow
    /// its rows; null: passes and l1_fit.
    void (*row_passes)(const native_plan_t &q, const native_problem_t &p,
            const native_tile_terms_t &t, int step_k, int64_t l1_pct_bytes,
            int rows, int &passes, bool &l1_fit)
            = nullptr;
};

/// The tile terms of a plan of rows calls (BF16, FP32, F16, F16_PH): its
/// slab, rows per call and K passes of kc, the fit of a pass's slab and
/// call rows in L1 and the bf16_l2_pct share of L2; true.
bool native_rows_tile_terms(const native_plan_t &q, const native_problem_t &p,
        const UarchParams &uarch, const heuristic_params_t &hp,
        const native_tile_inputs_t &in, native_tile_terms_t &t);

/// True where one core streams weights slower than its share of its L3
/// domain's link: native_plan_mem_cycles below native_plan_stream_cycles.
/// At a tie
/// (16 threads to a domain at the defaults) neither this nor the link's
/// filling of the idle (native_plan_cost_t::memory) holds.
bool native_plan_core_streams(
        const UarchParams &uarch, const heuristic_params_t &hp);

/// True for the INT8 tiles the model prices on their K passes: a route of
/// the channel class (the INT8 tile's calls, K passes and weight bytes; the
/// per-group tile batches its groups instead).
bool native_plan_cost_int8(const native_problem_t &p);

/// Bytes a tile streams per weight element of p: its format's element bytes
/// plus, for a format of group scales only, the group's scale
/// (wei_scale_bytes over the group size).
double native_plan_weight_bytes(const native_problem_t &p);

/// True while the weights of p (N x K elements of the weight type) take at
/// most cm_group_l3_pct percent of the L3 of the domains plan q's team
/// spans (native_plan_domain_threads threads to a domain).
bool native_plan_groups_fit_l3(const native_problem_t &p,
        const native_plan_t &q, const UarchParams &uarch,
        const heuristic_params_t &hp);

/// True while the busiest worker of the slice of q (ceil(n_tiles / threads)
/// column tiles) takes at least cm_group_skew_pct percent of the mean
/// column tiles per thread.
bool native_plan_slice_skewed(
        const native_plan_t &q, const heuristic_params_t &hp);

/// The modeled time of plan q of a problem p of a priced route
/// (native_route_desc_t::priced) on uarch with the cost inputs of hp; zero
/// for another.  A call takes one multiply-add step per K of a word of its
/// family over the planes of the weight's format, over source elements of
/// the family's operand bits and output vectors of its vector columns: an
/// F16 call one FMA a K row of two-byte weights over source rows widened to
/// f32, an F16_PH call (q.kind) one a K row of 32 weights.  An INT8 call
/// takes K in quads at the plan's call width and rows per call, and on the
/// channel class the K pass follows the tile's rows
/// (native_int8_pass_quads).  A call of the group class is priced on its
/// per-group tile: the INT8 call over all of K, weight elements of
/// native_plan_weight_bytes, and per group one FMA per row and output
/// vector.  Weight tiles a worker visits are streamed once; under row
/// groups each tile is read once per row group, from memory once per L3
/// domain the threads of its column group span (the threads of the team
/// taken in order, domain_threads to a domain), and from L3 for the other
/// reads of the domain while the domain's weight bytes times cm_reuse_pct
/// percent fit its l3_pct share.  Row groups of a family of row groups of
/// any team that do not divide the team or the column tiles are priced as
/// native_partition_t splits them: a group's rows in proportion to its
/// threads, its tiles evenly over them, the tiles of a domain read once per
/// column its workers read.  Each domain's weight KiB, shared by its
/// threads, stream at the price of its threads: cm_mem_cycles
/// (native_plan_mem_cycles) times its threads, at most domain_threads, over
/// the threads of its link (native_plan_link_threads), at least the
/// one-core rate (native_plan_stream_cycles, at most cm_mem_cycles); a full
/// domain of one thread a core at cm_mem_cycles.  With full_domains every
/// domain streams, and its link limits the streams, as a full one does.  A
/// plan of the blocks schedule is weighed as the slice of its grid.  No
/// allocation.
native_plan_cost_t native_plan_cost(const native_plan_t &q,
        const native_problem_t &p, const UarchParams &uarch,
        const heuristic_params_t &hp, bool full_domains = false);

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_PLANNER_NATIVE_COST_MODEL_HPP
