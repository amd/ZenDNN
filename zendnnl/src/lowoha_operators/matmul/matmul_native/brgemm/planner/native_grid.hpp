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

#ifndef MATMUL_NATIVE_BRGEMM_PLANNER_NATIVE_GRID_HPP
#define MATMUL_NATIVE_BRGEMM_PLANNER_NATIVE_GRID_HPP

#include <algorithm>
#include <cstdint>
#include <limits>

#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_config.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_family_plan.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_planner.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_format.hpp"

// The tile grid of the rules: the makespan, the work of the busiest worker,
// the column groups of the schedules.  Planning code only.

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// The pack width, at most kNativeMaxCallCols: the widest tile of a plan
/// without a pinned nr of a family without tile_cols.
inline int native_pack_tile_cols(const native_plan_ctx_t &c) {
    return std::min(c.p.pack_nr, kNativeMaxCallCols);
}

/// A tile of 64 or 128 columns of several slabs of kind's kernels
/// (native_slab_cols): slabs of kNativeMaxCallCols columns, each inside one
/// pack block (the kernel reads a slab with the block's stride), of whole
/// blocks or of one block; wider slabs (F16_PH's 64 columns) each two pack
/// blocks of kNativeMaxCallCols, as the tile of one such slab.
bool native_slab_tile_width(native_kernel_kind_t kind, int nr, int pack_nr);

/// Rows per call of a tile of nr columns: the mr pin, else tall_rows from
/// tall_cols columns, else tile_rows; tall_cols 0: tile_rows at every width.
int native_call_rows(const heuristic_params_t &hp, int nr, int tall_cols);

/// The threads of a team of at most threads that a plan of tiles tiles keeps:
/// every kept thread has at least min_tiles_per_thread tiles, and one thread
/// stays. The plan's team, the pinned col_groups check and the F16_PH wide
/// tile balance check all take it from here.
inline int64_t native_retained_threads(
        int64_t tiles, int64_t threads, int min_tiles_per_thread) {
    return std::max<int64_t>(1,
            std::min<int64_t>(
                    threads, tiles / std::max(1, min_tiles_per_thread)));
}

/// A tile grid of the makespan rule.
struct native_grid_t {
    int nr = 0;
    int mr = 0;
    int mb = 0;
    int m_blocks = 0;
    int n_tiles = 0;
};

native_grid_t native_grid_of(const native_plan_t &q);

/// The work a candidate must stay below to replace one of work work: keep
/// percent of it, rounded up, with keep = 100 - gain_pct.
int64_t native_gain_bound(int64_t work, int gain_pct);

/// A tile's work per element of K: with bytes its bytes (B slab and A rows,
/// a row of A bytes units to a column of B, row_byte_units), else its
/// multiply-adds.
int64_t native_tile_work(int nr, int rows, int bytes);

/// The work of the busiest of workers workers (at least 1) taking the tiles
/// of g in slices of the order of traversal: m_inner, the row blocks of
/// each column tile; n_inner, the column tiles of each row block, whose last
/// n_tiles tiles are the last row block's.  Above bound only whether it is
/// below bound counts.
int64_t native_slice_makespan(const native_grid_t &g, int M, int workers,
        int bytes, int64_t bound = std::numeric_limits<int64_t>::max(),
        native_traversal_t traversal = native_traversal_t::m_inner);

/// The grid of the makespan rule, from base, the grid of the narrowing and
/// the row split.  Per tile width, the pinned nr, else the widest tile down
/// by halves to the width of base (a narrower tile would leave the threads
/// alternate cache lines of each weight block): the M block before the row
/// split and, with the row split, the most row blocks that take each further
/// round of the team.  The busiest worker's work in slices of the order
/// decides: a candidate replaces base only below min_gain_pct percent less
/// than base's work, and the earlier candidate wins a tie.
native_grid_t native_makespan_grid(const native_plan_ctx_t &c,
        const native_grid_t &base, native_traversal_t order);

/// The work of all tiles of the plan's grid, per element of K.
int64_t native_grid_work(const native_plan_t &q, int M, int bytes);

/// The work, per element of K, of the busiest worker of row groups of g
/// workers, the last of those left (native_partition_t): its group's column
/// tiles over the most rows a group of its size takes, of the row_units row
/// units of M in proportion to the group's workers, split evenly over them
/// (whole column tiles where they divide, else an even share and one more
/// row block).  The idle rule picks row groups by it and the narrow-N rule
/// weighs them by it.
int64_t native_row_group_work(
        const native_plan_t &q, int g, int64_t row_units, int M, int bytes);

/// The row groups whose busiest worker has less work than bound, the most
/// column groups on a tie: col_groups, or 0 when none.  Column groups of a
/// family of row groups of any team (any_team) are at most the column
/// tiles, the team and the L3 domain, the last group taking the threads
/// left; others divide all three.
int native_idle_col_groups(const native_plan_t &q, int M, int dt, int bytes,
        int64_t bound, bool any_team);

/// The work of the busiest worker of the plan, per element of K: its slice
/// in the plan's traversal, or the column tiles of its row group over the
/// most rows a group takes.  A plan of the blocks schedule is weighed as the
/// slice of its grid.
int64_t native_busiest_work(const native_plan_t &q, int M, int bytes);

/// The busiest workers of plan q of M rows, as native_partition_t deals its
/// tiles to min(threads, tiles) workers (their slices in the plan's
/// traversal, or its row groups): the most output elements of a worker, and
/// the most bytes a worker reads per element of K, src_bytes for each of
/// the source rows of its tiles and wei_bytes for each weight column of its
/// column tiles; both -1 for a plan of the blocks schedule or of
/// superblocks.
struct native_partition_load_t {
    int64_t work = -1;
    double reads = -1;
};
native_partition_load_t native_partition_load(
        const native_plan_t &q, int M, double src_bytes, double wei_bytes);

/// The row groups of an L3 domain's threads.  Row groups of any team
/// (any_team) take the domain's threads of the team (dt, at most the
/// team), or the largest divisor of them within the column tiles (with
/// uneven_cols) or dividing the column tiles, so that no group spans two
/// domains; the last group takes the threads left (native_partition_t).
/// Other plans take the groups that divide the team, the column tiles and
/// the domain.
int native_domain_col_groups(
        const native_plan_t &q, int dt, bool any_team, bool uneven_cols);

/// col_groups of the traffic rule, or 0 for the slice: when the source and the
/// B slabs of a domain's threads exceed the domain's share of L3, the schedule
/// whose L3 domains read fewer source and weight bytes from memory.  In the
/// slice the threads of a domain read the source once per sweep and per
/// distinct row block their slices start at, and their share of the weight.
/// With row groups of g threads a domain reads only its rows of the source
/// (once, or once per column tile of a thread when they do not fit either) and
/// the whole weight once per row group, of native_domain_col_groups, which a
/// team that is not a multiple of the domain, or column tiles that are not a
/// multiple of the groups, keep.  Source elements are elem bytes, weight
/// elements wei_elem bytes; any_team and uneven_cols as
/// native_domain_col_groups.
int native_traffic_col_groups(const native_plan_t &q, int M, int N, int K,
        int elem, double wei_elem, int dt, int64_t l3_share, bool any_team,
        bool uneven_cols);

/// Whether row groups of g threads of the plan's team (the last taking the
/// threads left, native_partition_t) read, in every L3 domain of dt threads,
/// at most the bytes the plan's grid reads there in row groups of ref
/// threads (0: in slices of the m_inner order).  A domain reads the weight
/// columns its threads take once, and the source: in row groups, its
/// groups' rows, once where they and its threads' B slabs fit l3_share, else
/// each group's once per column tile of one of its threads (of the last
/// group, of fewer threads, more); in the slice, all rows, once where they
/// and the slabs fit, else once per sweep and per distinct row block the
/// slices of its threads start at (the terms of native_traffic_col_groups).
/// Source elements are elem bytes, weight elements wei_elem bytes.
bool native_groups_traffic_holds(const native_plan_t &q, int g, int ref, int M,
        int K, int elem, double wei_elem, int dt, int64_t l3_share);

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_PLANNER_NATIVE_GRID_HPP
