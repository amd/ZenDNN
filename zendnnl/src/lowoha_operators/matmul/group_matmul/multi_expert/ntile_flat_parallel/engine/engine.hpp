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

/// The engine, N-tile flat parallel's looper.  Both APIs run their calls
/// here: a routed call once it has routed its tokens to expert-major rows, a
/// grouped call with its operations' rows.  It describes the call to the
/// planner (planner/gmm_planner.hpp), which plans it, and runs the plan: it
/// decides only which thread takes which unit and which threads join a unit
/// the plan lets them share, and names no weight type, the plans and packs it
/// runs carrying their format.

#ifndef ZENDNNL_GROUP_MATMUL_NTILE_FLAT_PARALLEL_ENGINE_ENGINE_HPP
#define ZENDNNL_GROUP_MATMUL_NTILE_FLAT_PARALLEL_ENGINE_ENGINE_HPP

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

#include <omp.h>
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/engine/profile.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/engine/schedule.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/engine/scratch.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/engine/source.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/formats/formats.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/ntile_flat_parallel.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/ntile_flat_parallel_config.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/pack/nr32_pack.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/planner/gmm_planner.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/planner/gmm_problem.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/tile/nr32_tile.hpp"
#include "lowoha_operators/matmul/lowoha_common.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace ntile_flat_parallel {
namespace detail {

/// A tile's operands besides its columns: its source rows, its expert's bias
/// row, and where its output rows go.
struct tile_io {
    nr32::tile_source src;
    const void *bias = nullptr;
    nr32::bias_kind bias_t = nr32::bias_kind::none;
    void *dst = nullptr;
    int ldc = 0;
};

/// What the engine runs: `n` experts, expert e's `rows[e]` rows from
/// `S.offset[e]` on, through W13 with its plan's epilogue and, when `fused`,
/// W2; then the weighted `reduce` of `reduce_cols` columns, if any.  `fmt`
/// and `api` pick the call's settings; `tokens` and `topk` complete the
/// call's problem (planner/gmm_problem.hpp).
struct engine_t {
    int n = 0;
    /// The layer's experts, which the `e` filter reads (0: `n`): a compact
    /// grouped call runs only some of them.
    int experts = 0;
    const int *rows = nullptr;
    const nr32::format_desc *fmt = nullptr;
    api_kind api = api_kind::routed;
    int tokens = 0;
    int topk = 1;
    bool fused = false;
    float wei_bytes = 2.0f;
    int K13 = 0;
    int K2 = 0;
    /// What each projection's kernels read.
    source_spec src13, src2;
    /// W2's destination scale, which its s8 rows' scales carry.
    float src2_scale = 1.0f;
    const nr32::pack_layout *l13 = nullptr;
    const nr32::pack_layout *l2 = nullptr;
    const nr32::tile_plan *p13 = nullptr;
    const nr32::tile_plan *p2 = nullptr;
    const nr32::packed_expert *const *packs13 = nullptr;
    const nr32::packed_expert *const *packs2 = nullptr;
    const group_matmul_moe_postop_params *reduce = nullptr;
    int reduce_cols = 0;
    bool reduce_f16 = false;
    /// Both projections' outputs, and the reduce's, are f32 rather than the
    /// format's output type.
    bool out_f32 = false;
    int num_threads = 0;
};

/// Runs `E` on the calling thread's scratch, whose `offset` the caller has
/// set.  The front end gives the rows, on every thread of the region:
/// `prologue()`, which may run worksharing loops, before any unit;
/// `before_w13(run)` before a W13 unit reads row run `run`, which in a shared
/// queue runs on every thread that takes the unit's chunks, at once and more
/// than once for a run; `w13(block)` and
/// `w2(block)`, a block's tile operands; and `op1_row(e, row)`, Op1's output
/// row (f32 with `out_f32`, else the format's output type), which a fused
/// call whose W2 reads rows the call makes (`source_spec::made`) quantizes
/// or converts into the scratch's once its run's W13 units are done.
template <typename Front>
status_t run_engine(const engine_t &E, const Front &front) {
    const bool prof_on = prof::on();
    const uint64_t prof_t0 = prof_on ? prof::now_ns() : 0;
    scratch_t &S = scratch();
    const size_t es = E.src13.elem_bytes();
    const nr32::tile_plan *const p2 = E.fused ? E.p2 : nullptr;
    planner::gmm_problem_t prob;
    prob.format = nr32::format_index(*E.fmt);
    prob.api = E.api;
    prob.ep = E.p13->ep;
    prob.fused = E.fused;
    prob.experts = E.experts > 0 ? E.experts : E.n;
    prob.k13 = E.K13;
    prob.n13 = E.l13->desc.N;
    prob.k2 = E.fused ? E.K2 : 0;
    prob.n2 = E.fused ? E.l2->desc.N : 0;
    prob.threads = E.num_threads;
    prob.tokens = E.tokens;
    prob.topk = E.topk;
    planner::set_rows(prob, E.rows, E.n);
    const call_settings settings = call_settings_for(prob);
    const planner::gmm_call_plan_t cp = planner::plan_call(prob, settings,
            l2_budget_bytes(*E.fmt, E.api), planner::runtime_machine());
    const queue_t q = planner::plan_queue(
            S, E.rows, E.n, prob, cp, *E.p13, E.K13, p2, E.K2, es, E.wei_bytes);
    prepare_queue(S, q, *E.p13, p2);
    static const bool s_plan_line
            = zendnnl::error_handling::apilog_verbose_enabled();
    if (s_plan_line) {
        zendnnl::error_handling::apilog_verbose(
                planner::plan_line(prob, cp, q, settings.k));
    }
    std::atomic<int> next_unit {0};
    std::vector<prof::thread_times> prof_times(prof_on ? E.num_threads : 0);
    std::atomic<int> prof_team {0};
    const uint64_t prof_region = prof_on ? prof::now_ns() : 0;

    // The region reaches the calling thread's buffers through `S`, a
    // reference, so the workers share them.
    const unit_t *const plan = S.queue.data();
    const row_block_t *const blocks = S.blocks.data();
    const row_run_t *const runs = S.runs.data();
    source_rows &src2 = S.src2;

#pragma omp parallel num_threads(E.num_threads)
    {
        const int tid = omp_get_thread_num();
        // Null on every thread of the team or on none (prof_times holds the
        // whole team): the prologue's barriers, which differ with the
        // profile, must match across the team.
        prof::thread_times *const pt
                = prof_on && tid < static_cast<int>(prof_times.size())
                ? &prof_times[tid]
                : nullptr;
        uint64_t units_begin = 0;
        if (pt != nullptr) {
            if (tid == 0)
                prof_team.store(
                        omp_get_num_threads(), std::memory_order_relaxed);
            pt->start = prof::now_ns();
            uint64_t work = 0;
            front.prologue(&work);
            units_begin = prof::now_ns();
            pt->ns[prof::quant] = work;
            pt->ns[prof::quant_wait] = units_begin - pt->start - work;
        } else {
            front.prologue(nullptr);
        }
        const bool capture = test_api::s_capture_ntile_flat_parallel.load(
                std::memory_order_relaxed);
        const int hold = capture
                ? test_api::s_ntile_flat_parallel_hold_unit.load(
                          std::memory_order_relaxed)
                : -1;

        // Columns [col0, col1) of every block of `c`'s run, one chunk of
        // columns at a time.
        const auto w13_cols
                = [&](const unit_t &c, const int col0, const int col1) {
            const row_run_t run = runs[c.run];
            for (int col = col0; col < col1; col += q.chunk13) {
                const int width = std::min(q.chunk13, col1 - col);
                for (int i = run.block; i < run.block + run.blocks; ++i) {
                    const row_block_t b = blocks[i];
                    const tile_io io = front.w13(b);
                    nr32::run_tile(*E.p13, *E.l13, *E.packs13[b.e], b.rows,
                            io.src, io.bias, io.bias_t, io.dst, io.ldc, col,
                            width, E.out_f32);
                }
            }
        };
        const auto w2_cols
                = [&](const unit_t &c, const int col0, const int col1) {
            const int b0 = runs[c.run].block;
            const row_run_t &last = runs[c.run + c.runs - 1];
            for (int col = col0; col < col1; col += q.chunk2) {
                const int width = std::min(q.chunk2, col1 - col);
                for (int i = b0; i < last.block + last.blocks; ++i) {
                    const row_block_t b = blocks[i];
                    const tile_io io = front.w2(b);
                    nr32::run_tile(*E.p2, *E.l2, *E.packs2[b.e], b.rows, io.src,
                            io.bias, io.bias_t, io.dst, io.ldc, col, width,
                            E.out_f32);
                }
            }
        };
        // The test hold: a unit's first chunk of `n` columns, of a unit wider
        // than one chunk, waits unfinished for another thread to take the
        // next.
        const auto hold_for_sharer
                = [&](const unit_progress_t &p, const int n) {
            const auto until = std::chrono::steady_clock::now()
                    + std::chrono::seconds(2);
            bool shared = false;
            while (!(shared = p.col_next.load(std::memory_order_relaxed) > n)
                    && std::chrono::steady_clock::now() < until) {
                std::this_thread::yield();
            }
            test_api::s_ntile_flat_parallel_held_unit_shared.store(
                    shared, std::memory_order_relaxed);
        };
        // Takes unit u's columns through `cols`: all of them, or in a shared
        // queue the chunks still free of it, one at a time, while any is
        // left; true when this thread ended the unit.
        const auto take_unit = [&](const int u, const unit_t &c, const int step,
                                       const auto &cols) {
            if (!q.shared) {
                cols(c, c.col, c.col + c.width);
                if (capture) {
                    test_api::s_ntile_flat_parallel_chunks_run.fetch_add(
                            1, std::memory_order_relaxed);
                }
                return true;
            }
            unit_progress_t &p = S.progress[u];
            const int n = share_cols(
                    c.width, step, q.share_chunks, q.share_min_steps);
            bool ended = false;
            for (;;) {
                const int off
                        = p.col_next.fetch_add(n, std::memory_order_relaxed);
                if (off >= c.width) break;
                cols(c, c.col + off, c.col + std::min(c.width, off + n));
                if (capture) {
                    test_api::s_ntile_flat_parallel_chunks_run.fetch_add(
                            1, std::memory_order_relaxed);
                    if (u == hold && off == 0 && n < c.width)
                        hold_for_sharer(p, n);
                }
                if (p.chunks_left.fetch_sub(1, std::memory_order_acq_rel) == 1)
                    ended = true;
            }
            return ended;
        };

        run_units(S, q, next_unit, [&](const int u) {
            const unit_t c = plan[u];
            const uint64_t t0 = pt != nullptr ? prof::now_ns() : 0;
            if (u < q.n13) {
                front.before_w13(c.run);
                const uint64_t t1 = pt != nullptr ? prof::now_ns() : 0;
                const bool ended = take_unit(u, c, E.p13->step, w13_cols);
                const uint64_t t2 = pt != nullptr ? prof::now_ns() : 0;
                if (ended && E.fused
                        && S.left[c.run].fetch_sub(1, std::memory_order_acq_rel)
                                == 1) {
                    const row_run_t run = runs[c.run];
                    const row_block_t &head = blocks[run.block];
                    const row_block_t &tail
                            = blocks[run.block + run.blocks - 1];
                    for (int r = head.row;
                            E.src2.made() && r < tail.row + tail.rows; ++r) {
                        make_row(E.src2, front.op1_row(head.e, r), E.out_f32,
                                E.K2, src2, r);
                        if (E.src2.s8 && E.src2_scale != 1.0f)
                            scale_row(E.src2, src2, r, E.src2_scale);
                    }
                    S.ready[c.run].store(1, std::memory_order_release);
                }
                if (pt != nullptr) {
                    const uint64_t t3 = prof::now_ns();
                    pt->ns[prof::gather] += t1 - t0;
                    pt->ns[prof::w13] += t2 - t1;
                    pt->ns[prof::requant] += t3 - t2;
                }
                return;
            }
            for (int r = c.run; r < c.run + c.runs; ++r) {
                wait_for(S.ready[r], 1);
            }
            const uint64_t t1 = pt != nullptr ? prof::now_ns() : 0;
            take_unit(u, c, E.p2->step, w2_cols);
            if (pt != nullptr) {
                pt->ns[prof::ready_wait] += t1 - t0;
                pt->ns[prof::w2] += prof::now_ns() - t1;
            }
        });
        if (pt != nullptr) {
            pt->units_end = prof::now_ns();
            pt->ns[prof::claim] = pt->units_end - units_begin
                    - (pt->ns[prof::gather] + pt->ns[prof::w13]
                            + pt->ns[prof::requant] + pt->ns[prof::ready_wait]
                            + pt->ns[prof::w2]);
        }

        if (E.reduce != nullptr) {
#pragma omp barrier
            const uint64_t reduce_begin = pt != nullptr ? prof::now_ns() : 0;
            const int D = E.reduce_cols;
            const int cuts = col_chunks_per_row(
                    E.reduce->num_tokens, D, E.num_threads);
            const int span = col_chunk_span(D, cuts);
            // The region's end waits for the whole team: the loop's own
            // barrier would be a second one, and would count as reduce time.
#pragma omp for schedule(static) nowait
            for (int it = 0; it < E.reduce->num_tokens * cuts; ++it) {
                const int t = it / cuts;
                const int d0 = (it % cuts) * span;
                if (d0 < D) {
                    const int len = std::min(D, d0 + span) - d0;
                    if (E.out_f32) {
                        group_matmul_moe_postop_f32_cols(E.reduce, t, d0, len);
                    } else if (E.reduce_f16) {
                        group_matmul_moe_postop_f16_cols(E.reduce, t, d0, len);
                    } else {
                        group_matmul_moe_postop_bf16_cols(E.reduce, t, d0, len);
                    }
                }
            }
            if (pt != nullptr) {
                pt->reduce_end = prof::now_ns();
                pt->ns[prof::tail] = reduce_begin - pt->units_end;
                pt->ns[prof::reduce] = pt->reduce_end - reduce_begin;
            }
        }
    }
    if (prof_on) {
        prof::record(prob, cp.prompt, prof_times.data(),
                prof_team.load(std::memory_order_relaxed),
                prof_region - prof_t0, prof::now_ns() - prof_region);
    }
    if (S.bytes() > limits().scratch_keep_bytes) { S = scratch_t {}; }
    return status_t::success;
}

} // namespace detail
} // namespace ntile_flat_parallel
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // ZENDNNL_GROUP_MATMUL_NTILE_FLAT_PARALLEL_ENGINE_ENGINE_HPP
