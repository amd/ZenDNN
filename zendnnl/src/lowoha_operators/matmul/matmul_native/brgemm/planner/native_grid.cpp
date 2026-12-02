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

#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_grid.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>

#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/native_kernel_registry.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/looper/native_family_traits.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_utils.hpp"

#include "lowoha_operators/matmul/matmul_native/common/native_numerics.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

namespace {

/// Row splits per tile width the makespan rule weighs.
constexpr int kMaxSplits = 6;

} // namespace

bool native_slab_tile_width(native_kernel_kind_t kind, int nr, int pack_nr) {
    const int slab = native_slab_cols(kind);
    if ((nr != 64 && nr != kNativeMaxTileCols) || nr <= slab) return false;
    if (slab > kNativeMaxCallCols) return pack_nr == kNativeMaxCallCols;
    return pack_nr > 0 && pack_nr % slab == 0
            && (nr % pack_nr == 0 || pack_nr % nr == 0);
}

int native_call_rows(const heuristic_params_t &hp, int nr, int tall_cols) {
    if (hp.mr > 0) return hp.mr;
    return tall_cols > 0 && nr >= tall_cols ? hp.tall_rows : hp.tile_rows;
}

int native_widest_tile(const native_plan_ctx_t &c) {
    return c.fam.tile_cols != nullptr ? c.fam.tile_cols(c)
                                      : native_pack_tile_cols(c);
}

native_grid_t native_grid_of(const native_plan_t &q) {
    native_grid_t g;
    g.nr = q.nr;
    g.mr = q.mr;
    g.mb = q.mb;
    g.m_blocks = q.m_blocks;
    g.n_tiles = q.n_tiles;
    return g;
}

int64_t native_gain_bound(int64_t work, int gain_pct) {
    const int64_t keep = 100 - std::clamp(gain_pct, 0, 100);
    return work / 100 * keep + (work % 100 * keep + 99) / 100;
}

int64_t native_tile_work(int nr, int rows, int bytes) {
    return bytes != 0
            ? static_cast<int64_t>(nr) + static_cast<int64_t>(rows) * bytes
            : static_cast<int64_t>(nr) * rows;
}

int64_t native_slice_makespan(
        const native_grid_t &g, int M, int workers, int bytes, int64_t bound) {
    const int64_t tiles = static_cast<int64_t>(g.m_blocks) * g.n_tiles;
    if (tiles <= 0) return 0;
    const int64_t full = native_tile_work(g.nr, g.mb, bytes);
    const int64_t per = tiles / workers, extra = tiles % workers;
    const int64_t most = per + (extra > 0 ? 1 : 0);
    const int last = M - (g.m_blocks - 1) * g.mb;
    if (last >= g.mb) return most * full;
    // Slice [t0, t1) holds floor(t1 / m) - floor(t0 / m) tiles of the last
    // row block; t0 mod m carries from one slice to the next.
    const int64_t m = g.m_blocks;
    const int64_t lighter = full - native_tile_work(g.nr, last, bytes);
    if (most * full - (most + m - 1) / m * lighter >= bound) return bound;
    const int64_t q0 = per / m, r0 = per % m;
    const int64_t q1 = (per + 1) / m, r1 = (per + 1) % m;
    int64_t busiest = 0, err = 0, phase = 0;
    for (int w = 0; w < workers; ++w) {
        err += extra;
        const bool longer = err >= workers;
        if (longer) err -= workers;
        phase += longer ? r1 : r0;
        int64_t lasts = longer ? q1 : q0;
        if (phase >= m) {
            phase -= m;
            ++lasts;
        }
        busiest = std::max(
                busiest, (longer ? per + 1 : per) * full - lasts * lighter);
    }
    return busiest;
}

native_grid_t native_makespan_grid(
        const native_plan_ctx_t &c, const native_grid_t &base) {
    const native_problem_t &p = c.p;
    const heuristic_params_t &hp = c.hp;
    const int M = p.M, N = p.N;
    const bool int8 = c.int8;
    const int bytes = c.bytes;
    const int workers = std::max(1, c.threads);
    if (base.n_tiles <= 0 || base.m_blocks <= 0) return base;
    native_grid_t best = base;
    int64_t best_work = native_gain_bound(
            native_slice_makespan(base, M, workers, bytes), hp.min_gain_pct);
    // No grid gives its busiest worker less than an even share of the least
    // total work: the widest tiles in one row block for bytes, every column
    // of the widest tiles times M for flops.
    const int widest = hp.nr > 0 ? hp.nr : native_widest_tile(c);
    if (widest <= 0) return base;
    const int64_t tiles = N / widest;
    const int64_t least = bytes != 0
            ? tiles * (widest + static_cast<int64_t>(M) * bytes)
            : tiles * widest * M;
    if ((least + workers - 1) / workers >= best_work) return base;
    for (int nr = widest;;) {
        native_grid_t g;
        g.nr = nr;
        g.n_tiles = nr > 0 ? N / nr : 0;
        g.mr = native_call_rows(hp, nr, c.fam.tall_cols);
        // A width of rows calls counts only with kernels for its rows per
        // call.
        const bool rows_served = int8
                || native_kernel_registry().covers(c.rd.family, g.mr, nr);
        const auto consider = [&](int mb) {
            g.mb = mb;
            g.m_blocks = ceil_div(M, mb);
            if (!rows_served || g.n_tiles <= 0 || g.m_blocks <= 0) return;
            // A pinned col_groups must still be legal: at most the team and
            // the column tiles, and but for row groups of any team (BF16)
            // dividing both.
            if (hp.col_groups > 0) {
                const int64_t team = std::max<int64_t>(1,
                        std::min<int64_t>(workers,
                                static_cast<int64_t>(g.m_blocks) * g.n_tiles
                                        / std::max(
                                                1, hp.min_tiles_per_thread)));
                if (native_row_groups_any_shape(c.rd.family)
                                ? hp.col_groups
                                        > std::min<int64_t>(team, g.n_tiles)
                                : g.n_tiles % hp.col_groups != 0
                                        || team % hp.col_groups != 0)
                    return;
            }
            const int64_t work
                    = native_slice_makespan(g, M, workers, bytes, best_work);
            if (work < best_work) {
                best = g;
                best_work = work;
            }
        };
        const int mb0
                = std::max(1, std::min(M, hp.mb > 0 ? hp.mb : hp.block_rows));
        consider(mb0);
        if (hp.mb == 0 && hp.row_split && g.n_tiles > 0 && g.mr > 0
                && mb0 > g.mr) {
            const int64_t n = g.n_tiles;
            int64_t blocks = ceil_div(M, mb0);
            int prev = mb0;
            int splits = 0;
            for (int i = 0; i < 4 * kMaxSplits && splits < kMaxSplits
                    && prev > g.mr && blocks < M;
                    ++i) {
                const int64_t rounds
                        = ((blocks + 1) * n + workers - 1) / workers;
                blocks = std::min<int64_t>(M, rounds * workers / n);
                const int mb = std::max(g.mr,
                        ceil_div(ceil_div(M, static_cast<int>(blocks)), g.mr)
                                * g.mr);
                if (mb < prev) {
                    consider(mb);
                    prev = mb;
                    ++splits;
                }
            }
        }
        if (hp.nr > 0 || nr <= hp.min_tile_cols || nr <= base.nr) break;
        nr /= 2;
    }
    return best;
}

int64_t native_grid_work(const native_plan_t &q, int M, int bytes) {
    const int last = M - (q.m_blocks - 1) * q.mb;
    return static_cast<int64_t>(q.n_tiles)
            * ((q.m_blocks - 1) * native_tile_work(q.nr, q.mb, bytes)
                    + native_tile_work(q.nr, last, bytes));
}

int64_t native_row_group_work(
        const native_plan_t &q, int g, int64_t row_units, int M, int bytes) {
    const int unit = std::max(1, q.row_unit);
    const int last = q.threads - (q.threads - 1) / g * g;
    int64_t work = 0;
    for (const int size : {g, last}) {
        const int64_t units = (row_units * size + q.threads - 1) / q.threads;
        const int rows = static_cast<int>(std::min<int64_t>(M, units * unit));
        const int64_t col = native_tile_work(q.nr, rows, bytes);
        work = std::max(work,
                q.n_tiles % size == 0 ? q.n_tiles / size * col
                                      : (q.n_tiles * col + size - 1) / size
                                + native_tile_work(
                                        q.nr, std::min(rows, q.mb), bytes));
    }
    return work;
}

int native_idle_col_groups(
        const native_plan_t &q, int M, int dt, int bytes, int64_t bound) {
    const int top = std::gcd(std::gcd(q.n_tiles, q.threads), dt);
    const int unit = std::max(1, q.row_unit);
    const int64_t row_units = (static_cast<int64_t>(M) + unit - 1) / unit;
    int best = 0;
    int64_t best_work = bound;
    for (int g = top; g >= 1; --g) {
        if (top % g != 0) continue;
        const int64_t work = native_row_group_work(q, g, row_units, M, bytes);
        if (work < best_work) {
            best = g;
            best_work = work;
        }
    }
    return best;
}

int64_t native_busiest_work(const native_plan_t &q, int M, int bytes) {
    const int g = q.col_groups;
    if (g <= 0)
        return native_slice_makespan(
                native_grid_of(q), M, std::max(1, q.threads), bytes);
    const int unit = std::max(1, q.row_unit);
    const int64_t row_units = (static_cast<int64_t>(M) + unit - 1) / unit;
    return native_row_group_work(q, g, row_units, M, bytes);
}

int native_domain_col_groups(const native_plan_t &q, int dt, bool any_team) {
    if (!any_team) return std::gcd(std::gcd(q.n_tiles, q.threads), dt);
    const int de = std::min(std::max(1, dt), std::max(1, q.threads));
    int g = std::max(1, std::min(de, q.n_tiles));
    while (de % g != 0)
        --g;
    return g;
}

int native_traffic_col_groups(const native_plan_t &q, int M, int N, int K,
        int elem, double wei_elem, int dt, int64_t l3_share, bool any_team) {
    const int workers = q.threads;
    const int de = std::min(dt, workers);
    const int g = native_domain_col_groups(q, dt, any_team);
    if (q.m_blocks <= 1 || workers <= 1) return 0;
    const double esz = elem;
    const double a = static_cast<double>(M) * K * esz;
    const double b = static_cast<double>(N) * K * wei_elem;
    const double slabs = static_cast<double>(de) * q.nr * K * wei_elem;
    const double share = static_cast<double>(l3_share);
    if (a + slabs <= share) return 0;
    const int64_t tiles = static_cast<int64_t>(q.m_blocks) * q.n_tiles;
    const double sweeps = static_cast<double>(tiles) / workers / q.m_blocks;
    // Distinct row blocks the slices of the first domain start at; past 64
    // threads per domain, as many as there can be.
    int starts = std::min(de, q.m_blocks);
    if (de <= 64) {
        starts = 0;
        for (int w = 0; w < de; ++w) {
            const int64_t phase = tiles * w / workers % q.m_blocks;
            bool seen = false;
            for (int v = 0; v < w && !seen; ++v)
                seen = tiles * v / workers % q.m_blocks == phase;
            starts += seen ? 0 : 1;
        }
    }
    const double slice = a * sweeps * starts + b * de / workers;
    const double rows = a * de / workers;
    const double rg_a = rows + slabs <= share
            ? rows
            : rows * static_cast<double>(ceil_div(q.n_tiles, g));
    const double rg = rg_a + b * de / g;
    return rg < slice ? g : 0;
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
