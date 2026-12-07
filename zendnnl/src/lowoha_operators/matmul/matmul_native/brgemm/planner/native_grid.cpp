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

int64_t native_slice_makespan(const native_grid_t &g, int M, int workers,
        int bytes, int64_t bound, native_traversal_t traversal) {
    const int64_t tiles = static_cast<int64_t>(g.m_blocks) * g.n_tiles;
    if (tiles <= 0) return 0;
    const int64_t full = native_tile_work(g.nr, g.mb, bytes);
    const int64_t per = tiles / workers, extra = tiles % workers;
    const int64_t most = per + (extra > 0 ? 1 : 0);
    const int last = M - (g.m_blocks - 1) * g.mb;
    if (last >= g.mb) return most * full;
    const int64_t m = g.m_blocks;
    const int64_t lighter = full - native_tile_work(g.nr, last, bytes);
    if (traversal == native_traversal_t::n_inner) {
        // The tiles of the last row block are the last n_tiles of the order.
        const int64_t first_last = tiles - g.n_tiles;
        int64_t busiest = 0, err = 0, t0 = 0;
        for (int w = 0; w < workers; ++w) {
            err += extra;
            const bool longer = err >= workers;
            if (longer) err -= workers;
            const int64_t t1 = t0 + per + (longer ? 1 : 0);
            const int64_t lasts
                    = std::max<int64_t>(0, t1 - std::max(t0, first_last));
            busiest = std::max(busiest, (t1 - t0) * full - lasts * lighter);
            if (busiest >= bound) return bound;
            t0 = t1;
        }
        return busiest;
    }
    // Slice [t0, t1) holds floor(t1 / m) - floor(t0 / m) tiles of the last
    // row block; t0 mod m carries from one slice to the next.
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

native_grid_t native_makespan_grid(const native_plan_ctx_t &c,
        const native_grid_t &base, native_traversal_t order) {
    const native_problem_t &p = c.p;
    const heuristic_params_t &hp = c.hp;
    const int M = p.M, N = p.N;
    const bool int8 = c.int8;
    const int bytes = c.bytes;
    const int workers = std::max(1, c.threads);
    if (base.n_tiles <= 0 || base.m_blocks <= 0) return base;
    native_grid_t best = base;
    int64_t best_work = native_gain_bound(
            native_slice_makespan(base, M, workers, bytes,
                    std::numeric_limits<int64_t>::max(), order),
            hp.min_gain_pct);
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
            // the column tiles, and but for row groups of any team dividing
            // both.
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
            const int64_t work = native_slice_makespan(
                    g, M, workers, bytes, best_work, order);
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

int native_idle_col_groups(const native_plan_t &q, int M, int dt, int bytes,
        int64_t bound, bool any_team) {
    const int top = any_team ? std::min({q.n_tiles, q.threads, dt})
                             : std::gcd(std::gcd(q.n_tiles, q.threads), dt);
    const int unit = std::max(1, q.row_unit);
    const int64_t row_units = (static_cast<int64_t>(M) + unit - 1) / unit;
    int best = 0;
    int64_t best_work = bound;
    for (int g = top; g >= 1; --g) {
        if (!any_team && top % g != 0) continue;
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
        return native_slice_makespan(native_grid_of(q), M,
                std::max(1, q.threads), bytes,
                std::numeric_limits<int64_t>::max(), q.traversal);
    const int unit = std::max(1, q.row_unit);
    const int64_t row_units = (static_cast<int64_t>(M) + unit - 1) / unit;
    return native_row_group_work(q, g, row_units, M, bytes);
}

native_partition_load_t native_partition_load(
        const native_plan_t &q, int M, double src_bytes, double wei_bytes) {
    native_partition_load_t out;
    const int64_t tiles = static_cast<int64_t>(q.m_blocks) * q.n_tiles;
    if (q.unit_tiles > 0 || tiles <= 0 || q.mb < 1
            || (q.traversal == native_traversal_t::m_inner && q.sb_blocks > 0
                    && q.sb_blocks < q.m_blocks))
        return out;
    const int workers = static_cast<int>(
            std::max<int64_t>(1, std::min<int64_t>(q.threads, tiles)));
    const int g = q.col_groups;
    const bool groups = g > 0 && g <= workers && workers == q.threads
            && q.n_tiles >= g
            && (native_row_groups_any_shape(q.kind)
                    || (workers % g == 0 && q.n_tiles % g == 0));
    int64_t most = 0;
    double reads = 0;
    // A worker of count tiles, lasts of them of the last row block of last
    // rows, over blocks distinct row blocks and cols column tiles.
    const auto take = [&](int64_t count, int64_t lasts, int64_t last,
                              int64_t blocks, int64_t cols) {
        most = std::max(most, (count - lasts) * q.mb + lasts * last);
        const int64_t rows
                = lasts > 0 ? (blocks - 1) * q.mb + last : blocks * q.mb;
        reads = std::max(reads,
                static_cast<double>(rows) * src_bytes
                        + static_cast<double>(cols) * q.nr * wei_bytes);
    };
    if (!groups) {
        const int64_t m = q.m_blocks, n = q.n_tiles;
        const int last = M - (q.m_blocks - 1) * q.mb;
        const bool n_inner = q.traversal == native_traversal_t::n_inner;
        for (int w = 0; w < workers; ++w) {
            const int64_t t0 = tiles * w / workers;
            const int64_t t1 = tiles * (w + 1) / workers;
            if (t1 <= t0) continue;
            if (n_inner)
                take(t1 - t0,
                        std::max<int64_t>(0, t1 - std::max(t0, tiles - n)),
                        last, (t1 - 1) / n - t0 / n + 1,
                        std::min<int64_t>(n, t1 - t0));
            else
                take(t1 - t0, t1 / m - t0 / m, last,
                        std::min<int64_t>(m, t1 - t0),
                        (t1 - 1) / m - t0 / m + 1);
        }
        out.work = most * q.nr;
        out.reads = reads;
        return out;
    }
    const int unit = std::max(1, q.row_unit);
    const int64_t row_units = (static_cast<int64_t>(M) + unit - 1) / unit;
    const auto row_at = [&](int w) {
        return std::min<int64_t>(M, row_units * w / workers * unit);
    };
    for (int g0 = 0; g0 < workers; g0 += g) {
        const int size = std::min(g, workers - g0);
        const int64_t rows = row_at(g0 + size) - row_at(g0);
        if (rows <= 0) continue;
        const int64_t blocks = (rows + q.mb - 1) / q.mb;
        const int64_t last = rows - (blocks - 1) * q.mb;
        const int64_t n = blocks * q.n_tiles;
        for (int w = g0; w < g0 + size; ++w) {
            const int64_t u0 = n * (w - g0) / size;
            const int64_t u1 = n * (w - g0 + 1) / size;
            if (u1 <= u0) continue;
            take(u1 - u0, u1 / blocks - u0 / blocks, last,
                    std::min(blocks, u1 - u0),
                    (u1 - 1) / blocks - u0 / blocks + 1);
        }
    }
    out.work = most * q.nr;
    out.reads = reads;
    return out;
}

int native_domain_col_groups(
        const native_plan_t &q, int dt, bool any_team, bool uneven_cols) {
    if (!any_team) return std::gcd(std::gcd(q.n_tiles, q.threads), dt);
    const int de = std::min(std::max(1, dt), std::max(1, q.threads));
    int g = std::max(1, std::min(de, q.n_tiles));
    while (de % g != 0 || (!uneven_cols && q.n_tiles % g != 0))
        --g;
    return g;
}

int native_traffic_col_groups(const native_plan_t &q, int M, int N, int K,
        int elem, double wei_elem, int dt, int64_t l3_share, bool any_team,
        bool uneven_cols) {
    const int workers = q.threads;
    const int de = std::min(dt, workers);
    const int g = native_domain_col_groups(q, dt, any_team, uneven_cols);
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

namespace {

/// The bytes L3 domain d's threads w0 .. w1 read under the plan's grid in
/// row groups of g threads (0: the slice), as native_groups_traffic_holds
/// weighs them.
double domain_traffic(const native_plan_t &q, int g, int w0, int w1, int M,
        int K, int elem, double wei_elem, int64_t l3_share) {
    const int workers = q.threads;
    const double share = static_cast<double>(l3_share);
    const double slab = static_cast<double>(q.nr) * K * wei_elem;
    const double slabs = static_cast<double>(w1 - w0) * slab;
    const int64_t n = q.n_tiles;
    if (g <= 0) {
        const int64_t m = q.m_blocks, tiles = m * n;
        const int64_t t0 = tiles * w0 / workers, t1 = tiles * w1 / workers;
        const int64_t cols = t1 > t0 ? (t1 - 1) / m - t0 / m + 1 : 0;
        const double a = static_cast<double>(M) * K * elem;
        if (a + slabs <= share) return a + static_cast<double>(cols) * slab;
        const double sweeps = static_cast<double>(tiles) / workers / m;
        int64_t starts = std::min<int64_t>(w1 - w0, m);
        if (w1 - w0 <= 64) {
            starts = 0;
            for (int w = w0; w < w1; ++w) {
                const int64_t phase = tiles * w / workers % m;
                bool seen = false;
                for (int v = w0; v < w && !seen; ++v)
                    seen = tiles * v / workers % m == phase;
                starts += seen ? 0 : 1;
            }
        }
        return a * sweeps * static_cast<double>(starts)
                + static_cast<double>(cols) * slab;
    }
    const int unit = std::max(1, q.row_unit);
    const int64_t row_units = (static_cast<int64_t>(M) + unit - 1) / unit;
    const auto row_at = [&](int w) {
        return std::min<int64_t>(M, row_units * w / workers * unit);
    };
    // The columns of threads i0 .. i1 of the group of g0 .. g0 + size, as
    // native_partition_t splits the group's tiles (its row blocks of each
    // column tile, column by column).
    const auto part_cols
            = [&](int g0, int size, int i0, int i1, int64_t &c0, int64_t &c1) {
        const int64_t rows = row_at(g0 + size) - row_at(g0);
        const int64_t blocks = (rows + q.mb - 1) / q.mb;
        const int64_t units = blocks * n;
        const int64_t u0 = units * i0 / size, u1 = units * i1 / size;
        c0 = u1 > u0 ? u0 / blocks : 0;
        c1 = u1 > u0 ? (u1 - 1) / blocks + 1 : 0;
    };
    // Each column tile of a thread sweeps its group's rows; the last group,
    // of the threads left, has more tiles a thread.
    int64_t rows = 0, swept = 0, cols = 0;
    const int j0 = w0 / g, j1 = (w1 - 1) / g;
    for (int j = j0; j <= j1; ++j) {
        const int64_t r
                = row_at(std::min(workers, (j + 1) * g)) - row_at(j * g);
        rows += r;
        swept += r * ceil_div(q.n_tiles, std::min(g, workers - j * g));
    }
    const int s0 = std::min(g, workers - j0 * g);
    const int s1 = std::min(g, workers - j1 * g);
    if (j1 - j0 >= 2 || (w0 == j0 * g && (j1 > j0 || w1 == j0 * g + s0))
            || (j1 > j0 && w1 == j1 * g + s1)) {
        cols = n;
    } else if (j0 == j1) {
        int64_t c0 = 0, c1 = 0;
        part_cols(j0 * g, s0, w0 - j0 * g, w1 - j0 * g, c0, c1);
        cols = c1 - c0;
    } else {
        int64_t a0 = 0, a1 = 0, b0 = 0, b1 = 0;
        part_cols(j0 * g, s0, w0 - j0 * g, s0, a0, a1);
        part_cols(j1 * g, s1, 0, w1 - j1 * g, b0, b1);
        cols = std::min(n, (a1 - a0) + (b1 - b0));
    }
    const double src = static_cast<double>(rows) * K * elem;
    return (src + slabs <= share ? src : static_cast<double>(swept) * K * elem)
            + static_cast<double>(cols) * slab;
}

} // namespace

bool native_groups_traffic_holds(const native_plan_t &q, int g, int ref, int M,
        int K, int elem, double wei_elem, int dt, int64_t l3_share) {
    const int workers = q.threads;
    if (g == ref || workers <= 1 || q.n_tiles < 1 || q.m_blocks < 1)
        return true;
    const int de = std::max(1, dt);
    for (int w0 = 0; w0 < workers; w0 += de) {
        const int w1 = std::min(workers, w0 + de);
        if (domain_traffic(q, g, w0, w1, M, K, elem, wei_elem, l3_share)
                > domain_traffic(
                        q, ref, w0, w1, M, K, elem, wei_elem, l3_share))
            return false;
    }
    return true;
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
