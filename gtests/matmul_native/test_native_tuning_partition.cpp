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

// Partition of the native BRGEMM.  For every strategy (slice in both tile
// orders, superblocks, row groups even or not, blocks), column range and
// team size, every tile of the range must go to exactly one worker, in whole
// tiles of at most mb rows; slice and row groups must run the units in the
// order of a reference copy of the schedules; a team other than the plan's,
// or a range of fewer column tiles than a row group's workers, must fall back
// to slice; the blocks schedule must deal each domain a
// proportional share of the row blocks and order each share column group by
// column group.  The CPU team must run every unit once with scratch of its
// own per thread, inline for a team of 1.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <omp.h>
#include <gtest/gtest.h>

#include "lowoha_operators/common/omp_thread_control.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/looper/native_partition.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_config.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_planner.hpp"
#include "lowoha_operators/matmul/matmul_native/common/cost_model.hpp"
#include "lowoha_operators/matmul/matmul_native/native_layout_policy.hpp"

namespace {

namespace nat = zendnnl::lowoha::matmul::native;
using unit_t = nat::native_work_unit_t;
using zendnnl::error_handling::status_t;
using zendnnl::memory::data_type_t;

constexpr data_type_t kBf16 = data_type_t::bf16;

int ceil_div(int a, int b) {
    return (a + b - 1) / b;
}

std::string text(const unit_t &u) {
    std::ostringstream os;
    os << "{m0 " << u.m0 << " rows " << u.rows << " n0 " << u.n0 << " tiles "
       << u.tiles << "}";
    return os.str();
}

std::string text(const nat::native_plan_t &p) {
    std::ostringstream os;
    os << "nr " << p.nr << " mb " << p.mb << " m_blocks " << p.m_blocks
       << " n_tiles " << p.n_tiles << " threads " << p.threads << " col_groups "
       << p.col_groups << " row_unit " << p.row_unit
       << (p.traversal == nat::native_traversal_t::m_inner ? " m_inner"
                                                           : " n_inner");
    return os.str();
}

bool same_units(const std::vector<unit_t> &a, const std::vector<unit_t> &b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i].m0 != b[i].m0 || a[i].rows != b[i].rows || a[i].n0 != b[i].n0
                || a[i].tiles != b[i].tiles)
            return false;
    return true;
}

/// Rows [0, M) of column tiles c0 .. c1, each in exactly one unit; every
/// unit whole tiles inside them (one, or under the blocks schedule at most
/// unit_tiles), of at most mb rows (the scratch holds mb rows of the tiles
/// of a unit).
::testing::AssertionResult covers_once(const std::vector<unit_t> &units,
        const nat::native_plan_t &p, int M, int c0, int c1) {
    std::vector<uint8_t> hits(static_cast<size_t>(M) * (c1 - c0), 0);
    const int max_tiles = std::max(1, p.unit_tiles);
    for (const unit_t &u : units) {
        if (u.rows < 1 || u.m0 < 0 || u.m0 + u.rows > M || u.rows > p.mb
                || u.tiles < 1 || u.tiles > max_tiles || u.n0 % p.nr != 0
                || u.n0 < c0 * p.nr || u.n0 + u.tiles * p.nr > c1 * p.nr)
            return ::testing::AssertionFailure()
                    << "unit " << text(u) << " outside rows [0, " << M
                    << ") x tiles [" << c0 << ", " << c1 << ") of nr " << p.nr
                    << ", mb " << p.mb << ", at most " << max_tiles << " tiles";
        for (int t = u.n0 / p.nr; t < u.n0 / p.nr + u.tiles; ++t)
            for (int r = u.m0; r < u.m0 + u.rows; ++r)
                if (++hits[static_cast<size_t>(t - c0) * M + r] > 1)
                    return ::testing::AssertionFailure()
                            << "row " << r << " of tile " << t
                            << " in two units, the second " << text(u);
    }
    for (size_t i = 0; i < hits.size(); ++i)
        if (hits[i] == 0)
            return ::testing::AssertionFailure()
                    << "row " << i % M << " of tile " << c0 + i / M
                    << " in no unit";
    return ::testing::AssertionSuccess();
}

/// The units worker w of a team of workers runs over column tiles c0 .. c1,
/// by a reference copy of the schedules.  Slice: the worker's share of the
/// tile order, in which consecutive tiles walk the row blocks of one column
/// tile (m_inner) or the column tiles of one row block (n_inner); with
/// superblocks (m_inner, sb_blocks below m_blocks) its share of each
/// superblock of sb_blocks row blocks in turn, in the m_inner order: an even
/// share, and one more where the worker is among the superblock's n %
/// workers left-over tiles, dealt to the workers in turn from where the
/// previous superblock's stopped.  Row
/// groups: groups of col_groups adjacent workers, the last of those left; a
/// group's rows in whole row_unit units in proportion to its workers, and its
/// tiles (its row blocks of each column tile, column by column) split evenly
/// over its workers.
std::vector<unit_t> reference_units(const nat::native_plan_t &p, int M, int c0,
        int c1, int w, int workers, bool row_groups) {
    std::vector<unit_t> v;
    auto add = [&](int m0, int rows, int tile) {
        unit_t u;
        u.m0 = m0;
        u.rows = rows;
        u.n0 = tile * p.nr;
        v.push_back(u);
    };
    if (!row_groups) {
        const bool m_inner = p.traversal == nat::native_traversal_t::m_inner;
        const int cols = c1 - c0;
        if (m_inner && p.sb_blocks > 0 && p.sb_blocks < p.m_blocks) {
            int64_t dealt = 0;
            for (int r0 = 0; r0 < p.m_blocks; r0 += p.sb_blocks) {
                const int rows = std::min(p.sb_blocks, p.m_blocks - r0);
                const int64_t n = static_cast<int64_t>(rows) * cols;
                const int first = static_cast<int>(dealt % workers);
                const auto count = [&](int x) {
                    return n / workers
                            + ((x - first + workers) % workers < n % workers
                                            ? 1
                                            : 0);
                };
                int64_t u0 = 0;
                for (int x = 0; x < w; ++x)
                    u0 += count(x);
                for (int64_t u = u0; u < u0 + count(w); ++u) {
                    const int m0 = (r0 + static_cast<int>(u % rows)) * p.mb;
                    add(m0, std::min(p.mb, M - m0),
                            c0 + static_cast<int>(u / rows));
                }
                dealt += n;
            }
            return v;
        }
        const int64_t tiles = static_cast<int64_t>(p.m_blocks) * cols;
        for (int64_t t = tiles * w / workers; t < tiles * (w + 1) / workers;
                ++t) {
            const int block
                    = static_cast<int>(m_inner ? t % p.m_blocks : t / cols);
            const int tile = c0
                    + static_cast<int>(m_inner ? t / p.m_blocks : t % cols);
            const int m0 = block * p.mb;
            add(m0, std::min(p.mb, M - m0), tile);
        }
        return v;
    }
    const int g0 = w / p.col_groups * p.col_groups;
    const int size = std::min(p.col_groups, workers - g0);
    const int64_t units = ceil_div(M, p.row_unit);
    const int r0 = static_cast<int>(
            std::min<int64_t>(M, units * g0 / workers * p.row_unit));
    const int r1 = static_cast<int>(
            std::min<int64_t>(M, units * (g0 + size) / workers * p.row_unit));
    const int64_t blocks = (static_cast<int64_t>(r1) - r0 + p.mb - 1) / p.mb;
    const int64_t n = blocks * (c1 - c0);
    for (int64_t u = n * (w - g0) / size; u < n * (w - g0 + 1) / size; ++u) {
        const int m0 = r0 + static_cast<int>(u % blocks) * p.mb;
        add(m0, std::min(p.mb, r1 - m0), c0 + static_cast<int>(u / blocks));
    }
    return v;
}

/// The per-problem rules the partition relies on (grid, team, column
/// groups, row unit).
bool partition_legal(
        const nat::native_plan_t &p, const nat::native_problem_t &pr) {
    return p.nr >= 16 && p.n_tiles == pr.N / p.nr && p.mb >= 1 && p.mb <= pr.M
            && p.m_blocks == ceil_div(pr.M, p.mb) && p.threads >= 1
            && p.threads <= pr.threads && p.col_groups >= 0
            && p.col_groups <= std::min(p.threads, p.n_tiles)
            && p.row_unit >= 1;
}

nat::native_problem_t bf16_problem(int M, int N, int K, int threads) {
    nat::native_problem_t p;
    p.M = M;
    p.N = N;
    p.K = K;
    p.pack_nr = nat::kNativeLayoutPackNr;
    p.threads = threads;
    p.src_dt = kBf16;
    p.wei_dt = kBf16;
    p.dst_dt = kBf16;
    return p;
}

/// The problem of a weight of wei: of a BF16 source, or for an FP32 weight
/// an FP32 one.
nat::native_problem_t problem_of(
        int M, int N, int K, int threads, data_type_t wei) {
    nat::native_problem_t p = bf16_problem(M, N, K, threads);
    p.wei_dt = wei;
    p.dynamic_quant = wei == data_type_t::s8;
    if (wei == data_type_t::f32) p.src_dt = p.dst_dt = data_type_t::f32;
    return p;
}

/// A machine of L3 domains of domain cores, 4 MiB of L3 a core, and cores
/// physical cores.
nat::UarchParams domains_of(int domain, int cores) {
    nat::UarchParams u = nat::detect_uarch();
    u.l1d_bytes = 48 << 10;
    u.l2_bytes = 1 << 20;
    u.l3_domain_bytes = static_cast<size_t>(domain) << 22;
    u.l3_detected = true;
    u.family_l3_cores = 1;
    u.l3_domain_cores = domain;
    u.physical_cores = cores;
    return u;
}

/// Counts checks and lists the first failures in full.
class report_t {
public:
    template <typename Describe>
    void check(bool ok, Describe &&describe) {
        ++checked_;
        if (ok) return;
        if (failed_++ < kListed) ADD_FAILURE() << describe();
    }
    void finish() const {
        EXPECT_EQ(failed_, 0u) << "of " << checked_ << " checks (at most "
                               << kListed << " listed above)";
    }

private:
    static constexpr size_t kListed = 20;
    size_t checked_ = 0;
    size_t failed_ = 0;
};

/// Grids and schedules the partition must serve, as config settings ("" is
/// the built-in plan).
const char *const kPlanVariants[] = {"", "traversal=n_inner", "schedule=slice",
        "schedule=row_groups,domain_threads=8",
        "schedule=row_groups,domain_threads=16,traversal=n_inner",
        "col_groups=1", "col_groups=2,row_unit=5",
        "col_groups=4,mb=7,row_unit=1", "col_groups=3",
        "col_groups=5,row_unit=3,mb=9", "mb=50,traversal=n_inner",
        "schedule=slice,sb_kib=1", "schedule=slice,sb_kib=1,mb=4",
        "nr=16,schedule=row_groups,domain_threads=8,row_unit=24",
        "threads_cap=6,schedule=row_groups,domain_threads=6",
        "min_tiles_per_thread=4,col_groups=2", "schedule=blocks",
        "schedule=blocks,unit_tiles=1", "schedule=blocks,unit_tiles=3,mb=40",
        "schedule=blocks,unit_tiles=4096,domain_threads=2",
        "schedule=blocks,unit_tiles=5,mb=7,domain_threads=3",
        "schedule=blocks,nr=16,unit_tiles=2,domain_threads=1",
        "schedule=blocks,nb=64", "schedule=blocks,nb=16,mb=40",
        "schedule=blocks,nr=16,nb=48,domain_threads=1",
        "schedule=blocks,unit_tiles=5,nb=96,domain_threads=3"};

nat::heuristic_params_t params_of(const char *settings) {
    nat::native_config_t cfg;
    std::string why;
    EXPECT_TRUE(nat::parse_native_config(settings, cfg, why))
            << settings << ": " << why;
    return nat::apply_native_config(nat::heuristic_params_t {}, cfg);
}

std::vector<std::pair<int, int>> column_ranges(int n) {
    std::vector<std::pair<int, int>> v = {{0, n}, {0, 0}, {n, n}};
    for (int s : {1, n / 4, n / 2, n - 1}) {
        if (s <= 0 || s >= n) continue;
        v.push_back({0, n - s});
        v.push_back({n - s, n});
    }
    if (n > 2) v.push_back({1, n - 1});
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
}

std::vector<int> team_sizes(int plan_threads, int64_t units) {
    std::vector<int> v = {1, 2, 3, plan_threads - 1, plan_threads,
            plan_threads + 1, 2 * plan_threads,
            static_cast<int>(std::min<int64_t>(units + 5, 4096))};
    v.erase(std::remove_if(v.begin(), v.end(), [](int t) { return t < 1; }),
            v.end());
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
}

/// The partition of column tiles c0 .. c1 of p for a team of workers: its
/// kind, every tile once, the reference order, and for a slice its unit count
/// and at most one tile more on one worker than on another.  Returns the
/// strategy it exercised, "" for an empty range.
std::string check_partition(const nat::native_plan_t &p, int M, int c0, int c1,
        int team, const std::string &where, report_t &report) {
    const nat::native_partition_t part(p, M, c0, c1);
    const bool row_groups = p.col_groups > 0 && p.col_groups <= team
            && team == p.threads && c1 - c0 >= p.col_groups;
    const nat::native_partition_kind_t want = row_groups
            ? nat::native_partition_kind_t::row_groups
            : nat::native_partition_kind_t::slice;
    const nat::native_partition_kind_t kind = part.kind(team);
    report.check(kind == want, [&] {
        return where + ": kind " + std::to_string(static_cast<int>(kind));
    });
    std::vector<unit_t> all;
    int out_of_order = -1;
    size_t fewest = SIZE_MAX, most = 0;
    for (int w = 0; w < team; ++w) {
        std::vector<unit_t> mine;
        part.for_each(w, team, [&](const unit_t &u) { mine.push_back(u); });
        fewest = std::min(fewest, mine.size());
        most = std::max(most, mine.size());
        const bool ordered = same_units(
                mine, reference_units(p, M, c0, c1, w, team, row_groups));
        if (!ordered && out_of_order < 0) out_of_order = w;
        all.insert(all.end(), mine.begin(), mine.end());
    }
    const ::testing::AssertionResult once = covers_once(all, p, M, c0, c1);
    report.check(static_cast<bool>(once),
            [&] { return where + ": " + once.message(); });
    report.check(out_of_order < 0, [&] {
        return where + ": worker " + std::to_string(out_of_order)
                + " does not run the reference schedule";
    });
    if (!row_groups) {
        const int64_t tiles = static_cast<int64_t>(p.m_blocks) * (c1 - c0);
        const int64_t visited = static_cast<int64_t>(all.size());
        report.check(part.units() == tiles && visited == tiles, [&] {
            return where + ": units() " + std::to_string(part.units())
                    + ", visited " + std::to_string(visited) + ", tiles "
                    + std::to_string(tiles);
        });
        report.check(most <= fewest + 1, [&] {
            return where + ": " + std::to_string(fewest) + " to "
                    + std::to_string(most) + " tiles per worker";
        });
    }
    if (c1 == c0) return "";
    if (row_groups)
        return team % p.col_groups != 0 || (c1 - c0) % p.col_groups != 0
                ? "row groups, uneven"
                : c0 == 0 && c1 == p.n_tiles ? "row groups, full range"
                                             : "row groups, part range";
    if (p.col_groups > 0) return "row-group plan, other team or range";
    if (p.traversal == nat::native_traversal_t::n_inner) return "slice n_inner";
    return p.sb_blocks > 0 && p.sb_blocks < p.m_blocks
            ? "slice m_inner, superblocks"
            : "slice m_inner";
}

TEST(NativeTuningPartition, EveryTileOnceForEveryStrategyRangeAndTeam) {
    constexpr int kK = 64;
    const int shapes[][2] = {{1, 32}, {7, 96}, {12, 512}, {25, 1024},
            {192, 256}, {300, 4096}, {1031, 2048}};
    const nat::UarchParams &uarch = nat::detect_uarch();
    report_t report;
    std::set<std::string> exercised;
    for (const auto &s : shapes)
        for (int threads : {1, 3, 8, 32})
            for (const char *settings : kPlanVariants) {
                const nat::native_problem_t pr
                        = bf16_problem(s[0], s[1], kK, threads);
                const nat::native_plan_t p
                        = nat::heuristic_plan(pr, uarch, params_of(settings));
                // The blocks schedule deals its units from counters
                // (BlocksDealsEveryTileOnce).
                if (!partition_legal(p, pr) || p.unit_tiles > 0) continue;
                for (const auto &range : column_ranges(p.n_tiles)) {
                    const int64_t tiles = static_cast<int64_t>(p.m_blocks)
                            * (range.second - range.first);
                    for (int team : team_sizes(p.threads, tiles)) {
                        std::ostringstream where;
                        where << "'" << settings << "' M " << s[0] << " N "
                              << s[1] << " threads " << threads << ", plan "
                              << text(p) << ", tiles [" << range.first << ", "
                              << range.second << "), team " << team;
                        exercised.insert(check_partition(p, s[0], range.first,
                                range.second, team, where.str(), report));
                    }
                }
            }
    report.finish();
    for (const char *kind : {"slice m_inner", "slice m_inner, superblocks",
                 "slice n_inner", "row groups, full range",
                 "row groups, part range", "row groups, uneven",
                 "row-group plan, other team or range"})
        EXPECT_EQ(exercised.count(kind), 1u) << kind << " never exercised";
}

// The plans of prime teams above 33 and of teams of 65 to 255, of BF16,
// INT8 and FP32 weights on machines of 6-, 8- and 32-core L3 domains, one
// thread a core and teams of more threads than the 64 cores, give every
// tile to exactly one worker of their team, row groups of any team among
// them.
TEST(NativeTuningPartition, EveryTileOnceAtTeamsOfAnySize) {
    constexpr int kK = 4096;
    const int shapes[][2]
            = {{300, 4096}, {1031, 2048}, {4096, 896}, {2048, 4128}};
    const data_type_t weights[]
            = {data_type_t::bf16, data_type_t::s8, data_type_t::f32};
    const int teams[] = {37, 61, 127, 65, 96, 97, 130, 160, 191, 200, 255};
    report_t report;
    std::set<std::string> exercised;
    for (const int domain : {6, 8, 32})
        for (const int cores : {256, 64}) {
            const nat::UarchParams u = domains_of(domain, cores);
            for (const auto &s : shapes)
                for (const data_type_t wei : weights)
                    for (const int team : teams) {
                        const nat::native_problem_t pr
                                = problem_of(s[0], s[1], kK, team, wei);
                        const nat::native_plan_t p = nat::heuristic_plan(
                                pr, u, nat::heuristic_params_t {});
                        if (!partition_legal(p, pr) || p.unit_tiles > 0)
                            continue;
                        std::ostringstream where;
                        where << domain << "-core domains, " << cores
                              << " cores, M " << s[0] << " N " << s[1]
                              << " weight " << static_cast<int>(wei) << " team "
                              << team << ", plan " << text(p);
                        exercised.insert(check_partition(p, s[0], 0, p.n_tiles,
                                p.threads, where.str(), report));
                    }
        }
    report.finish();
    EXPECT_EQ(exercised.count("row groups, uneven"), 1u);
}

/// The units a worker takes from deal: those of its domain's counter, column
/// group by column group over the domain's row blocks, then, with others,
/// those of the other domains' counters in turn.
std::vector<unit_t> reference_blocks(const nat::native_plan_t &p, int c0,
        int c1, int w, const nat::native_unit_deal_t &deal, bool others) {
    std::vector<unit_t> v;
    const int first = std::min(w / deal.domain_threads, deal.count - 1);
    for (int k = 0; k < (others ? deal.count : 1); ++k) {
        const nat::native_unit_cursor_t &c
                = deal.cursor[(first + k) % deal.count];
        for (int64_t i = 0; i < c.end; ++i) {
            const int t0 = static_cast<int>(i / c.blocks) * p.unit_tiles;
            const int64_t b = i % c.blocks;
            unit_t u;
            u.m0 = c.r0 + static_cast<int>(b * c.units / c.blocks) * c.unit;
            u.rows = std::min(c.r1,
                             c.r0
                                     + static_cast<int>(
                                               (b + 1) * c.units / c.blocks)
                                             * c.unit)
                    - u.m0;
            u.n0 = (c0 + t0) * p.nr;
            u.tiles = std::min(p.unit_tiles, c1 - c0 - t0);
            v.push_back(u);
        }
    }
    return v;
}

// The blocks schedule, for every column range and team size: each domain of
// domain_threads adjacent workers gets one counter over a contiguous share
// of the rows, in proportion to its workers in whole row units (one row
// where mb is below the row unit), in blocks of at most mb rows, and counts
// the share column group by column group; the workers of a run of the
// team each take their own domain's units (the workers of a domain dealt
// none, the others' in turn), and together every tile once; a worker of a
// run of another team size takes every unit, its own domain's first.
TEST(NativeTuningPartition, BlocksDealsEveryTileOnce) {
    constexpr int kK = 64;
    const int shapes[][2] = {{1, 32}, {7, 96}, {12, 512}, {25, 1024},
            {192, 256}, {300, 4096}, {1031, 2048}};
    const nat::UarchParams &uarch = nat::detect_uarch();
    report_t report;
    int exercised = 0;
    for (const auto &s : shapes)
        for (int threads : {1, 3, 8, 32})
            for (const char *settings : kPlanVariants) {
                const nat::native_problem_t pr
                        = bf16_problem(s[0], s[1], kK, threads);
                const nat::native_plan_t p
                        = nat::heuristic_plan(pr, uarch, params_of(settings));
                if (!partition_legal(p, pr) || p.unit_tiles == 0) continue;
                for (const auto &range : column_ranges(p.n_tiles)) {
                    const int c0 = range.first, c1 = range.second;
                    const nat::native_partition_t part(p, s[0], c0, c1);
                    const int groups = ceil_div(c1 - c0, p.unit_tiles);
                    const int unit = p.mb >= p.row_unit ? p.row_unit : 1;
                    const int64_t row_units = (s[0] + unit - 1) / unit;
                    const int64_t units = row_units * groups;
                    for (int team : team_sizes(p.threads, units)) {
                        std::ostringstream os;
                        os << "'" << settings << "' M " << s[0] << " N " << s[1]
                           << " threads " << threads << ", plan " << text(p)
                           << " unit_tiles " << p.unit_tiles << ", tiles ["
                           << c0 << ", " << c1 << "), team " << team;
                        const std::string where = os.str();
                        report.check(part.kind(team)
                                                == nat::native_partition_kind_t::
                                                        blocks
                                        && part.units() == units,
                                [&] { return where + ": kind or units()"; });
                        nat::native_unit_deal_t deal;
                        part.deal(team, deal);
                        const int dt = std::max(p.domain_threads,
                                ceil_div(team, nat::kNativeMaxUnitCursors));
                        bool shares = deal.count == ceil_div(team, dt)
                                && deal.domain_threads == dt;
                        int next = 0;
                        int64_t dealt = 0;
                        for (int d = 0; shares && d < deal.count; ++d) {
                            const nat::native_unit_cursor_t &c = deal.cursor[d];
                            const int64_t w0 = static_cast<int64_t>(d) * dt;
                            const int64_t w1 = std::min<int64_t>(team, w0 + dt);
                            const int64_t r0 = std::min<int64_t>(
                                    s[0], row_units * w0 / team * unit);
                            const int64_t r1 = std::min<int64_t>(
                                    s[0], row_units * w1 / team * unit);
                            const int64_t units = (r1 - r0 + unit - 1) / unit;
                            const int64_t cap = std::max(1, p.mb / unit);
                            shares = c.r0 == next && c.r0 == r0 && c.r1 == r1
                                    && c.unit == unit && c.units == units
                                    && c.blocks >= (units + cap - 1) / cap
                                    && c.blocks <= units
                                    && (units == 0 || c.blocks > 0)
                                    && (c.blocks == 0
                                            || (units + c.blocks - 1) / c.blocks
                                                            * unit
                                                    <= p.mb)
                                    && c.end
                                            == static_cast<int64_t>(c.blocks)
                                                    * groups
                                    && c.next.load() == 0;
                            next = c.r1;
                            dealt += c.end;
                        }
                        report.check(shares && next == s[0],
                                [&] { return where + ": the domain shares"; });
                        report.check(dealt <= part.units(), [&] {
                            return where + ": a deal of "
                                    + std::to_string(dealt)
                                    + " units above units() "
                                    + std::to_string(part.units());
                        });
                        for (int w : {0, team / 2, team - 1}) {
                            nat::native_unit_deal_t fresh;
                            part.deal(team, fresh);
                            const int own = std::min(
                                    w / fresh.domain_threads, fresh.count - 1);
                            const std::vector<unit_t> want
                                    = reference_blocks(p, c0, c1, w, fresh,
                                            fresh.cursor[own].end == 0);
                            std::vector<unit_t> got;
                            part.for_each(w, team, [&](const unit_t &u) {
                                got.push_back(u);
                            }, &fresh);
                            report.check(same_units(got, want), [&] {
                                return where + ": worker "
                                        + std::to_string(w)
                                        + " does not take its domain's units "
                                          "in the reference order";
                            });
                            nat::native_unit_deal_t other;
                            part.deal(team, other);
                            const std::vector<unit_t> all = reference_blocks(
                                    p, c0, c1, w, other, true);
                            std::vector<unit_t> alone;
                            part.for_each(w, team + 1, [&](const unit_t &u) {
                                alone.push_back(u);
                            }, &other);
                            report.check(same_units(alone, all), [&] {
                                return where + ": worker "
                                        + std::to_string(w)
                                        + " of a larger run alone does not "
                                          "take the reference order";
                            });
                            const ::testing::AssertionResult once
                                    = covers_once(alone, p, s[0], c0, c1);
                            report.check(static_cast<bool>(once), [&] {
                                return where + ": " + once.message();
                            });
                        }
                        nat::native_unit_deal_t team_deal;
                        part.deal(team, team_deal);
                        std::vector<unit_t> together;
                        for (int w = 0; w < team; ++w)
                            part.for_each(w, team, [&](const unit_t &u) {
                                together.push_back(u);
                            }, &team_deal);
                        const ::testing::AssertionResult every
                                = covers_once(together, p, s[0], c0, c1);
                        report.check(static_cast<bool>(every), [&] {
                            return where + ": the team: " + every.message();
                        });
                        ++exercised;
                    }
                }
            }
    report.finish();
    EXPECT_GT(exercised, 0) << "no blocks plan exercised";
}

// A blocks plan of fewer row blocks times column groups than threads (M 1024
// in 29 blocks of 36 rows of one column tile, 31 threads of 8-thread domains:
// the planner's plan of N 128, K 4096 on 8-core domains) counts its units in
// row units: the run's team of min(threads, units()) workers is all 31, and
// the deal gives each worker of each domain one unit.
TEST(NativeTuningPartition, BlocksTeamTakesEveryWorkerTheDealFeeds) {
    nat::native_plan_t p;
    p.kind = nat::native_kernel_kind_t::bf16;
    p.nr = 32;
    p.mb = 36;
    p.m_blocks = 29;
    p.n_tiles = 1;
    p.threads = 31;
    p.row_unit = 12;
    p.unit_tiles = 1;
    p.domain_threads = 8;
    constexpr int kM = 1024;
    const nat::native_partition_t part(p, kM, 0, p.n_tiles);
    EXPECT_EQ(part.units(), (kM + p.row_unit - 1) / p.row_unit);
    const int team
            = static_cast<int>(std::min<int64_t>(p.threads, part.units()));
    ASSERT_EQ(team, p.threads);
    nat::native_unit_deal_t deal;
    part.deal(team, deal);
    ASSERT_EQ(deal.count, 4);
    for (int d = 0; d < deal.count; ++d)
        EXPECT_EQ(deal.cursor[d].end,
                std::min(team, (d + 1) * p.domain_threads)
                        - d * p.domain_threads)
                << "domain " << d;
}

/// A blocks plan of one column tile per group over n_tiles tiles, rows in
/// blocks of at most mb rows of row units of row_unit rows, threads workers
/// in domains of domain_threads.
nat::native_plan_t blocks_plan(int M, int mb, int row_unit, int n_tiles,
        int threads, int domain_threads) {
    nat::native_plan_t p;
    p.kind = nat::native_kernel_kind_t::bf16;
    p.nr = 32;
    p.mb = mb;
    p.m_blocks = static_cast<int>((static_cast<int64_t>(M) + mb - 1) / mb);
    p.n_tiles = n_tiles;
    p.threads = threads;
    p.row_unit = row_unit;
    p.unit_tiles = 1;
    p.domain_threads = domain_threads;
    return p;
}

// M 24 over 32 workers of four 8-worker domains deals the domains rows 0,
// 0..12, 0 and 12..24: the workers of the two domains dealt none take the
// other domains' units, and the team still takes every tile once.
TEST(NativeTuningPartition, BlocksWorkersOfAnEmptyDomainTakeTheOthersUnits) {
    constexpr int kM = 24, kTeam = 32;
    const nat::native_plan_t p = blocks_plan(kM, 12, 12, 4, kTeam, 8);
    const nat::native_partition_t part(p, kM, 0, p.n_tiles);
    nat::native_unit_deal_t deal;
    part.deal(kTeam, deal);
    ASSERT_EQ(deal.count, 4);
    EXPECT_EQ(deal.cursor[0].end, 0);
    EXPECT_GT(deal.cursor[1].end, 0);
    EXPECT_EQ(deal.cursor[2].end, 0);
    EXPECT_GT(deal.cursor[3].end, 0);
    std::vector<unit_t> first;
    part.for_each(
            0, kTeam, [&](const unit_t &u) { first.push_back(u); }, &deal);
    EXPECT_FALSE(first.empty()) << "a worker of an empty domain stays idle";
    std::vector<unit_t> together = first;
    for (int w = 1; w < kTeam; ++w)
        part.for_each(w, kTeam, [&](const unit_t &u) { together.push_back(u); },
                &deal);
    EXPECT_TRUE(covers_once(together, p, kM, 0, p.n_tiles));
}

// M = INT_MAX in blocks of 192 rows of 12-row units over 32 workers of
// 8-worker domains: the last domain's last block, whose whole units end past
// INT_MAX, ends at M, counted without a matrix.
TEST(NativeTuningPartition, BlocksLastBlockOfRowsNearIntMax) {
    constexpr int kM = std::numeric_limits<int>::max(), kTeam = 32;
    const nat::native_plan_t p = blocks_plan(kM, 192, 12, 1, kTeam, 8);
    const nat::native_partition_t part(p, kM, 0, p.n_tiles);
    nat::native_unit_deal_t deal;
    part.deal(kTeam, deal);
    nat::native_unit_cursor_t &last = deal.cursor[deal.count - 1];
    ASSERT_EQ(last.r1, kM);
    ASSERT_GT(last.end, 0);
    last.next.store(last.end - 1, std::memory_order_relaxed);
    std::vector<unit_t> got;
    part.for_each(kTeam - 1, kTeam, [&](const unit_t &u) { got.push_back(u); },
            &deal);
    ASSERT_EQ(got.size(), 1u);
    EXPECT_GT(got[0].rows, 0);
    EXPECT_LE(got[0].rows, p.mb);
    EXPECT_EQ(static_cast<int64_t>(got[0].m0) + got[0].rows, int64_t {kM});
}

// The deal's block counts.  The vocabulary projection (M 8192, 1571 column
// tiles) over 31 workers of 8-worker domains keeps the fewest blocks of 192
// rows, 11, 11, 11 and 10: its domains' workers take many units each.  M
// 4096 at 24 column tiles: domains 0 to 2 keep their fewest 6 blocks (the
// best of more leaves the busiest worker 2.2 percent fewer rows, below
// kGainPct), the last domain of 7 workers takes 6 for its fewest 5 (5.2
// percent).  One 8-worker domain of M 96 in blocks of 96 rows takes 8
// blocks at 31 column tiles (3.1 percent) and keeps 1 at 39 (2.5 percent).
TEST(NativeTuningPartition, BlocksDealTakesMoreBlocksOnlyWhereTheyPay) {
    struct case_t {
        int M, mb, n_tiles, team;
        std::vector<int> blocks;
    };
    const case_t cases[] = {
            {8192, 192, 1571, 31, {11, 11, 11, 10}},
            {4096, 192, 24, 31, {6, 6, 6, 6}},
            {96, 96, 31, 8, {8}},
            {96, 96, 39, 8, {1}},
    };
    for (const case_t &c : cases) {
        const nat::native_plan_t p
                = blocks_plan(c.M, c.mb, 12, c.n_tiles, c.team, 8);
        const nat::native_partition_t part(p, c.M, 0, p.n_tiles);
        nat::native_unit_deal_t deal;
        part.deal(c.team, deal);
        ASSERT_EQ(deal.count, static_cast<int>(c.blocks.size()))
                << "M " << c.M << " tiles " << c.n_tiles;
        for (int d = 0; d < deal.count; ++d)
            EXPECT_EQ(deal.cursor[d].blocks, c.blocks[d])
                    << "M " << c.M << " tiles " << c.n_tiles << " domain " << d;
    }
}

// nb sizes the units of the blocks deal in columns: nb / nr whole tiles, at
// least one, so a unit of 128 columns spans 128 columns at tiles of 16, 32
// and 64 columns, and an nb below nr gives units of one tile; only the last
// unit of a range is narrower.
// One row group of all M = 2147483640 rows in blocks of 8192 (a band whose
// rows and a block's rows exceed an int) runs every tile of its band once,
// counted without a matrix.
TEST(NativeTuningPartition, RowGroupBandOfRowsNearIntMax) {
    nat::native_plan_t p;
    const int M = 2147483640;
    p.nr = 32;
    p.mr = 6;
    p.mb = 8192;
    p.m_blocks = static_cast<int>((static_cast<int64_t>(M) + p.mb - 1) / p.mb);
    p.n_tiles = 4;
    p.threads = 4;
    p.col_groups = 4;
    p.row_unit = p.mb;
    const nat::native_partition_t part(p, M, 0, p.n_tiles);
    ASSERT_EQ(part.kind(p.threads), nat::native_partition_kind_t::row_groups);
    int64_t tiles = 0, rows = 0;
    for (int w = 0; w < p.threads; ++w)
        part.for_each(w, p.threads, [&](const unit_t &u) {
            ++tiles;
            rows += u.rows;
        });
    EXPECT_EQ(tiles, static_cast<int64_t>(p.m_blocks) * p.n_tiles);
    EXPECT_EQ(rows, static_cast<int64_t>(M) * p.n_tiles);
}

// Row groups that divide neither the team nor the column tiles run as such
// for a plan of every kind, a gated INT8 or FP32 plan whose pairing halves
// its column tiles too.
TEST(NativeTuningPartition, RowGroupsOfAnyTeamInEveryFamily) {
    nat::native_plan_t p;
    p.nr = 64;
    p.mr = 6;
    p.mb = 96;
    p.m_blocks = 2;
    p.n_tiles = 172;
    p.threads = 32;
    p.col_groups = 8;
    p.row_unit = 6;
    for (const nat::native_kernel_kind_t kind :
            {nat::native_kernel_kind_t::bf16, nat::native_kernel_kind_t::f32,
                    nat::native_kernel_kind_t::int8}) {
        p.kind = kind;
        const nat::native_partition_t part(p, 192, 0, p.n_tiles);
        EXPECT_EQ(part.kind(32), nat::native_partition_kind_t::row_groups)
                << static_cast<int>(kind);
        const nat::native_partition_t even(p, 192, 0, 168);
        EXPECT_EQ(even.kind(32), nat::native_partition_kind_t::row_groups)
                << static_cast<int>(kind);
    }
}

TEST(NativeTuningPartition, BlocksUnitsAreNbColumnsWide) {
    constexpr int kK = 64;
    const nat::native_problem_t pr = bf16_problem(300, 1024, kK, 8);
    for (const int nr : {16, 32, 64})
        for (const int nb : {16, 48, 128}) {
            const std::string settings = "schedule=blocks,nr="
                    + std::to_string(nr) + ",nb=" + std::to_string(nb);
            SCOPED_TRACE(settings);
            const nat::native_plan_t p = nat::heuristic_plan(
                    pr, nat::detect_uarch(), params_of(settings.c_str()));
            ASSERT_TRUE(partition_legal(p, pr)) << text(p);
            const int width = std::max(1, nb / nr) * nr;
            ASSERT_EQ(p.unit_tiles * nr, width);
            if (nb % nr == 0) { EXPECT_EQ(width, nb); }
            for (const auto &range : column_ranges(p.n_tiles)) {
                const int c0 = range.first, c1 = range.second;
                const nat::native_partition_t part(p, pr.M, c0, c1);
                nat::native_unit_deal_t deal;
                part.deal(1, deal);
                std::vector<unit_t> units;
                part.for_each(0, 1,
                        [&](const unit_t &u) { units.push_back(u); }, &deal);
                EXPECT_TRUE(covers_once(units, p, pr.M, c0, c1));
                for (const unit_t &u : units)
                    EXPECT_TRUE(u.tiles * nr == width
                            || u.n0 + u.tiles * nr == c1 * nr)
                            << text(u) << " of tiles [" << c0 << ", " << c1
                            << ")";
            }
        }
}

/// Records the units a CPU team runs and the scratch each thread gets.
class team_log_t {
public:
    void add(const unit_t &u, float *scratch) {
        std::lock_guard<std::mutex> lock(mu_);
        units_.push_back(u);
        scratch_[std::this_thread::get_id()].insert(scratch);
        inline_ = inline_ && std::this_thread::get_id() == caller_
                && !omp_in_parallel();
    }
    const std::vector<unit_t> &units() const { return units_; }
    bool all_inline() const { return inline_; }
    /// No scratch buffer used by two threads.
    bool scratch_private() const {
        std::set<float *> seen;
        for (const auto &t : scratch_)
            for (float *s : t.second)
                if (!seen.insert(s).second) return false;
        return true;
    }

private:
    std::mutex mu_;
    std::vector<unit_t> units_;
    std::map<std::thread::id, std::set<float *>> scratch_;
    const std::thread::id caller_ = std::this_thread::get_id();
    bool inline_ = true;
};

TEST(NativeTuningPartition, CpuTeamRunsEveryUnitOnce) {
    constexpr int kK = 64;
    const nat::UarchParams &uarch = nat::detect_uarch();
    for (const char *settings : kPlanVariants) {
        const nat::native_problem_t pr = bf16_problem(300, 4096, kK, 8);
        const nat::native_plan_t p
                = nat::heuristic_plan(pr, uarch, params_of(settings));
        if (!partition_legal(p, pr)) continue;
        const nat::native_partition_t part(p, pr.M, 0, p.n_tiles);
        for (int team : {1, 2, p.threads, p.threads + 1}) {
            SCOPED_TRACE(std::string("'") + settings + "', plan " + text(p)
                    + ", team " + std::to_string(team));
            team_log_t log;
            const size_t floats = p.scratch_floats;
            // The whole scratch is the thread's own.
            auto tile = [&](const unit_t &u, float *scratch) {
                ASSERT_NE(scratch, nullptr);
                std::fill(scratch, scratch + floats, 1.0f);
                log.add(u, scratch);
            };
            EXPECT_EQ(nat::native_run_cpu_team(part, team, team, floats, tile),
                    status_t::success);
            EXPECT_TRUE(covers_once(log.units(), p, pr.M, 0, p.n_tiles));
            EXPECT_TRUE(log.scratch_private());
            if (team == 1) {
                EXPECT_TRUE(log.all_inline())
                        << "a team of 1 runs on the calling thread";
            }
        }
    }
}

TEST(NativeTuningPartition, CpuTeamInsideParallelRegionRunsEveryUnitOnce) {
    constexpr int kK = 64;
    nat::heuristic_params_t hp;
    hp.col_groups = 4;
    const nat::native_problem_t pr = bf16_problem(300, 1024, kK, 8);
    const nat::native_plan_t p
            = nat::heuristic_plan(pr, nat::detect_uarch(), hp);
    ASSERT_TRUE(partition_legal(p, pr)) << text(p);
    ASSERT_GT(p.col_groups, 0);
    // An inner region of one thread: the row-group plan meets another team.
    team_log_t log;
    std::atomic<int> failures {0};
    {
        const zendnnl::lowoha::scoped_active_levels one_level(1);
#pragma omp parallel num_threads(2)
        {
            const int h = omp_get_thread_num(), n = omp_get_num_threads();
            const nat::native_partition_t part(
                    p, pr.M, p.n_tiles * h / n, p.n_tiles * (h + 1) / n);
            const status_t st = nat::native_run_cpu_team(part, p.threads,
                    p.threads, p.scratch_floats,
                    [&](const unit_t &u, float *scratch) {
                log.add(u, scratch);
            });
            if (st != status_t::success) ++failures;
        }
    }
    EXPECT_EQ(failures.load(), 0);
    EXPECT_TRUE(covers_once(log.units(), p, pr.M, 0, p.n_tiles));
}

// A blocks run that gets fewer threads than it planned for (an inner region
// of one thread) still runs every unit once: the workers it has take the
// other domains' units.
TEST(NativeTuningPartition, BlocksTeamOfFewerThreadsRunsEveryUnitOnce) {
    constexpr int kK = 64;
    nat::heuristic_params_t hp;
    hp.schedule = nat::native_schedule_t::blocks;
    hp.unit_tiles = 3;
    hp.domain_threads = 2;
    const nat::native_problem_t pr = bf16_problem(300, 1024, kK, 8);
    const nat::native_plan_t p
            = nat::heuristic_plan(pr, nat::detect_uarch(), hp);
    ASSERT_TRUE(partition_legal(p, pr)) << text(p);
    ASSERT_EQ(p.unit_tiles, 3);
    team_log_t log;
    std::atomic<int> failures {0};
    {
        const zendnnl::lowoha::scoped_active_levels one_level(1);
#pragma omp parallel num_threads(2)
        {
            const int h = omp_get_thread_num(), n = omp_get_num_threads();
            const nat::native_partition_t part(
                    p, pr.M, p.n_tiles * h / n, p.n_tiles * (h + 1) / n);
            const status_t st = nat::native_run_cpu_team(part, p.threads,
                    p.threads, p.scratch_floats,
                    [&](const unit_t &u, float *scratch) {
                log.add(u, scratch);
            });
            if (st != status_t::success) ++failures;
        }
    }
    EXPECT_EQ(failures.load(), 0);
    EXPECT_TRUE(covers_once(log.units(), p, pr.M, 0, p.n_tiles));
}

} // namespace
