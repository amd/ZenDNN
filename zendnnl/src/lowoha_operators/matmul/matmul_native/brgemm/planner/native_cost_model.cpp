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

#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_cost_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "lowoha_operators/matmul/matmul_native/brgemm/looper/native_family_traits.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_family_plan.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_utils.hpp"

#include "lowoha_operators/matmul/matmul_native/common/native_numerics.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

namespace {

/// The least dot products a cycle the model takes.
constexpr double kMinIpc = 1e-3;

/// Dot products a cycle on every path of a machine whose model does not
/// price kernels (native_dot_prices).
constexpr double kUnpricedIpc = 2.0;

/// The memory terms of a machine that has none measured.
constexpr double kDefaultMemCycles = 2400.0;
constexpr int kDefaultStreamCycles = 600;

/// What one tile of rows rows costs: its core cycles and, when the worker
/// streams its weights, the cycles its stream idles.
struct tile_cost_t {
    double core = 0;
    double idle = 0;
};

/// The rows of row group rg of row_groups, as native_partition_t takes them:
/// whole row units of unit rows.
int row_group_rows(int M, int unit, int rg, int row_groups) {
    const int64_t units = (static_cast<int64_t>(M) + unit - 1) / unit;
    const int64_t r0 = std::min<int64_t>(M, units * rg / row_groups * unit);
    const int64_t r1
            = std::min<int64_t>(M, units * (rg + 1) / row_groups * unit);
    return static_cast<int>(r1 - r0);
}

/// What the core of the model gives a family's tile terms for plan q.
native_tile_inputs_t tile_inputs(const native_plan_t &q,
        const native_problem_t &p, const UarchParams &uarch,
        const heuristic_params_t &hp) {
    native_tile_inputs_t in;
    in.elem = native_format(p.wei_dt).geometry.elem_bits / 8.0;
    in.src_bytes = native_family(q.kind).operand_bits / 8.0;
    in.wei_bytes = native_plan_weight_bytes(p);
    // At l1_pct -1 (the planner's rule) or 0 a pass is weighed against all
    // of L1.
    in.l1_pct = hp.l1_pct > 0 ? hp.l1_pct : 100;
    in.l1_pct_bytes = static_cast<int64_t>(uarch.l1d_bytes) * in.l1_pct;
    return in;
}

/// L3 domains the model counts the memory time of; the workers past the
/// last share its stream.
constexpr int kMaxDomains = 64;

/// The kernel calls of a tile, priced per multiply-add step of the plan's
/// kernels (K of a word of their family over the planes of the weight's
/// format: a BF16 pair, an INT8 quad, one K row of f16): over the slabs of
/// the kernels (native_tile_slab_cols), or over the INT8 call width in K
/// passes of the tile's pass width (native_int8_pass_cols).  Bytes come from
/// the descriptions: the weight's (native_plan_weight_bytes), a step's of
/// the weight's elements, a source element's as the family multiplies it.
/// A step of a call issues one instruction of the family's compute path per
/// row and vector (UarchParams::dot where the model prices, or cm_fma_pipes
/// a cycle).  A per-group tile adds per group the fused order's epilogue of
/// one FP32 FMA per row and output vector.
class tile_model_t {
public:
    tile_model_t(const native_plan_t &q, const native_problem_t &p,
            const UarchParams &uarch, const heuristic_params_t &hp,
            const native_tile_inputs_t &in, const native_tile_terms_t &t,
            bool full_domains)
        : q_(q), p_(p), hp_(hp), terms_(t), full_(full_domains) {
        const native_format_desc_t &format = native_format(p.wei_dt);
        const native_family_desc_t &family = native_family(q.kind);
        step_k_ = family.k_step / format.geometry.planes;
        k_steps_ = static_cast<double>(ceil_div(p.K, step_k_));
        wei_bytes_ = in.wei_bytes;
        step_bytes_ = step_k_ * in.elem;
        src_bytes_ = in.src_bytes;
        const native_dot_t &dot = uarch.dot[static_cast<int>(family.path)];
        const native_dot_t &fp32
                = uarch.dot[static_cast<int>(native_dot_path_t::fp32)];
        const bool priced = native_dot_prices(uarch);
        ipc_ = hp.cm_fma_pipes > 0 ? hp.cm_fma_pipes
                : priced           ? std::max(kMinIpc, dot.ipc)
                                   : kUnpricedIpc;
        epilogue_ipc_ = hp.cm_fma_pipes > 0 ? hp.cm_fma_pipes
                : priced                    ? std::max(kMinIpc, fp32.ipc)
                                            : kUnpricedIpc;
        latency_ = std::max(1, dot.latency);
        l1_pct_bytes_ = in.l1_pct_bytes;
        slab_cols_ = t.slab_cols;
        mr_ = t.mr;
        passes_ = t.passes;
        groups_ = t.groups;
        l1_fit_ = t.l1_fit;
        l2_share_ = t.l2_share;
        slabs_ = std::max(1, q.nr / std::max(1, slab_cols_));
        vectors_ = static_cast<double>(slab_cols_) / family.vector_cols;
        nv_ = std::max(1, slab_cols_ / family.vector_cols);
        mem_cycles_ = native_plan_mem_cycles(uarch, hp);
        tall_ = 1.0 + native_plan_tall_pct(uarch, hp) / 100.0;
        stream_ = native_plan_stream_cycles(uarch, hp);
        dt_ = native_plan_domain_threads(uarch, hp);
        lt_ = native_plan_link_threads(uarch, hp);
        team_ = p.threads;
        cores_ = uarch.physical_cores;
        shared_ = hp.shared_cores;
    }

    /// Cycles per KiB each of the workers w0 .. w1 - 1 of an L3 domain
    /// streams weights in: its link's time per KiB for them (link_price), at
    /// least the one-core rate of the cores they stream on (core_floor);
    /// mem_cycles for a full domain of one thread a core.  Priced as full
    /// domains, every domain at the price of a full one.
    double domain_price(int w0, int w1) const {
        return std::max(core_floor(w0, w1), link_price(std::max(1, w1 - w0)));
    }

    /// Whether the link of an L3 domain of the workers w0 .. w1 - 1 limits
    /// their streams: its time per KiB for them is above the least the cores
    /// they stream on take (core_floor).
    bool link_bound(int w0, int w1) const {
        return link_price(std::max(1, w1 - w0)) > core_floor(w0, w1);
    }

    /// Bytes the tile streams per weight element.
    double weight_bytes() const { return wei_bytes_; }

    /// Tiles of a worker's tiles whose stream idle counts: all of them while
    /// a core streams no faster than its share of the domain's link, else
    /// (link_bound) the first cm_sync_tiles (the workers start in step;
    /// later, the other streams of the domain fill the link while one
    /// idles).
    double idle_tiles(int64_t tiles, bool link_bound) const {
        return link_bound ? static_cast<double>(
                                    std::min<int64_t>(tiles, hp_.cm_sync_tiles))
                          : static_cast<double>(tiles);
    }

    /// Cycles of one call of rows rows over all of K, per slab; from_l2:
    /// the call re-reads the pass's slab from L2, at most cm_l2_bytes bytes
    /// a cycle.
    double call(int rows, bool from_l2) const {
        double fma = rows * vectors_ / ipc_;
        if (rows > hp_.cm_short_rows) fma *= tall_;
        double per = std::max(fma, step_floor(rows));
        if (from_l2)
            per = std::max(per,
                    slab_cols_ * step_bytes_ / std::max(1, hp_.cm_l2_bytes));
        return per * k_steps_
                + static_cast<double>(groups_) * rows * vectors_
                / epilogue_ipc_;
    }

    /// Cycles a step of a call of rows rows takes at least: cm_fma_lat, or
    /// the path's latency over the accumulator sets of the call's kernel.
    double step_floor(int rows) const {
        if (hp_.cm_fma_lat > 0) return hp_.cm_fma_lat;
        const int sets = terms_.kernel_sets != nullptr
                ? terms_.kernel_sets(rows, nv_)
                : 1;
        return static_cast<double>(latency_) / sets;
    }

    tile_cost_t tile(int rows) const {
        tile_cost_t t;
        if (rows <= 0) return t;
        // A tile's K passes may follow its rows (native_tile_terms_t).
        int passes = passes_;
        bool l1_fit = l1_fit_;
        if (terms_.row_passes != nullptr)
            terms_.row_passes(q_, p_, terms_, step_k_, l1_pct_bytes_, rows,
                    passes, l1_fit);
        const int full = rows / mr_, rest = rows % mr_;
        const int calls = full + (rest > 0 ? 1 : 0);
        // The first call of a pass streams the slab; the later ones re-read
        // it from L1 when the pass fits, else from L2.
        const double first = call(full > 0 ? mr_ : rest, false);
        const double later = full > 0 ? (full - 1) * call(mr_, !l1_fit)
                        + (rest > 0 ? call(rest, !l1_fit) : 0.0)
                                      : 0.0;
        t.core = slabs_
                * (first + later
                        + static_cast<double>(passes) * calls
                                * hp_.cm_call_cycles);
        // The tile's source rows come back from L2 only when they fit with
        // the tile's slab over all of K.
        if ((rows * src_bytes_ + q_.nr * wei_bytes_) * static_cast<double>(p_.K)
                > l2_share_)
            t.core += rows * static_cast<double>(p_.K) * src_bytes_ / 1024.0
                    * hp_.cm_l3_cycles;
        const double per_pass = slabs_ * later / passes;
        t.idle = passes
                * std::max(0.0,
                        per_pass
                                - static_cast<double>(hp_.cm_prefetch_kib)
                                        * mem_cycles_);
        return t;
    }

    double combine(double core, double memory) const {
        return std::max(core, memory)
                + hp_.cm_overlap_pct / 100.0 * std::min(core, memory);
    }

private:
    /// The link's time per KiB for each thread of an L3 domain of threads
    /// threads: mem_cycles times threads, at most the domain's, over the
    /// threads of its link.
    double link_price(int threads) const {
        return full_ || threads >= dt_
                ? mem_cycles_ * (static_cast<double>(dt_) / lt_)
                : mem_cycles_ * threads / lt_;
    }

    /// The threads of an L3 domain of the workers w0 .. w1 - 1 its prices
    /// take: all of a full domain's, priced as full domains.
    int domain_threads(int w0, int w1) const {
        return full_ || w1 - w0 >= dt_ ? dt_ : std::max(1, w1 - w0);
    }

    /// The least time per KiB for each of the workers w0 .. w1 - 1 of an L3
    /// domain: the one-core rate (the stream cycles, at most mem_cycles) of
    /// each core they stream on, which on shared cores (shared_cores) their
    /// threads share (domain_cores).
    ZENDNNL_NOINLINE double core_floor(int w0, int w1) const {
        const double one = std::min<double>(stream_, mem_cycles_);
        if (!shared_) return one;
        const int threads = domain_threads(w0, w1);
        const int cores = domain_cores(w0, w1);
        return cores >= threads ? one : one * threads / cores;
    }

    /// The physical cores the workers w0 .. w1 - 1 of an L3 domain on shared
    /// cores stream on: where the plan has the cores of the team's places
    /// (heuristic_params_t::place_cores), their share of the cores of the
    /// places of all the plan's workers (native_places_threads_cores), the
    /// workers sharing those cores evenly; else, and priced as full domains,
    /// the team's proportion of the domain's threads
    /// (native_team_threads_cores); at least 1.
    int domain_cores(int w0, int w1) const {
        const int threads = domain_threads(w0, w1);
        if (full_ || hp_.place_cores == nullptr || hp_.places <= 0)
            return std::max(
                    1, native_team_threads_cores(threads, team_, cores_));
        const int64_t workers = std::max(1, q_.threads);
        const int64_t cores = native_places_threads_cores(
                q_.threads, team_, hp_.place_cores, hp_.places);
        return static_cast<int>(std::clamp<int64_t>(
                (threads * cores + workers - 1) / workers, 1, threads));
    }

    const native_plan_t &q_;
    const native_problem_t &p_;
    const heuristic_params_t &hp_;
    const native_tile_terms_t &terms_;
    int step_k_ = 1;
    int slab_cols_ = 32;
    int slabs_ = 1;
    int mr_ = 1;
    double vectors_ = 2;
    int nv_ = 2;
    double ipc_ = 2;
    double epilogue_ipc_ = 2;
    int latency_ = 4;
    int passes_ = 1;
    int groups_ = 0;
    double k_steps_ = 1;
    double wei_bytes_ = 2;
    double step_bytes_ = 4;
    double src_bytes_ = 2;
    bool l1_fit_ = false;
    int64_t l1_pct_bytes_ = 0;
    double l2_share_ = 0;
    double mem_cycles_ = 1;
    double tall_ = 1;
    int stream_ = 1;
    int dt_ = 1;
    int lt_ = 1;
    int team_ = 1;
    int cores_ = 0;
    bool shared_ = false;
    bool full_ = false;
};

} // namespace

double native_plan_weight_bytes(const native_problem_t &p) {
    const double elem = native_format(p.wei_dt).geometry.elem_bits / 8.0;
    if ((native_type_bit(p.wei_dt) & kNativeGroupedTypes) == 0) return elem;
    const int gs = p.wei_group_size > 0 ? p.wei_group_size : p.K;
    return elem + static_cast<double>(p.wei_scale_bytes) / std::max(1, gs);
}

bool native_rows_tile_terms(const native_plan_t &q, const native_problem_t &p,
        const UarchParams &uarch, const heuristic_params_t &hp,
        const native_tile_inputs_t &in, native_tile_terms_t &t) {
    // An F16_PH call covers up to 64 columns, two blocks.
    t.slab_cols = native_tile_slab_cols(q.kind, q.nr);
    t.mr = q.mr;
    t.kc = std::min(std::max(1, q.kc), p.K);
    t.passes = ceil_div(p.K, t.kc);
    t.l1_fit = (q.nr * in.elem + q.mr * in.src_bytes) * t.kc * 100
            <= static_cast<double>(uarch.l1d_bytes) * in.l1_pct;
    t.l2_share = static_cast<double>(uarch.l2_bytes) * hp.bf16_l2_pct / 100.0;
    return true;
}

int native_plan_domain_cores(const UarchParams &uarch) {
    return std::max(1,
            uarch.l3_domain_cores > 0 ? uarch.l3_domain_cores
                                      : uarch.family_l3_cores);
}

int native_team_domain_threads(int threads, const UarchParams &uarch) {
    const int cores = uarch.physical_cores;
    if (cores <= 0 || threads <= cores) return 0;
    const int64_t shared
            = static_cast<int64_t>(threads) * native_plan_domain_cores(uarch);
    return static_cast<int>((shared + cores - 1) / cores);
}

int native_plan_domain_threads(
        const UarchParams &uarch, const heuristic_params_t &hp) {
    return hp.domain_threads > 0 ? hp.domain_threads
                                 : native_plan_domain_cores(uarch);
}

int native_plan_link_threads(
        const UarchParams &uarch, const heuristic_params_t &hp) {
    return hp.shared_cores ? native_plan_domain_cores(uarch)
                           : native_plan_domain_threads(uarch, hp);
}

double native_plan_mem_cycles(
        const UarchParams &uarch, const heuristic_params_t &hp) {
    if (hp.cm_mem_cycles > 0) return hp.cm_mem_cycles;
    const double cycles
            = uarch.mem_cycles > 0 ? uarch.mem_cycles : kDefaultMemCycles;
    return cycles / std::sqrt(native_plan_link_threads(uarch, hp));
}

int native_plan_stream_cycles(
        const UarchParams &uarch, const heuristic_params_t &hp) {
    if (hp.cm_stream_cycles >= 0) return hp.cm_stream_cycles;
    return uarch.stream_cycles > 0 ? uarch.stream_cycles : kDefaultStreamCycles;
}

double native_plan_tall_pct(
        const UarchParams &uarch, const heuristic_params_t &hp) {
    if (hp.cm_tall_pct >= 0) return hp.cm_tall_pct;
    const double doublings
            = std::log2(native_plan_link_threads(uarch, hp) / 8.0);
    return std::clamp(12.5 * doublings, 0.0, 50.0);
}

bool native_plan_core_streams(
        const UarchParams &uarch, const heuristic_params_t &hp) {
    return native_plan_mem_cycles(uarch, hp)
            < native_plan_stream_cycles(uarch, hp);
}

bool native_plan_cost_int8(const native_problem_t &p) {
    return native_route(p.route()).cls == native_route_class_t::channel;
}

bool native_plan_groups_fit_l3(const native_problem_t &p,
        const native_plan_t &q, const UarchParams &uarch,
        const heuristic_params_t &hp) {
    const int domains = ceil_div(
            std::max(1, q.threads), native_plan_domain_threads(uarch, hp));
    const double bytes = static_cast<double>(p.N) * p.K
            * (native_format(p.wei_dt).geometry.elem_bits / 8.0);
    return bytes * 100.0 <= static_cast<double>(uarch.l3_domain_bytes) * domains
            * hp.cm_group_l3_pct;
}

bool native_plan_slice_skewed(
        const native_plan_t &q, const heuristic_params_t &hp) {
    const int64_t threads = std::max(1, q.threads);
    const int64_t tiles = std::max(1, q.n_tiles);
    return ceil_div(tiles, threads) * threads * 100
            >= tiles * hp.cm_group_skew_pct;
}

native_plan_cost_t native_plan_cost(const native_plan_t &q,
        const native_problem_t &p, const UarchParams &uarch,
        const heuristic_params_t &hp, bool full_domains) {
    native_plan_cost_t out;
    const native_route_desc_t &route = native_route(p.route());
    if (!route.priced || q.nr < 1 || q.mr < 1 || q.mb < 1 || q.threads < 1
            || q.n_tiles < 1 || q.m_blocks < 1)
        return out;
    const native_tile_inputs_t in = tile_inputs(q, p, uarch, hp);
    const native_family_plan_t &fam = native_family_plan(p, route.family);
    native_tile_terms_t terms;
    if (!(fam.tile_terms != nullptr
                        ? fam.tile_terms(q, p, uarch, hp, in, terms)
                        : native_rows_tile_terms(q, p, uarch, hp, in, terms)))
        return out;
    const tile_model_t model(q, p, uarch, hp, in, terms, full_domains);
    const int M = p.M;
    const double tile_kib
            = static_cast<double>(q.nr) * p.K * model.weight_bytes() / 1024.0;
    const int workers = q.threads;
    const int g = q.col_groups;
    const int dt = native_plan_domain_threads(uarch, hp);
    // Domain d holds threads d * dt .. (d + 1) * dt; the last counted domain
    // holds the rest.
    const int domains = std::min(ceil_div(workers, dt), kMaxDomains);
    const auto first_of = [&](int d) { return d * dt; };
    const auto end_of = [&](int d) {
        return d == domains - 1 ? workers : std::min(workers, (d + 1) * dt);
    };
    // The memory time of each domain: the weight KiB it streams, shared by
    // its workers, at the price of its workers.
    double domain_kib[kMaxDomains] = {};
    const auto occupancy
            = [&](int d) { return std::max(1, end_of(d) - first_of(d)); };
    const auto domain_cycles = [&](int d) {
        return domain_kib[d] * model.domain_price(first_of(d), end_of(d))
                / occupancy(d);
    };
    const auto share_kib = [&](int d) {
        return domain_kib[d] / std::max(1, end_of(d) - first_of(d));
    };
    const auto keep = [&](double core, double memory, double stream, int d) {
        const double cycles = model.combine(core, memory);
        if (cycles > out.cycles) {
            out.core = core;
            out.memory = memory;
            out.cycles = cycles;
            out.stream = stream;
            out.stream_kib = share_kib(d);
        }
    };
    if (q.unit_tiles == 0 && g > 0 && workers % g == 0 && q.n_tiles % g == 0) {
        const int row_groups = workers / g;
        const int cols = q.n_tiles / g;
        const int unit = std::max(1, q.row_unit);
        const auto rows_of = [&](int rg) {
            return row_group_rows(M, unit, rg, row_groups);
        };
        // A domain streams each tile of the column groups its threads take
        // once while its share of the weights times cm_reuse_pct percent
        // fits its share of L3 (its other reads of the tile hit L3), else
        // once per thread that reads it.  The threads that read are those
        // of the row groups with rows: a range of whole row groups, whose
        // column groups (thread w takes w % g) are min(g, their count); a
        // domain of more than g of them reads some tile twice.
        const double weight_kib = static_cast<double>(q.n_tiles) * tile_kib;
        const double l3_share_kib = static_cast<double>(uarch.l3_domain_bytes)
                * hp.l3_pct / 100.0 / 1024.0;
        const bool reuse
                = weight_kib / ceil_div(workers, dt) * hp.cm_reuse_pct / 100.0
                <= l3_share_kib;
        bool rereads[kMaxDomains] = {};
        for (int d = 0; d < domains; ++d) {
            const int a = first_of(d), b = end_of(d);
            int reads = 0;
            for (int rg = a / g; rg * g < b; ++rg)
                if (rows_of(rg) > 0)
                    reads += std::min(b, (rg + 1) * g) - std::max(a, rg * g);
            domain_kib[d]
                    = (reuse ? std::min(g, reads) : reads) * cols * tile_kib;
            rereads[d] = reuse && reads > g;
        }
        for (int rg = 0; rg < row_groups; ++rg) {
            const int rows = rows_of(rg);
            if (rows <= 0) continue;
            double core = 0, idle = 0;
            for (int m0 = 0; m0 < rows; m0 += q.mb) {
                const tile_cost_t t = model.tile(std::min(q.mb, rows - m0));
                core += t.core;
                idle += t.idle;
            }
            // Every worker of the row group has the same work; in a domain
            // that reads a tile twice, the second reads come from L3.
            const double l3 = cols * tile_kib * hp.cm_l3_cycles;
            const int last_domain
                    = std::min(domains - 1, ((rg + 1) * g - 1) / dt);
            for (int d = std::min(domains - 1, rg * g / dt); d <= last_domain;
                    ++d) {
                const double reread = rereads[d] ? l3 : 0.0;
                const bool link = model.link_bound(first_of(d), end_of(d));
                keep(cols * core,
                        domain_cycles(d) + model.idle_tiles(cols, link) * idle
                                + reread,
                        domain_cycles(d) + reread, d);
            }
        }
        return out;
    }
    if (q.unit_tiles == 0 && g > 0 && g <= workers && g <= q.n_tiles
            && native_row_groups_any_shape(q.kind)) {
        // Row groups of g adjacent workers, the last of the workers left, as
        // native_partition_t takes them: a group's rows in whole row units
        // in proportion to its workers, its tiles (its row blocks of each
        // column tile, column by column) split evenly over its workers.
        const int unit = std::max(1, q.row_unit);
        const int64_t row_units = (static_cast<int64_t>(M) + unit - 1) / unit;
        const auto row_at = [&](int w) {
            return static_cast<int>(
                    std::min<int64_t>(M, row_units * w / workers * unit));
        };
        // Worker w's tiles, of them the last row block of a column, its first
        // and one past its last column tile, its first tile of its group's
        // order and the row blocks of a column of its group.
        struct group_share_t {
            int64_t count = 0, lasts = 0, c0 = 0, c1 = 0, u0 = 0, blocks = 1;
        };
        const auto share_of = [&](int w) {
            group_share_t s;
            const int g0 = w / g * g;
            const int size = std::min(g, workers - g0);
            const int64_t blocks = (static_cast<int64_t>(row_at(g0 + size))
                                           - row_at(g0) + q.mb - 1)
                    / q.mb;
            const int64_t n = blocks * q.n_tiles;
            const int64_t u0 = n * (w - g0) / size;
            const int64_t u1 = n * (w - g0 + 1) / size;
            s.count = u1 - u0;
            if (s.count > 0) {
                s.lasts = u1 / blocks - u0 / blocks;
                s.c0 = u0 / blocks;
                s.c1 = (u1 - 1) / blocks + 1;
                s.u0 = u0;
                s.blocks = blocks;
            }
            return s;
        };
        // A domain streams each tile its workers read once while its share
        // of the weights times cm_reuse_pct percent fits its share of L3,
        // else once per worker that reads it.  A whole group of a domain
        // reads every tile; the parts of at most two groups the domain
        // holds read the columns between their first and last workers'.
        const double weight_kib = static_cast<double>(q.n_tiles) * tile_kib;
        const double l3_share_kib = static_cast<double>(uarch.l3_domain_bytes)
                * hp.l3_pct / 100.0 / 1024.0;
        const bool reuse
                = weight_kib / ceil_div(workers, dt) * hp.cm_reuse_pct / 100.0
                <= l3_share_kib;
        bool rereads[kMaxDomains] = {};
        for (int d = 0; d < domains; ++d) {
            const int a = first_of(d), b = end_of(d);
            int64_t reads = 0, distinct = 0, lo[2] = {}, hi[2] = {};
            int parts = 0;
            bool whole = false;
            for (int g0 = a / g * g; g0 < b; g0 += g) {
                const int g1 = std::min(workers, g0 + g);
                const int w0 = std::max(a, g0), w1 = std::min(b, g1);
                int64_t first = q.n_tiles, end = 0;
                for (int w = w0; w < w1; ++w) {
                    const group_share_t s = share_of(w);
                    if (s.count == 0) continue;
                    reads += s.c1 - s.c0;
                    first = std::min(first, s.c0);
                    end = std::max(end, s.c1);
                }
                if (end <= first) continue;
                if (w0 == g0 && w1 == g1) {
                    whole = true;
                } else if (parts < 2) {
                    lo[parts] = first;
                    hi[parts] = end;
                    ++parts;
                }
            }
            if (whole) {
                distinct = q.n_tiles;
            } else {
                for (int i = 0; i < parts; ++i)
                    distinct += hi[i] - lo[i];
                if (parts == 2)
                    distinct -= std::max<int64_t>(
                            0, std::min(hi[0], hi[1]) - std::max(lo[0], lo[1]));
            }
            domain_kib[d] = (reuse ? distinct : reads) * tile_kib;
            rereads[d] = reuse && reads > distinct;
        }
        const tile_cost_t full = model.tile(q.mb);
        for (int g0 = 0; g0 < workers; g0 += g) {
            const int size = std::min(g, workers - g0);
            const int rows = row_at(g0 + size) - row_at(g0);
            if (rows <= 0) continue;
            const int blocks = ceil_div(rows, q.mb);
            const tile_cost_t last = model.tile(rows - (blocks - 1) * q.mb);
            for (int w = g0; w < g0 + size; ++w) {
                const group_share_t s = share_of(w);
                if (s.count == 0) continue;
                // A tile the worker's domain reads twice comes from L3 the
                // second time.
                const int d = std::min(domains - 1, w / dt);
                const int64_t cols = s.c1 - s.c0;
                const double reread
                        = rereads[d] ? cols * tile_kib * hp.cm_l3_cycles : 0.0;
                const double stream = domain_cycles(d) + reread;
                // The stream idles behind each of the worker's tiles, of its
                // first idle_tiles columns.
                const int64_t end = std::min(s.u0 + s.count,
                        static_cast<int64_t>(s.c0
                                + model.idle_tiles(cols,
                                        model.link_bound(
                                                first_of(d), end_of(d))))
                                * s.blocks);
                const int64_t idled = std::max<int64_t>(0, end - s.u0);
                const int64_t idled_lasts
                        = idled > 0 ? end / s.blocks - s.u0 / s.blocks : 0;
                keep((s.count - s.lasts) * full.core + s.lasts * last.core,
                        stream + (idled - idled_lasts) * full.idle
                                + idled_lasts * last.idle,
                        stream, d);
            }
        }
        return out;
    }
    // The slice of the grid: worker w takes tiles tiles * w / workers ..
    // tiles * (w + 1) / workers of the m_inner order (row blocks inner);
    // each column it visits streams once.  The workers' ranges step by
    // per or per + 1 tiles, and a range's row blocks by whole columns, so
    // the loops divide nothing.
    const int last = M - (q.m_blocks - 1) * q.mb;
    const tile_cost_t full_tile = model.tile(q.mb);
    const tile_cost_t last_tile = model.tile(last);
    const int64_t mbs = q.m_blocks;
    const int64_t tiles = mbs * q.n_tiles;
    const bool n_inner = q.traversal == native_traversal_t::n_inner;
    const int64_t per = tiles / workers, extra = tiles % workers;
    const int64_t first_last = (mbs - 1) * q.n_tiles;
    struct share_t {
        int64_t count = 0, lasts = 0, cols = 0;
    };
    // The ranges of the workers in order; step(s) gives worker w's share.
    struct walk_t {
        int64_t t0 = 0, col = 0, row = 0, err = 0;
    };
    const int64_t col_step[2] = {per / mbs, (per + 1) / mbs};
    const int64_t row_step[2] = {per % mbs, (per + 1) % mbs};
    const auto step = [&](walk_t &c) {
        share_t s;
        c.err += extra;
        const int longer = c.err >= workers ? 1 : 0;
        if (longer) c.err -= workers;
        s.count = per + longer;
        int64_t col = c.col + col_step[longer];
        int64_t row = c.row + row_step[longer];
        if (row >= mbs) {
            row -= mbs;
            ++col;
        }
        if (s.count > 0) {
            if (!n_inner) {
                s.lasts = col - c.col;
                s.cols = (row == 0 ? col - 1 : col) - c.col + 1;
            } else {
                const int64_t t1 = c.t0 + s.count;
                s.lasts = std::max<int64_t>(0, t1 - std::max(c.t0, first_last));
                s.cols = std::min<int64_t>(q.n_tiles, s.count);
            }
        }
        c.t0 += s.count;
        c.col = col;
        c.row = row;
        return s;
    };
    walk_t c;
    for (int d = 0; d < domains; ++d)
        for (int w = first_of(d); w < end_of(d); ++w)
            domain_kib[d] += step(c).cols * tile_kib;
    c = walk_t {};
    for (int d = 0; d < domains; ++d) {
        const double memory = domain_cycles(d);
        const bool link = model.link_bound(first_of(d), end_of(d));
        for (int w = first_of(d); w < end_of(d); ++w) {
            const share_t s = step(c);
            if (s.count == 0) continue;
            const int64_t fulls = s.count - s.lasts;
            const double core
                    = fulls * full_tile.core + s.lasts * last_tile.core;
            // The first row block of each column streams the column's
            // weights.
            const double idle = model.idle_tiles(s.cols, link)
                    * (mbs > 1 || s.lasts == 0 ? full_tile.idle
                                               : last_tile.idle);
            keep(core, memory + idle, memory, d);
        }
    }
    return out;
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
