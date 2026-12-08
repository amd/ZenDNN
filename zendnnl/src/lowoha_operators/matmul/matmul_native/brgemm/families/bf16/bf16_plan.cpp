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

#include "lowoha_operators/matmul/matmul_native/brgemm/families/bf16/bf16_plan.hpp"

#include <algorithm>
#include <cstdint>

#include "lowoha_operators/matmul/matmul_native/brgemm/looper/native_family_traits.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_grid.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_passes.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_utils.hpp"

#include "lowoha_operators/matmul/matmul_native/common/native_numerics.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

namespace {

/// Row blocks per superblock of the m_inner slice q of a BF16 call
/// (bf16_superblock), or 0 where it takes none: sb_kib KiB of source rows,
/// at least one row block, where those are fewer than its row blocks and the
/// source and the B slabs of a domain's threads exceed the domain's share of
/// L3, or a domain's share of the weight and one superblock fit half of its
/// L3.  Source elements are elem bytes, weight elements wei_elem bytes.
int superblock_blocks(const native_plan_t &q, int M, int N, int K, int elem,
        double wei_elem, int dt, int64_t l3_share, int64_t domain_bytes,
        const heuristic_params_t &hp) {
    if (q.m_blocks <= 1 || q.n_tiles <= 1 || domain_bytes <= 0) return 0;
    const int64_t block_bytes
            = std::max<int64_t>(static_cast<int64_t>(q.mb) * K * elem, 1);
    const int64_t sb = std::max<int64_t>(
            1, static_cast<int64_t>(hp.bf16.sb_kib) * 1024 / block_bytes);
    if (sb >= q.m_blocks) return 0;
    const int de = std::min(std::max(1, dt), q.threads);
    const int64_t source = static_cast<int64_t>(M) * K * elem;
    const int64_t slabs = static_cast<int64_t>(
            static_cast<double>(de) * q.nr * K * wei_elem);
    const int64_t weight_share = static_cast<int64_t>(static_cast<double>(N) * K
            * wei_elem / ceil_div(q.threads, std::max(1, dt)));
    return source + slabs > l3_share
                    || 2 * (weight_share + sb * block_bytes) <= domain_bytes
            ? static_cast<int>(sb)
            : 0;
}

/// The rows from which a BF16 call of a padded N whose output rows are not
/// whole cache lines apart takes the blocks schedule over several L3
/// domains, or walks the columns of each row block on one.
constexpr int kVocabMinM = 8192;

/// Whether p's output rows are not whole cache lines apart: an N not a
/// multiple of the layout's blocks (valid_n) whose row of dst elements is not
/// a multiple of 64 bytes.
bool out_rows_not_whole_lines(const native_problem_t &p) {
    return p.valid_n > 0
            && static_cast<int64_t>(p.valid_n) * native_dst_elem_bytes(p) % 64
            != 0;
}

} // namespace

void native_bf16_k_passes(const native_plan_ctx_t &c, native_plan_t &q) {
    native_rows_passes_t o;
    o.l1_max_m = c.hp.decode_m;
    native_rows_k_passes(c, q, o);
}

native_schedule_terms_t native_bf16_schedule_terms(
        const native_plan_ctx_t &c, const native_plan_t &q) {
    const int N = c.p.N, K = c.p.K;
    native_schedule_terms_t t = native_rows_schedule_terms(c, q);
    // A BF16 weight that fits twice the L2 keeps the slice up to K
    // kSmallWeightMaxK: each thread re-reads only the source rows of its few
    // column tiles, which a domain's threads share in L3, and row groups
    // would not keep those reads in L3.  A longer K gives each tile enough
    // work to share its source rows within a domain: there the slice, whose
    // domains each read the whole source, gives way to the narrow-N blocks.
    constexpr int kSmallWeightMaxK = 2048;
    t.small_weight = K <= kSmallWeightMaxK
            && static_cast<double>(N) * K * c.wei_esz
                    <= 2.0 * static_cast<double>(c.uarch.l2_bytes);
    return t;
}

bool native_bf16_schedule(const native_plan_ctx_t &c, native_plan_t &q,
        const native_auto_schedule_t &s) {
    const native_problem_t &p = c.p;
    const UarchParams &uarch = c.uarch;
    const heuristic_params_t &hp = c.hp;
    const int M = p.M, N = p.N, K = p.K;
    const int dt = c.dt;
    // A BF16 slice of 2048 to 8191 rows, and at least bf16_blocks_min_m,
    // and N of 384 to 3072: the workers of each domain start their
    // column tiles at different row blocks, so the domain reads the
    // whole source once per column tile it takes.  Under the same L3
    // bound it takes the blocks schedule; row groups an earlier rule
    // chose stay, and a narrower N is left to the narrow-N rules below.
    // Where an L3 domain holds more than kNativeWideDomainCores cores, N
    // starts at 768: a narrower N gains nothing there.
    constexpr int kSliceBlocksMinM = 2048, kSliceBlocksMaxM = 8191,
                  kSliceBlocksMinN = 384, kSliceBlocksWideMinN = 768,
                  kSliceBlocksMaxN = 3072;
    const int slice_blocks_min_n
            = c.machine.wide_domain ? kSliceBlocksWideMinN : kSliceBlocksMinN;
    if (c.on.blocks && s.domains > 1 && q.unit_tiles == 0 && q.col_groups == 0
            && M >= std::max(kSliceBlocksMinM, hp.bf16_blocks_min_m)
            && M <= kSliceBlocksMaxM && N >= slice_blocks_min_n
            && N <= kSliceBlocksMaxN && s.share_bytes <= s.l3_share)
        native_take_blocks(c, q);
    // A BF16 slice of 4096 to 16383 rows, N above kSliceBlocksMaxN up to 4096
    // in whole blocks and K of 512 to 1024 (the FFN up projections of the
    // 1024-wide HF models), on a team of several and at most
    // kWideBlocksDomains L3 domains of at most kWideBlocksDomainCores cores:
    // each worker of the slice sweeps every column tile of its row block.
    // Under the same L3 bound it takes the blocks schedule, in units of two
    // column tiles, whose row block a unit's second tile reads from L2; that
    // ran 2 to 3 percent faster at 31 threads and 5 to 6 percent at 32 (M 4096
    // and 8192, N 4096, K 1024, four 8-core domains) than the slice, and units
    // of one or four tiles in between.  Larger domains and teams were not
    // measured.
    constexpr int kWideBlocksMinM = 4096, kWideBlocksMaxM = 16383,
                  kWideBlocksMaxN = 4096, kWideBlocksMinK = 512,
                  kWideBlocksMaxK = 1024, kWideBlocksTiles = 2,
                  kWideBlocksDomainCores = 8, kWideBlocksDomains = 4;
    const int domain_cores = native_plan_domain_cores(uarch);
    if (c.on.blocks && s.domains > 1 && domain_cores <= kWideBlocksDomainCores
            && q.threads <= kWideBlocksDomains * domain_cores
            && q.unit_tiles == 0 && q.col_groups == 0 && p.valid_n == 0
            && M >= std::max(kWideBlocksMinM, hp.bf16_blocks_min_m)
            && M <= kWideBlocksMaxM && N > kSliceBlocksMaxN
            && N <= kWideBlocksMaxN && K >= kWideBlocksMinK
            && K <= kWideBlocksMaxK && s.share_bytes <= s.l3_share)
        native_take_blocks(c, q, kWideBlocksTiles);
    const bool narrow_blocks = native_narrow_blocks(c, q, s);
    // A team over several domains that is not a multiple of the domain
    // starts the slices of each domain at different row blocks, so a source
    // the L3 share keeps and a BF16 weight above a third of that share
    // overflow the domain's L3.  The domain's row groups apply up to a
    // weight of one L3 domain, where each group's band of rows holds at
    // least two and a half blocks of block_rows (or a pinned mb); a smaller
    // or a larger weight, or a thinner band, keeps the slice.
    const double weight = static_cast<double>(N) * K * c.wei_esz;
    if (c.on.traffic && !narrow_blocks && q.col_groups == 0 && q.unit_tiles == 0
            && dt > 1 && q.threads > dt && q.threads % dt != 0
            && q.n_tiles % q.threads != 0
            && 3.0 * weight > static_cast<double>(s.l3_share)
            && weight <= static_cast<double>(uarch.l3_domain_bytes)
            && int64_t {2} * M * dt >= int64_t {5}
                            * (hp.mb > 0 ? hp.mb : hp.block_rows) * q.threads)
        q.col_groups = native_domain_col_groups(
                q, dt, c.any_team, c.fam.domain_groups_by_rules);
    // A BF16 call of many rows whose output rows are not whole cache lines
    // apart (an N not a multiple of the blocks, valid_n) writes, in the
    // slice, the line two column tiles share once from each, long apart:
    // from kVocabMinM rows, an output above twice the domain's L3 share
    // takes the blocks schedule, and fewer rows keep the slice.  One column
    // tile shares no line and keeps the slice; a small weight keeps it, as
    // above.
    const int64_t out_row
            = static_cast<int64_t>(p.valid_n) * native_dst_elem_bytes(p);
    if (c.on.blocks && s.domains > 1 && out_rows_not_whole_lines(p)
            && !s.terms.small_weight && M >= kVocabMinM && q.n_tiles > 1
            && q.col_groups == 0 && q.unit_tiles == 0
            && static_cast<double>(M) * out_row
                    > 2.0 * static_cast<double>(s.l3_share))
        native_take_blocks(c, q);
    return narrow_blocks;
}

void native_bf16_shape(
        const native_plan_ctx_t &c, native_plan_t &q, bool narrow_blocks) {
    const native_problem_t &p = c.p;
    const heuristic_params_t &hp = c.hp;
    const int M = p.M, N = p.N, K = p.K;
    // A BF16 call above decode rows, of no more columns than rows, whose
    // source an L3 domain does not keep (a quarter of one at K up to 1024,
    // two at any K) or whose few column tiles leave each worker of a slice a
    // column of many rows (N up to 2048, M from 4096): walking the columns of
    // each row block reads each source row once, where walking the rows of
    // each column tile reads the source again for every tile.  Only a slice
    // of several row blocks and column tiles reads the traversal.
    // A K above 8192 keeps m_inner: there walking the columns of each row
    // block is not faster for every N.
    constexpr int kTraversalMaxK = 8192;
    const int64_t source_bytes = static_cast<int64_t>(M) * K * c.esz;
    const int64_t domain_bytes = static_cast<int64_t>(c.uarch.l3_domain_bytes);
    if (hp.bf16.traversal != 0 && hp.traversal == native_traversal_t::m_inner
            && M > hp.decode_m && q.col_groups == 0 && q.unit_tiles == 0
            && !narrow_blocks && q.m_blocks > 1 && q.n_tiles > 1 && N <= M
            && K <= kTraversalMaxK && domain_bytes > 0
            && ((K <= 1024 && 4 * source_bytes >= domain_bytes)
                    || source_bytes >= 2 * domain_bytes
                    || (N <= 2048 && M >= 4096)))
        q.traversal = native_traversal_t::n_inner;
    // A BF16 slice from kVocabMinM rows whose output rows are not whole cache
    // lines apart (a padded N), on a team of several threads inside one large
    // L3 domain, which the blocks schedule of the vocabulary projections over
    // several domains does not take: walking the columns of each row block
    // writes the line two column tiles share from one worker within one row
    // block, where walking the rows of each column tile writes its two halves
    // a whole sweep apart.  It ran 1 to 2 percent faster at K 512 to 1024 and
    // 4 to 5 percent at K 128 (the vocabulary projections of the HF corpora,
    // 31 and 32 threads of a 32-core domain), and below kVocabMinM rows up to
    // 17 percent slower.
    if (hp.bf16.traversal != 0 && hp.traversal == native_traversal_t::m_inner
            && M >= kVocabMinM && out_rows_not_whole_lines(p)
            && q.col_groups == 0 && q.unit_tiles == 0 && !narrow_blocks
            && q.m_blocks > 1 && q.n_tiles > 1 && K <= kTraversalMaxK
            && c.machine.wide_domain && domain_bytes > 0 && q.threads > 1
            && ceil_div(q.threads, std::max(1, c.dt)) == 1)
        q.traversal = native_traversal_t::n_inner;
    // A BF16 slice that walks the columns of each row block reads the block's
    // source rows again for every column tile: where an L3 domain holds more
    // than kNativeWideDomainCores cores, a one-pass block whose source rows
    // exceed the panel, kPanelL2Pct percent of L2 over the threads that share
    // one L2 (native_plan_l2_caches), takes the most rows of whole calls that
    // fit it.  Row groups and the blocks schedule do not walk by the traversal
    // and keep their rows.  The BERT-family FFN-down projections (M 4096 to
    // 16384, K 3072 and 4096) ran 1.5 to 3 percent faster at 32 threads of a
    // 32-core domain with blocks of 96 to 144 rows than of 192.
    constexpr int kPanelL2Pct = 75;
    const int64_t panel = static_cast<int64_t>(c.uarch.l2_bytes) * kPanelL2Pct
            / 100 * native_plan_l2_caches(q, c.machine, c.p.threads, c.hp)
            / std::max(1, q.threads);
    if (hp.bf16.traversal != 0 && q.traversal == native_traversal_t::n_inner
            && c.machine.wide_domain && q.col_groups == 0 && q.unit_tiles == 0
            && !narrow_blocks && hp.mb == 0 && q.kc >= K && q.mr > 0
            && static_cast<int64_t>(q.mb) * K * c.esz > panel) {
        const int rows
                = static_cast<int>(panel / (static_cast<int64_t>(K) * c.esz))
                / q.mr * q.mr;
        if (rows >= q.mr) {
            q.mb = rows;
            q.m_blocks = ceil_div(M, q.mb);
            q.threads = std::max(1,
                    std::min(c.threads,
                            q.tiles() / std::max(1, hp.min_tiles_per_thread)));
        }
    }
    // A BF16 slice above decode rows that walks the rows of each column tile
    // takes its row blocks in superblocks (superblock_blocks), which
    // native_partition_t walks.
    q.sb_blocks = hp.bf16.superblock != 0
                    && q.traversal == native_traversal_t::m_inner
                    && M > hp.decode_m && q.col_groups == 0 && q.unit_tiles == 0
            ? superblock_blocks(q, M, N, K, c.esz, c.wei_esz, c.dt,
                      domain_bytes * hp.l3_pct / 100, domain_bytes, hp)
            : 0;
}

bool native_bf16_refine(const native_plan_ctx_t &c, native_plan_t &q) {
    const native_problem_t &p = c.p;
    const heuristic_params_t &hp = c.hp;
    const int M = p.M, N = p.N;
    // Few column tiles against the team: with fewer than two 32-column tiles
    // per L3 domain in the slice, each domain reads from memory the source
    // rows of its column tiles, and each row is read once per column tile,
    // by up to all the domains.  BF16 tiles of several 32-column slabs that
    // are fewer than the domains cut the domains that read each row.  The
    // widest such tile whose plan, by these rules at its width, gives the
    // busiest worker at most min_gain_pct percent more work replaces the
    // 32-column plan.  The wide plan may take the blocks schedule; it is
    // weighed as the slice of its grid.  The domains are those of the
    // planned team.
    const int team_domains = ceil_div(q.threads, std::max(1, c.dt));
    if (hp.bf16.narrow_n != 0 && hp.nr == 0 && M >= hp.bf16.narrow_n_min_m
            && q.nr == kNativeMaxCallCols && q.col_groups == 0
            && q.unit_tiles == 0 && q.n_tiles < 2 * team_domains) {
        const int64_t work = native_busiest_work(q, M, c.bytes);
        const int64_t most
                = work + work * std::clamp(hp.min_gain_pct, 0, 100) / 100;
        heuristic_params_t wide = hp;
        for (int nr = kNativeMaxTileCols; nr > q.nr; nr /= 2) {
            if (N % nr != 0 || N / nr >= team_domains
                    || !native_slab_tile_width(
                            native_kernel_kind_t::bf16, nr, p.pack_nr))
                continue;
            wide.nr = nr;
            const native_plan_t w = native_rules_plan(p, c.uarch, wide);
            if (native_busiest_work(w, M, c.bytes) <= most
                    && validate_native_plan(w, p) == nullptr) {
                q = w;
                return true;
            }
        }
    }
    return false;
}

native_plan_t native_bf16_model_plan(
        const native_plan_ctx_t &ctx, const native_plan_t &q) {
    const native_problem_t &p = ctx.p;
    const heuristic_params_t &hp = ctx.hp;
    // Fewer column tiles than threads, which the model leaves to the rules:
    // above decode rows, where an L3 domain holds more than
    // kNativeWideDomainCores cores, a BF16 plan takes kShortRowsCallRows rows
    // per call unless the busiest worker of its grid has more work than that
    // of the rules' plan.  The rule does not read the model's inputs
    // (cm_short_rows, cm_tall_pct).  The HF corpora's such calls ran 1.4 to
    // 2.6 percent faster (time-weighted) on 32 threads of a 32-core L3
    // domain; a grid of more work for its busiest worker (M 2048, N 512 at 31
    // threads) ran up to 6 percent slower.  A plan of K passes keeps its rows:
    // each row call reads the pass's slab again from L2, and more calls of
    // fewer rows ran 6 percent slower (M 256, N 512, K 197951).  So does a K
    // of at most kShortRowsMaxK, whose calls are too short for the price of
    // more of them (up to 12 percent slower at K 64).
    constexpr int kShortRowsCallRows = 8;
    constexpr int kShortRowsMaxK = 128;
    if (ctx.rd.cls == native_route_class_t::rows && ctx.rd.priced
            && q.nr >= kNativeMaxCallCols && q.mr >= 1
            && q.n_tiles < q.threads) {
        if (hp.mr == 0 && kShortRowsCallRows < hp.tall_rows
                && q.mr > kShortRowsCallRows && p.M > hp.decode_m
                && p.K > kShortRowsMaxK && q.kc >= p.K
                && ctx.machine.wide_domain) {
            heuristic_params_t rows = hp;
            rows.tall_rows = kShortRowsCallRows;
            const native_plan_t s = native_rules_plan(p, ctx.uarch, rows);
            if (validate_native_plan(s, p) == nullptr
                    && native_busiest_work(s, p.M, 0)
                            <= native_busiest_work(q, p.M, 0))
                return s;
        }
        return q;
    }
    native_rows_model_t m;
    m.block_k_bound = true;
    return native_rows_model_plan(ctx, q, m);
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
