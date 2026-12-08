# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ******************************************************************************
"""The BF16 family: its K passes (the L1 pass up to decode_m rows), its schedule terms (a small weight keeps the
slice), its schedule rules (the slice blocks, the row groups of a team that is not a multiple of the domain, the
blocks of a padded N), its shape (the traversal rule, the superblocks), its refine (the narrow-N tiles of several
slabs) and its model plan (the K bound of the short M blocks), the rules behind bf16_narrow_n, bf16_traversal and
bf16_superblock.  Its row groups are of any team (row_groups_any_team) in a build with them
(core.any_team_build); a build without them has none of the rules of small weights, of uneven teams and of
padded N, and takes the L1 pass at any M."""

from typing import Any, Dict, Optional

from ...cost import MAX_SLAB_TILE_COLS, ceil_div, domain_cores
from ...problems import DST_BYTES
from ..core import (INT64_MAX, MAX_TILE_COLS, AutoSchedule, FamilyPlan, Plan, PlanCtx, RowsModel, RowsPasses,
                    RowsReasons, ScheduleTerms, busiest_work, domain_col_groups, narrow_blocks, plan_l2_caches,
                    rows_k_passes, rows_model_plan, rows_plan_line_pass, rules_plan,
                    slab_tile_width, take_blocks, validate_plan)

KEYS = ("bf16_narrow_n", "bf16_narrow_n_min_m", "bf16_traversal", "bf16_superblock", "sb_kib")
AUTO = ()
SWITCHES = ("bf16_narrow_n", "bf16_traversal", "bf16_superblock")
RULE_OFF: Dict[str, Any] = {}
BUILDS_ON = ()

# The rows and columns of a BF16 slice the blocks schedule replaces, and the key of the build
# that brought the rule.
SLICE_BLOCKS_MIN_M, SLICE_BLOCKS_MAX_M = 2048, 8191
SLICE_BLOCKS_MIN_N, SLICE_BLOCKS_WIDE_MIN_N, SLICE_BLOCKS_MAX_N = 384, 768, 3072
SLICE_BLOCKS_KEY = "bf16_traversal"
# The key of the build that brought BF16 row groups of any team (bf16_superblock, with the superblocks):
# a schema without it is of an earlier build, whose BF16 row groups divide the team and the column tiles
# as the other types' do, whose slice blocks take N from SLICE_BLOCKS_MIN_N on every domain, whose BF16
# calls take L1 passes at any M, and which has none of the rules of small weights, of teams that are not a
# multiple of the domain and of padded N (any_team_build), nor any rule of a later build: the wide slice blocks,
# the one-domain column walk of a padded N, the short rows of few column tiles and the L2 panel of column
# walks.  The builds from the key up to those rules have one schema (version 1), which does not tell them
# apart: for them the mirror gives the current build's plans.
ANY_TEAM_KEY = "bf16_superblock"
# kVocabMinM of the planner: the rows from which a BF16 call of a padded N whose output rows are not whole cache
# lines apart (out_rows_not_whole_lines) takes the blocks schedule over several L3 domains, for an output above
# twice the L3 share, or walks the columns of each row block on a team of several threads inside one wide L3
# domain.
VOCAB_MIN_M = 8192
# kSmallWeightMaxK of the planner: the longest K at which a BF16 weight that fits twice the L2 keeps
# the slice.
SMALL_WEIGHT_MAX_K = 2048
# The longest K of a BF16 slice the traversal rule walks by columns.
TRAVERSAL_MAX_K = 8192
# The rows, the widest N and the K of a BF16 slice of N above SLICE_BLOCKS_MAX_N the blocks schedule
# replaces, the column tiles of its units, and the largest L3 domain (cores) and the most such domains of
# the team it takes (those measured).
WIDE_BLOCKS_MIN_M, WIDE_BLOCKS_MAX_M = 4096, 16383
WIDE_BLOCKS_MAX_N, WIDE_BLOCKS_MIN_K, WIDE_BLOCKS_MAX_K, WIDE_BLOCKS_TILES = 4096, 512, 1024, 2
WIDE_BLOCKS_DOMAIN_CORES, WIDE_BLOCKS_DOMAINS = 8, 4
# kShortRowsCallRows and kShortRowsMaxK of the planner: the rows per call a BF16 plan of fewer column tiles than
# threads takes on a wide L3 domain, whatever cm_short_rows and cm_tall_pct set, and the longest K at which it
# keeps its rows per call.
SHORT_ROWS_CALL_ROWS = 8
SHORT_ROWS_MAX_K = 128
# kPanelL2Pct of the planner: the share of L2 (percent), over the threads of one L2, a row block's source rows
# over all of K take at most in a BF16 slice that walks the columns of each row block on a wide L3 domain.
PANEL_L2_PCT = 75


def out_rows_not_whole_lines(p) -> bool:
    """out_rows_not_whole_lines: p's output rows are not whole cache lines apart, an N not a multiple of the
    layout's blocks whose row of dst elements is not a multiple of 64 bytes."""
    return p.n != p.plan_n and (p.n * DST_BYTES[p.dst]) % 64 != 0


def k_passes(c: PlanCtx, q: Plan) -> None:
    """native_bf16_k_passes: the K passes of the rows routes (rows_k_passes), the L1 pass of a plan of at most
    decode_m rows in a build of row groups of any team."""
    rows_k_passes(c, q, RowsPasses(l1_max_m=c.hp["decode_m"] if c.any_team else INT64_MAX))


def schedule_terms(c: PlanCtx, q: Plan) -> ScheduleTerms:
    """native_bf16_schedule_terms: a BF16 weight that fits twice the L2 keeps the slice up to K SMALL_WEIGHT_MAX_K
    (a build of row groups of any team); the core's blocks terms."""
    p = c.p
    k = p.k
    small_weight = (c.any_team and k <= SMALL_WEIGHT_MAX_K
                    and float(p.plan_n) * k * c.wei_esz <= 2.0 * float(c.uarch.l2_bytes))
    return ScheduleTerms(small_weight, c.hp["bf16_blocks_min_m"], "slab_over_l2")


def schedule(c: PlanCtx, q: Plan, s: AutoSchedule) -> bool:
    """native_bf16_schedule: the slice blocks, then the narrow blocks (narrow_blocks), the row groups of a team
    that is not a multiple of the domain and the blocks of a padded N; whether the plan takes the narrow
    blocks."""
    p, uarch, hp, schema = c.p, c.uarch, c.hp, c.schema
    m, n, k = p.m, p.plan_n, p.k
    dt = c.dt
    # A BF16 slice of 2048 to 8191 rows, and at least bf16_blocks_min_m, and N of 384 to
    # 3072: the workers of each domain start their column tiles at different row blocks,
    # so the domain reads the whole source once per column tile it takes.  Under the same
    # L3 bound it takes the blocks schedule; row groups an earlier rule chose stay, and a
    # narrower N is left to the narrow-N rules.  Where the L3 domain is wide (a build of row
    # groups of any team), N starts at SLICE_BLOCKS_WIDE_MIN_N.  A build whose schema lacks
    # SLICE_BLOCKS_KEY does not have the rule.
    slice_blocks_min_n = (SLICE_BLOCKS_MIN_N if not c.machine.wide_domain or not c.any_team
                          else SLICE_BLOCKS_WIDE_MIN_N)
    if (c.on.blocks and s.domains > 1 and q.unit_tiles == 0 and q.col_groups == 0
            and SLICE_BLOCKS_KEY in schema.key_map
            and max(SLICE_BLOCKS_MIN_M, hp["bf16_blocks_min_m"]) <= m <= SLICE_BLOCKS_MAX_M
            and slice_blocks_min_n <= n <= SLICE_BLOCKS_MAX_N and s.share_bytes <= s.l3_share):
        take_blocks(c, q)
    # A BF16 slice of WIDE_BLOCKS_MIN_M to WIDE_BLOCKS_MAX_M rows, N above SLICE_BLOCKS_MAX_N up to
    # WIDE_BLOCKS_MAX_N in whole blocks and K of WIDE_BLOCKS_MIN_K to WIDE_BLOCKS_MAX_K, on a team of several and
    # at most WIDE_BLOCKS_DOMAINS L3 domains of at most WIDE_BLOCKS_DOMAIN_CORES cores, takes the blocks schedule
    # under the same L3 bound, in units of WIDE_BLOCKS_TILES column tiles: a rule of a build after
    # ANY_TEAM_KEY's (see there).
    cores = domain_cores(uarch)
    if (c.any_team and c.on.blocks and s.domains > 1 and cores <= WIDE_BLOCKS_DOMAIN_CORES
            and q.threads <= WIDE_BLOCKS_DOMAINS * cores and q.unit_tiles == 0
            and q.col_groups == 0 and p.n == n
            and max(WIDE_BLOCKS_MIN_M, hp["bf16_blocks_min_m"]) <= m <= WIDE_BLOCKS_MAX_M
            and SLICE_BLOCKS_MAX_N < n <= WIDE_BLOCKS_MAX_N and WIDE_BLOCKS_MIN_K <= k <= WIDE_BLOCKS_MAX_K
            and s.share_bytes <= s.l3_share):
        take_blocks(c, q, WIDE_BLOCKS_TILES)
    narrow = narrow_blocks(c, q, s)
    # A team over several domains not a multiple of the domain starts each domain's slices at
    # different row blocks: a BF16 weight above a third of the L3 share and up to one L3 domain,
    # with bands of two and a half blocks of block_rows (or a pinned mb) a group, takes the
    # domain's row groups.
    weight = float(n) * k * c.wei_esz
    if (c.any_team and c.on.traffic and not narrow and q.col_groups == 0
            and q.unit_tiles == 0
            and dt > 1 and q.threads > dt and q.threads % dt and q.n_tiles % q.threads
            and 3.0 * weight > float(s.l3_share)
            and weight <= float(uarch.l3_bytes)
            and 2 * m * dt >= 5 * (hp["mb"] if hp["mb"] > 0 else hp["block_rows"]) * q.threads):
        q.col_groups = domain_col_groups(q, dt, True, True)
    # A BF16 call of many rows whose output rows are not whole cache lines apart (a padded N)
    # takes the blocks schedule from VOCAB_MIN_M rows for an output above twice the L3 share, over
    # at least two column tiles; a small weight keeps the slice.
    out_row = p.n * DST_BYTES[p.dst]
    if (c.any_team and c.on.blocks and s.domains > 1 and out_rows_not_whole_lines(p)
            and not s.terms.small_weight and m >= VOCAB_MIN_M and q.n_tiles > 1
            and q.col_groups == 0 and q.unit_tiles == 0 and float(m) * out_row > 2.0 * float(s.l3_share)):
        take_blocks(c, q)
    return narrow


def superblock_blocks(q: Plan, m: int, n: int, k: int, elem: int, wei_elem: float, dt: int, l3_share: int,
                      domain_bytes: int, hp: Dict[str, Any]) -> int:
    """superblock_blocks: row blocks per superblock of the m_inner slice q of a BF16 call
    (bf16_superblock), or 0 where it takes none: sb_kib KiB of source rows, at least one row block, where
    those are fewer than its row blocks and the source and the B slabs of a domain's threads exceed the
    domain's share of L3, or a domain's share of the weight and one superblock fit half of its L3."""
    if q.m_blocks <= 1 or q.n_tiles <= 1 or domain_bytes <= 0:
        return 0
    block_bytes = max(q.mb * k * elem, 1)
    sb = max(1, hp["sb_kib"] * 1024 // block_bytes)
    if sb >= q.m_blocks:
        return 0
    de = min(max(1, dt), q.threads)
    source = m * k * elem
    slabs = int(float(de) * q.nr * k * wei_elem)
    weight_share = int(float(n) * k * wei_elem / ceil_div(q.threads, max(1, dt)))
    return sb if source + slabs > l3_share or 2 * (weight_share + sb * block_bytes) <= domain_bytes else 0


def shape(c: PlanCtx, q: Plan, narrow: bool) -> None:
    """native_bf16_shape: the traversal rule and the superblocks of a slice above decode rows."""
    p, uarch, hp = c.p, c.uarch, c.hp
    m, n, k = p.m, p.plan_n, p.k
    # A BF16 call above decode rows, of no more columns than rows, whose source an L3 domain
    # does not keep (a quarter of one at K up to 1024, two at any K) or whose few column tiles
    # leave each worker of a slice a column of many rows (N up to 2048, M from 4096): walking
    # the columns of each row block reads each source row once.  Only a slice of several row
    # blocks and column tiles reads the traversal.
    # A K above TRAVERSAL_MAX_K keeps m_inner: there walking the columns of each row block is not
    # faster for every N.
    source_bytes = m * k * c.esz
    domain_l3 = uarch.l3_bytes
    if (hp["bf16_traversal"] != 0 and hp["traversal"] == "m_inner" and m > hp["decode_m"]
            and q.col_groups == 0 and q.unit_tiles == 0 and not narrow
            and q.m_blocks > 1 and q.n_tiles > 1 and n <= m and k <= TRAVERSAL_MAX_K and domain_l3 > 0
            and ((k <= 1024 and 4 * source_bytes >= domain_l3) or source_bytes >= 2 * domain_l3
                 or (n <= 2048 and m >= 4096))):
        q.traversal = "n_inner"
    # A BF16 slice from VOCAB_MIN_M rows whose output rows are not whole cache lines apart (a padded
    # N), on a team of several threads inside one wide L3 domain, which the blocks schedule of the
    # vocabulary projections over several domains does not take, walks the columns of each row block:
    # the line two column tiles share is then written by one worker within one row block.
    if (c.any_team and hp["bf16_traversal"] != 0 and hp["traversal"] == "m_inner" and m >= VOCAB_MIN_M
            and out_rows_not_whole_lines(p)
            and q.col_groups == 0 and q.unit_tiles == 0 and not narrow
            and q.m_blocks > 1 and q.n_tiles > 1 and k <= TRAVERSAL_MAX_K
            and c.machine.wide_domain and domain_l3 > 0 and q.threads > 1
            and ceil_div(q.threads, max(1, c.dt)) == 1):
        q.traversal = "n_inner"
    # A BF16 slice that walks the columns of each row block reads the block's source rows again for every
    # column tile: on a wide L3 domain, a one-pass block whose source rows exceed the panel, PANEL_L2_PCT
    # percent of L2 shared by the threads of one L2 (plan_l2_caches), takes the most rows of whole calls that
    # fit it.  Row groups and the blocks schedule do not walk by the traversal and keep their rows.
    panel = uarch.l2_bytes * PANEL_L2_PCT // 100 * plan_l2_caches(q, c.machine, p.threads, hp) // max(1, q.threads)
    if (c.any_team and hp["bf16_traversal"] != 0 and q.traversal == "n_inner" and c.machine.wide_domain
            and q.col_groups == 0 and q.unit_tiles == 0 and not narrow
            and hp["mb"] == 0 and q.kc >= k and q.mr > 0 and q.mb * k * c.esz > panel):
        rows = panel // (k * c.esz) // q.mr * q.mr
        if rows >= q.mr:
            q.mb = rows
            q.m_blocks = ceil_div(m, q.mb)
            q.threads = max(1, min(c.threads, q.tiles // max(1, hp["min_tiles_per_thread"])))
    # A BF16 slice above decode rows that walks the rows of each column tile takes its row blocks in
    # superblocks (superblock_blocks).
    q.sb_blocks = (superblock_blocks(q, m, n, k, c.esz, c.wei_esz, c.dt, domain_l3 * hp["l3_pct"] // 100, domain_l3,
                                     hp)
                   if (hp["bf16_superblock"] != 0 and q.traversal == "m_inner" and m > hp["decode_m"]
                       and q.col_groups == 0 and q.unit_tiles == 0) else 0)


def refine(c: PlanCtx, q: Plan) -> Optional[Plan]:
    """native_bf16_refine: fewer than two 32-column tiles per L3 domain in the slice: the widest BF16 tile
    of whole slabs that is fewer than the domains, whose plan at that width gives the busiest worker at most
    min_gain_pct percent more work, replaces the plan; it may take the blocks schedule.  The domains are those
    of the planned team.  None: q stays."""
    p, uarch, hp, schema = c.p, c.uarch, c.hp, c.schema
    m, n = p.m, p.plan_n
    team_domains = ceil_div(q.threads, max(1, c.dt))
    if (hp["bf16_narrow_n"] != 0 and hp["nr"] == 0 and m >= hp["bf16_narrow_n_min_m"]
            and q.nr == MAX_TILE_COLS and q.col_groups == 0 and q.unit_tiles == 0
            and q.n_tiles < 2 * team_domains):
        work = busiest_work(q, m, c.bytes)
        most = work + work * min(max(hp["min_gain_pct"], 0), 100) // 100
        nr = MAX_SLAB_TILE_COLS
        while nr > q.nr:
            if n % nr == 0 and n // nr < team_domains and slab_tile_width("bf16", nr, p.pack_nr):
                w = rules_plan(p, uarch, dict(hp, nr=nr), schema)
                if busiest_work(w, m, c.bytes) <= most and validate_plan(w, p, schema) is None:
                    return w
            nr //= 2
    return None


def model_plan(c: PlanCtx, q: Plan) -> Plan:
    """native_bf16_model_plan: the core's (rows_model_plan) with the K bound of the short M blocks; with fewer
    column tiles than threads, the rows per call of the short-rows rule."""
    p, uarch, hp, schema = c.p, c.uarch, c.hp, c.schema
    # Fewer column tiles than threads, which the model leaves to the rules: above decode rows, on a wide L3
    # domain, a BF16 plan takes SHORT_ROWS_CALL_ROWS rows per call unless the busiest worker of its grid has
    # more work than that of the rules' plan; a plan of K passes, or of K up to SHORT_ROWS_MAX_K, keeps its
    # rows.
    route = c.route
    if (route.cls == "rows" and route.priced and q.nr >= MAX_TILE_COLS and q.mr >= 1
            and q.n_tiles < q.threads):
        if (c.any_team and hp["mr"] == 0 and SHORT_ROWS_CALL_ROWS < hp["tall_rows"] and q.mr > SHORT_ROWS_CALL_ROWS
                and p.m > hp["decode_m"] and p.k > SHORT_ROWS_MAX_K and q.kc >= p.k and c.machine.wide_domain):
            s = rules_plan(p, uarch, dict(hp, tall_rows=SHORT_ROWS_CALL_ROWS), schema)
            if validate_plan(s, p, schema) is None and busiest_work(s, p.m, 0) <= busiest_work(q, p.m, 0):
                return s
        return q
    return rows_model_plan(c, q, RowsModel(block_k_bound=True))


# The values the search tries for the keys.  The narrow-N rule takes calls from these Ms: 1 turns it on at
# every M.
SEARCH_VALUES: Dict[str, Any] = {
    "bf16_narrow_n": [0, 1], "bf16_traversal": [0, 1], "bf16_superblock": [0, 1], "sb_kib": [2048, 4096, 16384, 65536],
    "bf16_narrow_n_min_m": [1],
}

CASE_KEYS = {"rule": ((10, "bf16_narrow_n", ["0", "1"]), (11, "bf16_narrow_n_min_m", ["1", "64", "1024", "4096"]),
                      (15, "bf16_superblock", ["0", "1"]), (16, "sb_kib", ["1", "256", "2048", "16384", "65536"]))}

# The plan-line fields its hooks write besides the core's (LOG_PLAN_FIELDS).
LOG_FIELDS = ()

PLANS = {"bf16": FamilyPlan(tall_cols=32, row_groups_any_team=True, alias_rows=True, domain_groups_by_rules=True,
                            k_passes=k_passes,
                            schedule_terms=schedule_terms, schedule=schedule, shape=shape, refine=refine,
                            model_plan=model_plan, plan_line_pass=rows_plan_line_pass,
                            rows_reasons=RowsReasons("no BF16 kernel for every row count 1 .. {mr} at nr {nr}",
                                                     "kc={kc} is below K and not an even number of at least 2"))}
