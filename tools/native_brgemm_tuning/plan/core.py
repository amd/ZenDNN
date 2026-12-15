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
"""The planner's built-in plan, plan validation and plan identity: the core.

heuristic_plan() is the library's heuristic_plan (native_planner.cpp) line for
line, integer arithmetic as in C++: rules_plan() runs the core's steps in the
library's order (the tile grid, the rules behind makespan, l1_pass,
traffic_groups, bf16_alias and blocks, the L3 rules only with an L3, the K
passes of the rows routes, the schedule, the tile fields every plan carries)
and calls the family of the plan's kernels at the library's hook points: its
row of FAMILY (kNativeFamilyPlans), whose members are the functions of the
family modules (families/bf16.py, f32.py, f16.py, int8.py, int4.py; a member
left None takes the core's step).  A module's hook, a member of its row, is
the library's function without native_ and the family (bf16.k_passes is
native_bf16_k_passes; the F16 module's hooks of its F16_PH row keep the row's
kind, f16_ph_tile_cols); its other functions keep the family, as the
library's do (int8.int8_col_width is native_int8_col_width,
int8.int8_plan_line_head native_int8_plan_line_head).  Then with
cost_model the family's model_plan (the core's rows_model_plan by default)
chooses among the rules' variants priced by the cost package, then the fields
of an M = 1 call on the GEMV kernels and its threads and blocks per kernel
call (gemv_plan, as native_gemv_threads and native_gemv_call_blocks give them
for the units of its columns).  validate_plan() is validate_native_plan, its
family's checks at their place, and resolve() applies one override the way
native_planner_t does with a single source: the merged plan when it is legal,
else the built-in plan.  The built-in plan is heuristic_plan with every key at
the schema's default (builtin_params); a rule whose switch the schema lacks
is one its build does not have.  The kernel registry comes from the schema.
The keys are those of the core's table (KEYS) and of the family modules'
(their KEYS); BUILTIN_PARAMS holds them at the defaults of
fixtures/schema_dump.json.  The tuner uses them to drop illegal candidates
before a pod sees them and to merge candidates that resolve to the same plan;
every job also reads the plan the library logged and records any difference
(compare_with_log).
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, replace
from math import gcd
from typing import Any, Callable, Dict, FrozenSet, List, NamedTuple, Optional, Tuple

from .. import cost as cm
from ..cost import ceil_div
from ..problems import FORMATS, LAYOUT_PACK_NR, Problem
from ..schema import FIXTURE, GGML_FAMILIES, KERNEL_KINDS, fixture_tables, load_schema, route_scheme

# The keys of the core's table, which the rules of every family read, in the schema's order.
KEYS = ("nr", "mr", "mb", "nb", "kc", "col_groups", "schedule", "traversal", "unit_tiles", "threads_cap",
        "min_tiles_per_thread", "row_unit", "tile_rows", "tall_rows", "block_rows", "min_tile_cols", "row_split",
        "min_pass_k", "bf16_l2_pct", "kc_split", "l3_pct", "domain_threads", "copy_block", "bf16_copy_par_min",
        "makespan", "min_gain_pct", "idle_pct", "decode_m", "l1_pass", "l1_pct", "l1_pass_max_mb",
        "traffic_groups", "bf16_alias", "bf16_alias_mr", "blocks", "bf16_blocks_min_m", "cost_model",
        "cm_gain_pct", "cm_short_rows", "cm_fma_pipes", "cm_fma_lat", "cm_call_cycles", "cm_tall_pct",
        "cm_l2_bytes", "cm_l3_cycles", "cm_mem_cycles", "cm_prefetch_kib", "cm_overlap_pct", "cm_reuse_pct",
        "cm_stream_cycles", "cm_sync_tiles", "cm_group_slab_pct", "cm_group_l3_pct", "cm_group_skew_pct",
        "cm_group_rows_pct", "cm_drift_kib", "cm_pass_kib", "cm_pass_calls", "cm_block_kib", "cm_block_k",
        "gemv", "gemv_blocks", "gemv_one_thread_pct")
# Those whose built-in value a rule or the hardware decides (an auto value in the schema); a pin at 0
# (-1 for col_groups) is auto.
AUTO = ("nr", "mr", "mb", "nb", "kc", "col_groups", "unit_tiles", "threads_cap", "domain_threads", "gemv_blocks",
        "row_unit", "cm_fma_pipes", "cm_tall_pct", "cm_mem_cycles", "cm_stream_cycles", "l1_pct")
# The switches of the core's rules: at 0 a switch leaves its rule out.
SWITCHES = ("makespan", "l1_pass", "traffic_groups", "bf16_alias", "blocks", "cost_model")
# Keys whose rule a build without them does not have: their value that leaves it out.
RULE_OFF = {"cm_block_k": 0}
# row_unit has no auto value in the planner: a unit other than this one is a pin.
BUILTIN_ROW_UNIT = 12
# Column tiles per unit of the blocks schedule without a pin.
BLOCKS_TILES = 1
# Rows per call of the tallest kernels (kNativeMaxCallRows).
MAX_CALL_ROWS = 12
# The widest tile a kernel computes: a wider pack takes tiles of this width (kNativeMaxCallCols).
MAX_TILE_COLS = 32
# The K steps each kind's kernels accumulate in a block before they add it at full precision (the families' k_block
# of fixtures/schema_dump.json: F16_PH's, in f16 then f32), 0 for kernels that do not.
K_BLOCKS = {f["name"]: f.get("k_block", 0) for f in fixture_tables()["families"]}
# Source rows this many bytes apart share an L1 set.
ALIAS_BYTES = 4096
# Row splits per tile width the makespan rule weighs.
MAX_SPLITS = 6
# Words of K (the weight's K values a word) an L1 pass of the single row block of more than l1_pass_max_mb rows
# takes at least (short_tall_pass).
TALL_PASS_WORDS = 192
# Percents of L1 of the L1 pass by the rule (l1_pct -1) in a decode block (decode_pass_block): a weight
# whose share of each L2 cache of the plan's threads (plan_l2_caches) fits that L2 (INT8) or an eighth of it
# (BF16: the column tiles of the busiest L2), of a tile whose B slab over all of K exceeds L1; a BF16 weight
# that does not fit those L2 caches, in a block of more than STREAM_PASS_CALLS calls of the tallest kernels,
# where the L3 domain is not wide (Machine.wide_domain).  Every other block of the L1 pass takes
# L1_SHARE_PCT.
L1_FIT_PCT = 75
L1_STREAM_PCT = 150
L1_SHARE_PCT = 100
STREAM_PASS_CALLS = 4
# The cores of the machine's L3 domain (cost.domain_cores, whatever domain_threads sets) above which the
# rules take the domain as wide (kNativeWideDomainCores): a decode block's L1 pass takes L1_STREAM_PCT, an
# INT8 single row block of more than l1_pass_max_mb rows K passes by the weight's fit, and an INT8 plan at
# int8_blocks_min_m -1 the blocks schedule from its fewest rows, only where it is not.
WIDE_DOMAIN_CORES = 16
# Percent more output elements, and bytes read, the busiest workers of a route the cost model does not price may
# take under the rules' row groups of any team than under the groups that divide the team (kNativeUnpricedGroupsPct,
# rules_plan).
UNPRICED_GROUPS_PCT = 2
INT64_MAX = (1 << 63) - 1
# The keys of an M = 1 call on the GEMV kernels, which no other call reads.
GEMV_KEYS = ("gemv", "gemv_blocks", "gemv_one_thread_pct")
# Blocks of 32 columns one GEMV kernel call reads at most: the float routes', and the INT8 and
# INT4 routes', whose exact sums take more accumulators per block.
GEMV_MAX_BLOCKS = 4
GEMV_MAX_INT_BLOCKS = 2


def sets_gemv_keys(text: str) -> bool:
    """The settings "key=value,..." set a key of the GEMV kernels (GEMV_KEYS)."""
    return any(t.partition("=")[0].strip().lower() in GEMV_KEYS for t in text.split(","))


def mirrored(name: str) -> bool:
    """A key heuristic_plan reads: one of the core's table or of a family module's.  A key of the
    schema it does not read (one of a newer build) has plans the tuner cannot vouch for."""
    return name in BUILTIN_PARAMS


def builtin_params(schema: Any) -> Dict[str, Any]:
    """heuristic_params_t{} of the schema's build: each key at the schema's default
    or auto value (BUILTIN_PARAMS for a key the schema lacks)."""
    hp = dict(BUILTIN_PARAMS)
    for k in schema.keys:
        v = k.default if k.default is not None else k.auto
        if v is not None:
            hp[k.name] = v
    # A rule whose switch or bound the schema lacks is one the build does not have.
    for s in RULE_SWITCHES:
        if s not in schema.key_map:
            hp[s] = 0
    for s, off in RULE_OFF_VALUES.items():
        if s not in schema.key_map:
            hp[s] = off
    return hp


def single_block_passes(schema: Any) -> bool:
    """Whether the schema's build gives the single row block of more than l1_pass_max_mb rows, up to decode_m,
    K passes by the weight's fit (l1_pass_rows), a rule no key of its own switches: a build whose l1_pct has an
    auto value does, one whose l1_pct has none keeps all of K there."""
    spec = schema.key_map.get("l1_pct")
    return spec is not None and spec.auto is not None


def params_from_config(config: Dict[str, Any], schema: Any) -> Dict[str, Any]:
    """apply_native_config(heuristic_params_t{}, config) of the schema's build."""
    hp = builtin_params(schema)
    for k, v in config.items():
        if k not in hp:
            raise KeyError("unknown config key %r" % (k,))
        hp[k] = v
    return hp


@dataclass
class Plan:
    """native_plan_t without provenance."""

    nr: int = 0
    mr: int = 0
    mb: int = 0
    m_blocks: int = 0
    n_tiles: int = 0
    kc: int = 0
    # The kernels of the tiles: bf16, int8, int4, f32, f16 or f16_ph.
    kind: str = "bf16"
    threads: int = 1
    col_groups: int = 0
    # > 0: the blocks schedule (col_groups 0), units of a row block by unit_tiles
    # column tiles dealt per L3 domain of domain_threads workers.
    unit_tiles: int = 0
    domain_threads: int = 1
    row_unit: int = 12
    traversal: str = "m_inner"
    # > 0: an m_inner slice walks its row blocks in superblocks of this many (bf16_superblock).
    sb_blocks: int = 0
    scratch_floats: int = 0
    # The INT8 tile's fields (native_int8_plan_t), which every plan carries: a float plan's are
    # unread.  paired_wider: the tiles pair a gated call's halves at a width above the plan's
    # (paired_plan): the plan's INT8 K pass is one call's.
    paired_wider: bool = False
    int8_rows_nv1: int = 12
    int8_rows_nv2: int = 12
    int8_cw_mask: int = 3
    # > 0: the calls of a plain per-channel tile of 64 columns or more take 64 columns, two pack blocks under
    # one broadcast of each source quad, and at most this many rows (int8_wide_min_m).
    int8_wide_rows: int = 0
    # The per-channel tiles of an s8 source read it as the call rewrites it, each byte s8 + 128 (int8_u8_src).
    int8_src_u8: bool = False
    int8_pass_budget: int = 0
    int8_pass_quads: int = 0
    int8_direct_store: bool = True
    int8_bias_in_dequant: bool = True
    int8_scheme: str = "per_channel"
    # Where the call quantizes a bf16 / f32 source per token (int8_dq_fuse): "separate", a pass before the tile
    # region; "worker", each worker of the region all of it; "shared", every thread of the region a share of the
    # rows before a barrier.  Permission: the call needs a source its region can quantize.
    int8_dq: str = "separate"
    copy_block: int = 64
    copy_par_min: int = 0
    # An M = 1 call: on the GEMV kernels of its route, the blocks of their kernel call (the pin,
    # at most the route's; 0: the rule), and the percent of L2 the layout of a call on the
    # calling thread takes at most (0 for any other M).
    gemv: bool = False
    gemv_blocks: int = 0
    gemv_one_thread_pct: int = 0
    # The engine of the kernels of kind (its family's engine) and an accel plan's grid of
    # accumulators per kernel call, rows by columns; 0 for a vec plan.
    engine: str = "vec"
    tile_mt: int = 0
    tile_nt: int = 0
    # Not native_plan_t's: whether the call runs on the calling thread (native_one_thread) and on
    # the GEMV kernels its threads and blocks per kernel call (native_gemv_threads,
    # native_gemv_call_blocks over the units of its columns), 0 on the tiles.
    one_thread: bool = False
    gemv_threads: int = 0
    gemv_call_blocks: int = 0

    @property
    def tiles(self) -> int:
        return self.m_blocks * self.n_tiles

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class Grid(NamedTuple):
    """A tile grid of the makespan rule."""

    nr: int
    mr: int
    mb: int
    m_blocks: int
    n_tiles: int


def grid_of(q: Plan) -> Grid:
    return Grid(q.nr, q.mr, q.mb, q.m_blocks, q.n_tiles)


class Rules(NamedTuple):
    """native_rule_switches_t: the core's rules a parameter set turns on (a family reads its own switches)."""

    makespan: bool
    l1_pass: bool
    traffic: bool
    alias: bool
    blocks: bool


def rule_switches(hp: Dict[str, Any]) -> Rules:
    """The core's rules hp turns on: each one whose switch is not 0."""
    return Rules(*(hp[s] != 0 for s in SWITCHES[:5]))


class Machine(NamedTuple):
    """native_machine_t: the machine conditions the rules read, from the machine model only: whether an L3
    domain (cost.domain_cores) holds more than WIDE_DOMAIN_CORES cores, the physical cores
    (plan_l2_caches), and the flags of the machine model (Uarch.flags, of the CPU's identity or the model's
    items; none for a machine of a dump without them), which the rules of the types that declare them read."""

    wide_domain: bool
    physical_cores: int
    flags: FrozenSet[str] = frozenset()

    def has(self, flag: str) -> bool:
        """native_has_flag of native_machine_t::flags."""
        return flag in self.flags


def machine(uarch: Any) -> Machine:
    return Machine(cm.domain_cores(uarch) > WIDE_DOMAIN_CORES, uarch.physical_cores,
                   frozenset(getattr(uarch, "flags", ())))


def team_fills_domains(threads: int, dt: int) -> bool:
    """native_team_fills_domains: a team of threads threads, dt to a domain, fills every L3 domain it spans."""
    return threads % dt == 0


def team_domain_threads(threads: int, uarch: Any) -> int:
    """native_team_domain_threads: the threads of an L3 domain a team of more threads than the physical cores it
    runs on (its threads share cores) takes, the domain's cores times its threads a core rounded up; 0 for another
    team or unknown cores."""
    cores = uarch.physical_cores
    if cores <= 0 or threads <= cores:
        return 0
    return ceil_div(threads * cm.domain_cores(uarch), cores)


class ScheduleTerms(NamedTuple):
    """native_schedule_terms_t: what the automatic schedule takes from a family before its L3 rules: a
    weight the slice keeps (BF16's small weight), the rows from which the blocks schedule replaces the
    schedule, and the plans it replaces: those whose B slab over all of K exceeds the bf16_l2_pct share of L2
    (slab_over_l2), or the slice (slice: the INT8 tile's)."""

    small_weight: bool = False
    blocks_min_m: int = 0
    blocks_when: str = "slab_over_l2"


class AutoSchedule(NamedTuple):
    """native_auto_schedule_t: what the core's automatic schedule derived, for the family's schedule rules: the
    L3 share, the team's L3 domains and the workers of each (de), the source bytes of a domain's share of the
    rows and the B slab over all of K, and the family's schedule terms."""

    l3_share: int
    domains: int
    de: int
    share_bytes: int
    slab_bytes: int
    terms: ScheduleTerms


class RowsReasons(NamedTuple):
    """native_rows_reasons_t: why validate_plan turns away a plan of a family of rows calls, as format strings of
    the plan's mr, nr and kc: no kernel of the family for every row count 1 .. mr at nr (no_kernel), a K pass below
    K of other than whole K steps of the kernels (kc), and of other than whole blocks for a family whose kernels
    accumulate blocks (k_block; None for another)."""

    no_kernel: str
    kc: str
    k_block: Optional[str] = None


class FamilyPlan(NamedTuple):
    """native_family_plan_t: what a family of kernels adds to the core's planning steps (a row of FAMILY);
    a member left None takes the core's step.  tall_cols: calls of tall_rows from this width (0: tile_rows
    at every width); row_groups_any_team: row groups of any team in a build whose schema does not state them per
    family (BF16's, in a build with them: any_team_build; a schema that states them rules, any_team_family);
    alias_rows: source rows K apart alias in L1 (the
    bf16_alias rule); domain_groups_by_rules: the family's schedule rules weigh the row groups of an L3
    domain's threads they give any team, whose column tiles a group may split unevenly, and its idle rule
    takes only groups that divide the team, the column tiles and the domain (else the domain's groups divide
    the column tiles and the idle rule takes any count up to those).  The tuner's own members signature and
    features give the family's part of a plan's
    signature (effective_signature) and of its features (plan_features); rows_reasons, a family of rows calls'
    reasons of validate_plan."""

    tall_cols: int
    row_groups_any_team: bool
    alias_rows: bool
    domain_groups_by_rules: bool = False
    tile_cols: Optional[Callable[..., int]] = None
    narrow_tiles: Optional[Callable[..., Optional[Dict[str, Any]]]] = None
    k_passes: Optional[Callable[..., None]] = None
    schedule_terms: Optional[Callable[..., ScheduleTerms]] = None
    schedule: Optional[Callable[..., bool]] = None
    shape: Optional[Callable[..., None]] = None
    fields: Optional[Callable[..., None]] = None
    refine: Optional[Callable[..., Optional[Plan]]] = None
    tile_plan: Optional[Callable[..., Plan]] = None
    model_plan: Optional[Callable[..., Plan]] = None
    validate: Optional[Callable[..., Optional[str]]] = None
    gemv_kernels: Optional[Callable[[Any], bool]] = None
    tile_terms: Optional[Callable[..., Any]] = None
    plan_line_pass: Optional[Callable[..., None]] = None
    plan_line_tile: Optional[Callable[..., None]] = None
    signature: Optional[Callable[..., List[Any]]] = None
    features: Optional[Callable[..., Dict[str, float]]] = None
    rows_reasons: Optional[RowsReasons] = None


def family_plan(kind: str) -> FamilyPlan:
    """native_family_plan: the row of FAMILY of a kernel kind."""
    return FAMILY[kind]


def problem_family_plan(p: Problem, kind: str) -> FamilyPlan:
    """native_family_plan of a problem: the row of the family that plans p on the kernels of kind, its GGML
    format's family (Problem.family), else kind's."""
    return FAMILY[p.family] if p.family not in p.families else FAMILY[kind]


class PlanCtx(NamedTuple):
    """native_plan_ctx_t: the inputs of one plan of the rules, built once by plan_ctx: the problem, the
    machine model, the parameters and the schema of the build, the machine conditions, the route of the
    problem, its family's kernels (kind) and its row of FAMILY, whether the route takes the INT8 tile, the
    bytes of a source and of a weight element, the threads under threads_cap, the core's rules, the units
    of a source row in the makespan's bytes (up to decode_m rows, else 0: multiply-adds), the threads of
    an L3 domain, the family's row groups of any team in a build with them, and whether the build gives the
    single row block its K passes by the weight's fit."""

    p: Problem
    uarch: Any
    hp: Dict[str, Any]
    schema: Any
    machine: Machine
    route: Any
    kind: str
    fam: FamilyPlan
    int8: bool
    esz: int
    wei_esz: float
    threads: int
    on: Rules
    bytes: int
    dt: int
    any_team: bool
    single_block: bool


def plan_ctx(p: Problem, uarch: Any, hp: Dict[str, Any], schema: Any) -> PlanCtx:
    """native_plan_ctx.  The float routes take the rules of BF16 with their own element size, but not the BF16
    tiles of several slabs."""
    route = schema.route(p)
    fam = problem_family_plan(p, route.family)
    return PlanCtx(p, uarch, hp, schema, machine(uarch), route, route.family, fam, route.cls != "rows", p.esz,
                   p.wei_esz, min(p.threads, hp["threads_cap"]) if hp["threads_cap"] > 0 else p.threads,
                   rule_switches(hp), p.row_byte_units if p.m <= hp["decode_m"] else 0,
                   cm.domain_threads(uarch, hp), any_team_family(route.family, schema),
                   single_block_passes(schema))


def call_rows(hp: Dict[str, Any], nr: int, tall_cols: int) -> int:
    """native_call_rows: rows per call: the pin, else tall_rows for a tile of tall_cols columns or more (a family
    of tall_cols 0 never), else tile_rows."""
    if hp["mr"] > 0:
        return hp["mr"]
    return hp["tall_rows"] if tall_cols > 0 and nr >= tall_cols else hp["tile_rows"]


def retained_threads(tiles: int, threads: int, min_tiles_per_thread: int) -> int:
    """native_retained_threads: the threads of a team of at most threads that a plan of tiles tiles keeps: every
    kept thread has at least min_tiles_per_thread tiles, and one thread stays."""
    return max(1, min(threads, tiles // max(1, min_tiles_per_thread)))


def slab_tile_width(kind: str, nr: int, pack_nr: int) -> bool:
    """A tile of 64 or 128 columns of several slabs of kind's kernels (native_slab_cols):
    32-column slabs, each inside one pack block (the kernel reads a slab with the block's
    stride), of whole pack blocks or of one block; F16_PH slabs of 64 columns, each two pack
    blocks of 32 as the F16_PH tile of 64."""
    slab = cm.SLAB_COLS.get(kind, 32)
    if nr not in (64, cm.MAX_SLAB_TILE_COLS) or nr <= slab:
        return False
    if slab > MAX_TILE_COLS:
        return pack_nr == MAX_TILE_COLS
    return pack_nr > 0 and pack_nr % slab == 0 and (nr % pack_nr == 0 or pack_nr % nr == 0)


def pack_tile_cols(c: PlanCtx) -> int:
    """native_pack_tile_cols: the pack width, at most MAX_TILE_COLS: the widest tile of a plan without a pinned
    nr of a family without tile_cols."""
    return min(c.p.pack_nr, MAX_TILE_COLS)


def widest_tile(c: PlanCtx) -> int:
    """native_widest_tile: the widest tile without a pinned nr: the family's (tile_cols), else
    pack_tile_cols."""
    if c.fam.tile_cols is not None:
        return c.fam.tile_cols(c)
    return pack_tile_cols(c)


def gain_bound(work: int, gain_pct: int) -> int:
    """What a candidate's work must stay below to replace a grid of this work:
    keep percent of it, rounded up, with keep = 100 - gain_pct."""
    keep = 100 - min(max(gain_pct, 0), 100)
    return work // 100 * keep + (work % 100 * keep + 99) // 100


def tile_work(nr: int, rows: int, nbytes: int) -> int:
    """A tile's work per element of K: with bytes its bytes (B slab and A rows, a row of A
    nbytes units to a column of B), else its multiply-adds."""
    return nr + rows * nbytes if nbytes else nr * rows


def slice_makespan(g: Grid, m: int, workers: int, nbytes: int, bound: int = INT64_MAX,
                   traversal: str = "m_inner") -> int:
    """The work of the busiest worker when workers threads take the tiles of g
    in slices of the order of traversal (m_inner: the row blocks of each column
    tile; n_inner: the column tiles of each row block, the last n_tiles tiles
    the last row block's); past bound only whether it stays below bound counts."""
    tiles = g.m_blocks * g.n_tiles
    if tiles <= 0:
        return 0
    full = tile_work(g.nr, g.mb, nbytes)
    per, extra = tiles // workers, tiles % workers
    most = per + (1 if extra > 0 else 0)
    last = m - (g.m_blocks - 1) * g.mb
    if last >= g.mb:
        return most * full
    mm = g.m_blocks
    lighter = full - tile_work(g.nr, last, nbytes)
    if traversal == "n_inner":
        first_last = tiles - g.n_tiles
        busiest = err = t0 = 0
        for _ in range(workers):
            err += extra
            longer = err >= workers
            if longer:
                err -= workers
            t1 = t0 + per + (1 if longer else 0)
            lasts = max(0, t1 - max(t0, first_last))
            busiest = max(busiest, (t1 - t0) * full - lasts * lighter)
            if busiest >= bound:
                return bound
            t0 = t1
        return busiest
    if most * full - (most + mm - 1) // mm * lighter >= bound:
        return bound
    q0, r0, q1, r1 = per // mm, per % mm, (per + 1) // mm, (per + 1) % mm
    busiest = err = phase = 0
    for _ in range(workers):
        err += extra
        longer = err >= workers
        if longer:
            err -= workers
        phase += r1 if longer else r0
        lasts = q1 if longer else q0
        if phase >= mm:
            phase -= mm
            lasts += 1
        busiest = max(busiest, (per + 1 if longer else per) * full - lasts * lighter)
    return busiest


def makespan_grid(c: PlanCtx, threads: int, base: Grid, order: str = "m_inner") -> Grid:
    """native_makespan_grid: the grid of the makespan rule, from base, the grid of the narrowing and
    the row split.  Per tile width, the pinned nr, else the widest tile down by
    halves to the width of base: the M block before the row split and, with the
    row split, the most row blocks that take each further round of the team.  A
    candidate replaces base only below min_gain_pct percent less than base's
    busiest worker's work; the earlier candidate wins a tie."""
    p, hp, schema = c.p, c.hp, c.schema
    m, n = p.m, p.plan_n
    nbytes = c.bytes
    workers = max(1, threads)
    if base.n_tiles <= 0 or base.m_blocks <= 0:
        return base
    best = base
    best_work = gain_bound(slice_makespan(base, m, workers, nbytes, INT64_MAX, order), hp["min_gain_pct"])
    kind = c.kind
    widest = hp["nr"] if hp["nr"] > 0 else widest_tile(c)
    if widest <= 0:
        return base
    tiles = n // widest
    least = tiles * (widest + m * nbytes) if nbytes else tiles * widest * m
    if (least + workers - 1) // workers >= best_work:
        return base
    nr = widest
    while True:
        n_tiles = n // nr if nr > 0 else 0
        mr = call_rows(hp, nr, c.fam.tall_cols)
        # A BF16, FP32 or F16 width counts only with kernels for its rows per call.
        served = c.int8 or schema.covers(kind, mr, nr)
        mb0 = max(1, min(m, hp["mb"] if hp["mb"] > 0 else hp["block_rows"]))
        mbs = [mb0]
        if hp["mb"] == 0 and hp["row_split"] and n_tiles > 0 and mr > 0 and mb0 > mr:
            blocks = ceil_div(m, mb0)
            prev = mb0
            splits = i = 0
            while i < 4 * MAX_SPLITS and splits < MAX_SPLITS and prev > mr and blocks < m:
                rounds = ((blocks + 1) * n_tiles + workers - 1) // workers
                blocks = min(m, rounds * workers // n_tiles)
                mb = max(mr, ceil_div(ceil_div(m, blocks), mr) * mr)
                if mb < prev:
                    mbs.append(mb)
                    prev = mb
                    splits += 1
                i += 1
        for mb in mbs:
            g = Grid(nr, mr, mb, ceil_div(m, mb), n_tiles)
            if not served or g.n_tiles <= 0 or g.m_blocks <= 0:
                continue
            # A pinned col_groups must still be legal: at most the team and the column tiles, and outside
            # the row groups of any team (BF16's, in a build with them) dividing both.
            if hp["col_groups"] > 0:
                team = retained_threads(g.m_blocks * g.n_tiles, workers, hp["min_tiles_per_thread"])
                if (hp["col_groups"] > min(team, g.n_tiles) if c.any_team
                        else g.n_tiles % hp["col_groups"] or team % hp["col_groups"]):
                    continue
            work = slice_makespan(g, m, workers, nbytes, best_work, order)
            if work < best_work:
                best, best_work = g, work
        if hp["nr"] > 0 or nr <= hp["min_tile_cols"] or nr <= base.nr:
            break
        nr //= 2
    return best


def grid_work(q: Plan, m: int, nbytes: int) -> int:
    """The work of all tiles of the plan's grid, per element of K."""
    last = m - (q.m_blocks - 1) * q.mb
    return q.n_tiles * ((q.m_blocks - 1) * tile_work(q.nr, q.mb, nbytes) + tile_work(q.nr, last, nbytes))


def row_group_work(q: Plan, g: int, row_units: int, m: int, nbytes: int) -> int:
    """The work of the busiest worker of row groups of g workers, the last of those left: its group's
    column tiles over the most rows a group of its size takes, rows in proportion to the group's
    workers, split evenly over them (whole column tiles where they divide, else an even share and one
    more row block)."""
    unit = max(1, q.row_unit)
    last = q.threads - (q.threads - 1) // g * g
    work = 0
    for size in (g, last):
        units = (row_units * size + q.threads - 1) // q.threads
        rows = min(m, units * unit)
        col = tile_work(q.nr, rows, nbytes)
        work = max(work, q.n_tiles // size * col if q.n_tiles % size == 0
                   else (q.n_tiles * col + size - 1) // size + tile_work(q.nr, min(rows, q.mb), nbytes))
    return work


def idle_col_groups(q: Plan, m: int, dt: int, nbytes: int, bound: int, any_team: bool) -> int:
    """The row groups whose busiest worker has less work than bound, the most
    column groups on a tie: col_groups, or 0 when none.  Column groups of a
    family of row groups of any team (any_team) are at most the column
    tiles, the team and the L3 domain, the last group taking the threads
    left; others divide all three."""
    top = min(q.n_tiles, q.threads, dt) if any_team else gcd(gcd(q.n_tiles, q.threads), dt)
    unit = max(1, q.row_unit)
    row_units = (m + unit - 1) // unit
    best, best_work = 0, bound
    for g in range(top, 0, -1):
        if not any_team and top % g:
            continue
        work = row_group_work(q, g, row_units, m, nbytes)
        if work < best_work:
            best, best_work = g, work
    return best


def busiest_work(q: Plan, m: int, nbytes: int) -> int:
    """The work of the plan's busiest worker, per element of K: its slice in the plan's
    traversal, or the column tiles of its row group over the most rows a group takes."""
    g = q.col_groups
    if g <= 0:
        return slice_makespan(grid_of(q), m, max(1, q.threads), nbytes, INT64_MAX, q.traversal)
    unit = max(1, q.row_unit)
    return row_group_work(q, g, (m + unit - 1) // unit, m, nbytes)


def any_team_build(schema: Any) -> bool:
    """Whether the schema's build has BF16 row groups of any team and the rules that came with them (the BF16
    module's ANY_TEAM_KEY)."""
    return bf16_family.ANY_TEAM_KEY in schema.key_map


def any_team_family(kind: str, schema: Any) -> bool:
    """native_row_groups_any_shape: whether the row groups of kind's kernels take any team and column count in
    the schema's build: as its family states it (schema Family.row_groups_any_team); a dump without that field
    is of a build where only the families of FamilyPlan.row_groups_any_team (BF16's) do, with its rules
    (any_team_build)."""
    family = schema.families.get(kind)
    stated = family.row_groups_any_team if family is not None else None
    if stated is not None:
        return stated
    return FAMILY.get(kind, NO_FAMILY).row_groups_any_team and any_team_build(schema)


def domain_col_groups(q: Plan, dt: int, any_team: bool, uneven_cols: bool) -> int:
    """native_domain_col_groups: for a family of row groups of any team (PlanCtx.any_team), row groups of an L3
    domain's threads of the team, or the largest divisor of them within the column tiles (with uneven_cols) or
    dividing the column tiles, so that no group spans two domains; the last group takes the threads left.  Other
    plans take the groups that divide the team, the column tiles and the domain."""
    if not any_team:
        return gcd(gcd(q.n_tiles, q.threads), dt)
    de = min(max(1, dt), max(1, q.threads))
    g = max(1, min(de, q.n_tiles))
    while de % g or (not uneven_cols and q.n_tiles % g):
        g -= 1
    return g


def traffic_col_groups(q: Plan, m: int, n: int, k: int, elem: int, wei_elem: float, dt: int,
                       l3_share: int, any_team: bool, uneven_cols: bool) -> int:
    """col_groups of the traffic rule, or 0 for the slice: when the source and
    the B slabs of a domain's threads exceed the domain's share of L3, the
    schedule whose L3 domains read fewer source and weight bytes from memory.
    Row groups of domain_col_groups.  Floating point in the library's order of
    operations."""
    workers = q.threads
    de = min(dt, workers)
    g = domain_col_groups(q, dt, any_team, uneven_cols)
    if q.m_blocks <= 1 or workers <= 1 or g < 1:
        return 0
    esz = float(elem)
    a = float(m) * k * esz
    b = float(n) * k * wei_elem
    slabs = float(de) * q.nr * k * wei_elem
    share = float(l3_share)
    if a + slabs <= share:
        return 0
    tiles = q.m_blocks * q.n_tiles
    sweeps = float(tiles) / workers / q.m_blocks
    # Distinct row blocks the slices of the first domain start at; past 64
    # threads per domain, as many as there can be.
    starts = min(de, q.m_blocks)
    if de <= 64:
        starts = len({tiles * w // workers % q.m_blocks for w in range(de)})
    slice_bytes = a * sweeps * starts + b * de / workers
    rows = a * de / workers
    rg_a = rows if rows + slabs <= share else rows * float(ceil_div(q.n_tiles, g))
    return g if rg_a + b * de / g < slice_bytes else 0


def _domain_traffic(q: Plan, g: int, w0: int, w1: int, m: int, k: int, elem: int, wei_elem: float,
                    l3_share: int) -> float:
    """The bytes L3 domain threads w0 .. w1 read under the plan's grid in row groups of g threads (0: the slice),
    as groups_traffic_holds weighs them.  Floating point in the library's order of operations."""
    workers = q.threads
    share = float(l3_share)
    slab = float(q.nr) * k * wei_elem
    slabs = float(w1 - w0) * slab
    n = q.n_tiles
    if g <= 0:
        mbs = q.m_blocks
        tiles = mbs * n
        t0, t1 = tiles * w0 // workers, tiles * w1 // workers
        cols = (t1 - 1) // mbs - t0 // mbs + 1 if t1 > t0 else 0
        a = float(m) * k * elem
        if a + slabs <= share:
            return a + float(cols) * slab
        sweeps = float(tiles) / workers / mbs
        starts = min(w1 - w0, mbs)
        if w1 - w0 <= 64:
            starts = len({tiles * w // workers % mbs for w in range(w0, w1)})
        return a * sweeps * float(starts) + float(cols) * slab
    unit = max(1, q.row_unit)
    row_units = (m + unit - 1) // unit

    def row_at(w: int) -> int:
        return min(m, row_units * w // workers * unit)

    def part_cols(g0: int, size: int, i0: int, i1: int) -> Tuple[int, int]:
        # The columns of threads i0 .. i1 of the group of g0 .. g0 + size, as the partition splits the group's
        # tiles (its row blocks of each column tile, column by column).
        blocks = (row_at(g0 + size) - row_at(g0) + q.mb - 1) // q.mb
        units = blocks * n
        u0, u1 = units * i0 // size, units * i1 // size
        return (u0 // blocks, (u1 - 1) // blocks + 1) if u1 > u0 else (0, 0)

    j0, j1 = w0 // g, (w1 - 1) // g
    rows = swept = 0
    for j in range(j0, j1 + 1):
        r = row_at(min(workers, (j + 1) * g)) - row_at(j * g)
        rows += r
        swept += r * ceil_div(q.n_tiles, min(g, workers - j * g))
    s0, s1 = min(g, workers - j0 * g), min(g, workers - j1 * g)
    if (j1 - j0 >= 2 or (w0 == j0 * g and (j1 > j0 or w1 == j0 * g + s0))
            or (j1 > j0 and w1 == j1 * g + s1)):
        cols = n
    elif j0 == j1:
        c0, c1 = part_cols(j0 * g, s0, w0 - j0 * g, w1 - j0 * g)
        cols = c1 - c0
    else:
        a0, a1 = part_cols(j0 * g, s0, w0 - j0 * g, s0)
        b0, b1 = part_cols(j1 * g, s1, 0, w1 - j1 * g)
        cols = min(n, (a1 - a0) + (b1 - b0))
    src = float(rows) * k * elem
    return (src if src + slabs <= share else float(swept) * k * elem) + float(cols) * slab


def groups_traffic_holds(q: Plan, g: int, ref: int, m: int, k: int, elem: int, wei_elem: float, dt: int,
                         l3_share: int) -> bool:
    """native_groups_traffic_holds: whether row groups of g threads of the plan's team (the last taking the
    threads left) read, in every L3 domain of dt threads, at most the bytes the plan's grid reads there in row
    groups of ref threads (0: in slices of the m_inner order).  A domain reads the weight columns its threads
    take once, and the source: in row groups, its groups' rows, once where they and its threads' B slabs fit
    l3_share, else each group's once per column tile of one of its threads (of the last group, of fewer threads,
    more); in the slice, all rows, once where they and the slabs fit, else once per sweep and per distinct row
    block the slices of its threads start at."""
    workers = q.threads
    if g == ref or workers <= 1 or q.n_tiles < 1 or q.m_blocks < 1:
        return True
    de = max(1, dt)
    for w0 in range(0, workers, de):
        w1 = min(workers, w0 + de)
        if (_domain_traffic(q, g, w0, w1, m, k, elem, wei_elem, l3_share)
                > _domain_traffic(q, ref, w0, w1, m, k, elem, wei_elem, l3_share)):
            return False
    return True


def _traffic_bounded_groups(c: PlanCtx, q: Plan, any_groups: int, divides: int, l3_share: int) -> int:
    """traffic_bounded_groups: the row groups any_groups of a rule of row groups of any team where they read, in
    every L3 domain, at most the bytes of the groups divides the rule gives of groups that divide the team, the
    column tiles and the domain (groups_traffic_holds); else divides."""
    return (any_groups if groups_traffic_holds(q, any_groups, divides, c.p.m, c.p.k, c.esz, c.wei_esz, c.dt,
                                               l3_share)
            else divides)


def plan_l2_caches(q: Plan, mach: Machine, team: int, hp: Dict[str, Any]) -> int:
    """plan_l2_caches: the L2 caches the workers of the plan q use, one a physical core they run on: the first
    q.threads threads of a team of team threads, on the cores of the team's places where hp has them
    (cm.places_threads_cores), else on the cores the team runs on as cm.team_threads_cores gives them."""
    places = hp.get("place_cores") or ()
    if places:
        return cm.places_threads_cores(q.threads, team, places)
    return cm.team_threads_cores(q.threads, team, mach.physical_cores)


def _place_table(uarch: Any) -> Tuple[int, ...]:
    """Uarch.place_cores where it is the table of regular places (native_place_cores: no two share a CPU or a
    physical core and each holds the same number of cores, so the first n hold n times the cores of one), the only
    table the library gives; else none."""
    places = tuple(getattr(uarch, "place_cores", ()) or ())
    return places if places and places[0] > 0 and all(c == (i + 1) * places[0] for i, c in enumerate(places)) else ()


def team_uarch(uarch: Any, threads: int) -> Any:
    """native_team_uarch: uarch with the topology a team of threads threads runs on, where uarch is a campaign's
    machine whose schema dump read its CPU set (Uarch.cpuset_cpus): where the set holds the team, the cores of
    the first places of the team (the table of regular places of Uarch.place_cores, _place_table; all of them on
    more threads than places), else the set's, and the set's L3 domain; else the machine's cores and domain.  A
    machine of no set read (the cases of the plan check, a dump without one) as it is."""
    cpus = getattr(uarch, "cpuset_cpus", 0) or 0
    if cpus <= 0:
        return uarch
    u = copy.copy(uarch)
    if threads <= cpus:
        places = _place_table(uarch)
        u.physical_cores = (places[min(max(1, threads), len(places)) - 1] if places
                            else uarch.cpuset_cores or uarch.machine_cores)
        u.l3_domain_cores = uarch.set_domain
    else:
        u.physical_cores, u.l3_domain_cores = uarch.machine_cores, uarch.machine_domain
    return u


def team_place_cores(uarch: Any, threads: int) -> Tuple[int, ...]:
    """native_hw_place_cores: the cores of the places of the team (Uarch.place_cores, from the schema dump, where it
    is the table of regular places: _place_table) where the CPU set of the dumping process holds threads threads
    (Uarch.cpuset_cpus), else none.  The library's process planner gives a plan them
    (heuristic_params_t::place_cores); plan_dump gives none, nor does any case of the plan check."""
    places = _place_table(uarch)
    return places if places and 0 < threads <= (getattr(uarch, "cpuset_cpus", 0) or 0) else ()


def l1_pass_rows(q: Plan, hp: Dict[str, Any], rows: int, mb: int, single_block: bool = True) -> bool:
    """l1_pass_rows: a tile of 2 * rows .. l1_pass_max_mb rows, or the single row block of a plan of at
    most decode_m rows (on a build of single_block_passes), takes the L1 pass."""
    return rows > 0 and 2 * rows <= mb and (mb <= hp["l1_pass_max_mb"]
                                            or (single_block and q.m_blocks == 1 and mb <= hp["decode_m"]))


def fit_pass_k(p: Problem, uarch: Any, team: int, dt: int, mb: int, esz: int, slab_cols: int) -> int:
    """fit_pass_k: K steps of one K pass of the single row block of mb rows by the weight's fit, or 0
    for a pass of the l1_pct share of L1 (a weight that fits three quarters of an L3 domain, or no L3);
    within the L3 of the team's domains, mb source rows in a quarter of L2, above, a B slab of
    slab_cols columns in an eighth of L2."""
    domain = uarch.l3_bytes
    bits = FORMATS[p.dtype]["elem_bits"]
    weight_bits = p.plan_n * p.k * bits
    if domain <= 0 or weight_bits <= 6 * domain:
        return 0
    if weight_bits <= 8 * domain * ceil_div(team, max(1, dt)):
        return uarch.l2_bytes // 4 // (mb * esz)
    return uarch.l2_bytes // (slab_cols * bits)


def short_tall_pass(p: Problem, q: Plan, hp: Dict[str, Any], fit: int, l1: int, equal: int) -> bool:
    """short_tall_pass: the L1 pass of l1 K steps (fit_pass_k gave 0) of the single row block of more than
    l1_pass_max_mb rows, or the equal passes of equal K steps it would take, are below TALL_PASS_WORDS words: the
    block keeps all of K."""
    return (fit == 0 and q.mb > hp["l1_pass_max_mb"]
            and min(l1, equal) < TALL_PASS_WORDS * FORMATS[p.dtype]["k_per_word"])


def decode_pass_block(p: Problem, q: Plan, hp: Dict[str, Any]) -> bool:
    """decode_pass_block: the single row block of at most l1_pass_max_mb rows and of more than two calls of
    the tallest kernels, of a weight of several K values a word (BF16 pairs, INT8 quads), at l1_pct -1."""
    return (hp["l1_pct"] <= 0 and q.m_blocks == 1 and 2 * MAX_CALL_ROWS < q.mb <= hp["l1_pass_max_mb"]
            and FORMATS[p.dtype]["k_per_word"] > 1)


# The forms of the rule at l1_pct -1 of an L1 pass (native_l1_rule_t).
L1_RULES = ("rows_stream", "int8_fit")


def l1_pass_pct(c: PlanCtx, q: Plan, slab_cols: int, rule: str) -> int:
    """native_l1_pass_pct: the l1_pct share of the L1 pass of q's tile (a B slab of slab_cols columns), or by the
    rule at -1 in its form (L1_RULES, native_l1_rule_t): "rows_stream", the passes of the families of rows calls,
    with the share of a weight that streams past the L2 caches of the plan's threads; "int8_fit", the INT8
    pass, whose weight that fits them takes L1_FIT_PCT however the column tiles spread."""
    assert rule in L1_RULES, rule
    stream, slab_fits_any_l2 = rule == "rows_stream", rule == "int8_fit"
    p, uarch, hp = c.p, c.uarch, c.hp
    if hp["l1_pct"] > 0:
        return hp["l1_pct"]
    if not decode_pass_block(p, q, hp):
        return L1_SHARE_PCT
    bits = FORMATS[p.dtype]["elem_bits"]
    weight_bits = p.plan_n * p.k * bits
    l2_caches = max(1, plan_l2_caches(q, c.machine, p.threads, hp))
    if weight_bits > 8 * uarch.l2_bytes * l2_caches:
        streams = stream and q.mb > STREAM_PASS_CALLS * MAX_CALL_ROWS and not c.machine.wide_domain
        return L1_STREAM_PCT if streams else L1_SHARE_PCT
    slab_bits = slab_cols * p.k * bits
    slab_over_l1 = slab_bits > 8 * uarch.l1d_bytes
    cache_bits = ceil_div(q.n_tiles, l2_caches) * slab_bits
    fits = slab_fits_any_l2 or 8 * cache_bits <= 8 * uarch.l2_bytes
    return L1_FIT_PCT if slab_over_l1 and fits else L1_SHARE_PCT


class RowsPasses(NamedTuple):
    """native_rows_passes_t: the L1 pass of rows_k_passes as a family sets it: the rows of the plans that take
    it (l1_max_m), a pass the block takes whatever l1_pass, those rows and its rows (l1_always), and the share
    of L1 of the pass where l1_pct is at its rule (l1_pct; 0: l1_pass_pct)."""

    l1_max_m: int = INT64_MAX
    l1_always: bool = False
    l1_pct: int = 0


def rows_k_passes(c: PlanCtx, q: Plan, o: RowsPasses) -> None:
    """native_rows_k_passes: the K passes of a tile of the rows routes of several calls: K steps of the
    bf16_l2_pct share of L2 (kc_split equal: equal passes), and the L1 pass of a plan of up to o.l1_max_m rows.
    A taller single row block's passes follow the weight's fit (fit_pass_k)."""
    p, uarch, hp = c.p, c.uarch, c.hp
    k = p.k
    kc = uarch.l2_bytes * hp["bf16_l2_pct"] // 100 // (q.nr * c.esz)
    if kc < k:
        q.kc = max(max(2, hp["min_pass_k"]), kc & ~1)
    if hp["kc_split"] == "equal" and q.kc < k:
        q.kc = (ceil_div(k, ceil_div(k, q.kc)) + 1) & ~1
    if o.l1_always or (c.on.l1_pass and p.m <= o.l1_max_m and l1_pass_rows(q, hp, q.mr, q.mb, c.single_block)):
        fit = fit_pass_k(p, uarch, q.threads, c.dt, q.mb, c.esz, q.nr) if q.mb > hp["l1_pass_max_mb"] else 0
        pct = o.l1_pct if o.l1_pct > 0 and hp["l1_pct"] <= 0 else l1_pass_pct(c, q, q.nr, "rows_stream")
        l1 = fit if fit > 0 else uarch.l1d_bytes * pct // 100 // ((q.nr + q.mr) * c.esz)
        k_pass = max(max(2, hp["min_pass_k"]), min(kc, l1)) & ~1
        if k_pass < k:
            equal = (ceil_div(k, ceil_div(k, k_pass)) + 1) & ~1
            if not short_tall_pass(p, q, hp, fit, l1, equal):
                q.kc = equal


def schedule_terms(c: PlanCtx, q: Plan) -> ScheduleTerms:
    """The core's schedule terms: no small weight, the blocks schedule from bf16_blocks_min_m rows for a plan
    whose B slab over all of K exceeds the bf16_l2_pct share of L2."""
    return ScheduleTerms(False, c.hp["bf16_blocks_min_m"], "slab_over_l2")


def take_blocks(c: PlanCtx, q: Plan, unit_tiles: int = 0) -> None:
    """native_take_blocks: the blocks schedule: units of nb columns (in tiles, at least one), else of the
    config's unit_tiles tiles, else of a rule's unit_tiles above 0, else BLOCKS_TILES, at most the column
    tiles, dealt per L3 domain of domain_threads workers.  Non-INT8 K passes keep the accumulators of every
    tile of a unit in the worker's scratch: at most the tiles whose accumulators fit the bf16_l2_pct share of
    L2 that sizes the K pass, and at least one."""
    hp = c.hp
    q.col_groups = 0
    q.sb_blocks = 0
    if hp["nb"] > 0:
        tiles = max(1, hp["nb"] // max(1, q.nr))
    else:
        tiles = hp["unit_tiles"] if hp["unit_tiles"] > 0 else unit_tiles if unit_tiles > 0 else BLOCKS_TILES
    q.unit_tiles = min(max(1, q.n_tiles), tiles)
    if not c.int8 and q.kc < c.p.k and q.unit_tiles > 1:
        share = c.uarch.l2_bytes * hp["bf16_l2_pct"] // 100
        q.unit_tiles = max(1, min(q.unit_tiles, share // max(1, q.mb * q.nr * 4)))
    q.domain_threads = max(1, c.dt)


def narrow_blocks(c: PlanCtx, q: Plan, s: AutoSchedule) -> bool:
    """native_narrow_blocks: a non-INT8 slice of 32-column tiles with at most two column tiles per domain takes
    the blocks schedule under the bounds of the blocks rule, from bf16_blocks_min_m rows, unless a family's
    wider tiles replace the plan (BF16's refine); a small weight keeps the slice unless the config names the
    blocks' units (unit_tiles or nb)."""
    hp = c.hp
    return (c.on.blocks and not c.int8 and (not s.terms.small_weight or hp["unit_tiles"] > 0 or hp["nb"] > 0)
            and s.domains > 1
            and c.p.m >= hp["bf16_blocks_min_m"]
            and q.unit_tiles == 0 and q.col_groups == 0 and q.nr == MAX_TILE_COLS
            and q.n_tiles <= 2 * s.domains and s.share_bytes <= s.l3_share)


def rules_plan(p: Problem, uarch: Any, hp: Dict[str, Any], schema: Any) -> Plan:
    """native_rules_plan(p, uarch, params): the plan of the rules, its makespan rule weighing slices in the
    traversal key's order; a slice the family's shape walks in the other order (BF16's n_inner) takes the grid
    weighed in that order where that grid keeps it such a slice and gives its busiest worker, in that order,
    min_gain_pct percent less work.  On a route the cost model does not price, with the column groups and the
    schedule automatic, the rules' row groups of any team stand only against the plan of the groups that divide
    the team, the column tiles and the domain of the same schedule, or, neither of the blocks schedule, of a
    busiest workers (partition_load: the output elements, and the bytes of the source rows and weight columns
    read) at most UNPRICED_GROUPS_PCT percent lighter; else the plan takes those groups.  A family whose
    tile_cols decides by an automatic rule may take it back for the plan that results (narrow_tiles: the
    parameters to plan the call again with, or None): the call is then planned again with them."""
    if uarch.plan_domain is None:
        raise ValueError("the L3 domain is unknown: pass it (e.g. --uarch family_l3_cores=8)")
    q = _rules_plan_with_teams(p, uarch, hp, schema)
    fam = problem_family_plan(p, q.kind)
    if fam.narrow_tiles is None:
        return q
    narrow = fam.narrow_tiles(plan_ctx(p, uarch, hp, schema), q)
    return q if narrow is None else _rules_plan_with_teams(p, uarch, narrow, schema)


def _rules_plan_with_teams(p: Problem, uarch: Any, hp: Dict[str, Any], schema: Any) -> Plan:
    """native_rules_plan_of: the rules' plan before a family takes back the tiles of its automatic rule."""
    c = plan_ctx(p, uarch, hp, schema)
    q = _rules_plan_of(c)
    if c.route.priced or not c.any_team or hp["col_groups"] >= 0 or hp["schedule"] != "auto":
        return q
    r = _rules_plan_of(c._replace(any_team=False))
    return q if _any_team_groups_hold(c, q, r) else r


def partition_load(q: Plan, m: int, any_shape: bool, src_bytes: float, wei_bytes: float) -> Tuple[int, float]:
    """native_partition_load: (the most output elements of a worker, the most bytes a worker reads per element of
    K: src_bytes a source row of its tiles and wei_bytes a weight column of its column tiles) of q as the partition
    deals its tiles to min(threads, tiles) workers, their slices in the plan's traversal or its row groups (of any
    team with any_shape, the partition's row groups of q's kernels); (-1, -1) for the blocks schedule or
    superblocks."""
    tiles = q.m_blocks * q.n_tiles
    if (q.unit_tiles > 0 or tiles <= 0 or q.mb < 1
            or (q.traversal == "m_inner" and 0 < q.sb_blocks < q.m_blocks)):
        return -1, -1.0
    workers = max(1, min(q.threads, tiles))
    g = q.col_groups
    groups = (0 < g <= workers and workers == q.threads and q.n_tiles >= g
              and (any_shape or (workers % g == 0 and q.n_tiles % g == 0)))
    load = [0, 0.0]

    def take(count: int, lasts: int, last: int, blocks: int, cols: int) -> None:
        load[0] = max(load[0], (count - lasts) * q.mb + lasts * last)
        rows = (blocks - 1) * q.mb + last if lasts > 0 else blocks * q.mb
        load[1] = max(load[1], float(rows) * src_bytes + float(cols) * q.nr * wei_bytes)

    if not groups:
        mbs, n = q.m_blocks, q.n_tiles
        last = m - (q.m_blocks - 1) * q.mb
        for w in range(workers):
            t0, t1 = tiles * w // workers, tiles * (w + 1) // workers
            if t1 <= t0:
                continue
            if q.traversal == "n_inner":
                take(t1 - t0, max(0, t1 - max(t0, tiles - n)), last, (t1 - 1) // n - t0 // n + 1, min(n, t1 - t0))
            else:
                take(t1 - t0, t1 // mbs - t0 // mbs, last, min(mbs, t1 - t0), (t1 - 1) // mbs - t0 // mbs + 1)
        return load[0] * q.nr, load[1]
    unit = max(1, q.row_unit)
    row_units = (m + unit - 1) // unit

    def row_at(w: int) -> int:
        return min(m, row_units * w // workers * unit)

    for g0 in range(0, workers, g):
        size = min(g, workers - g0)
        rows = row_at(g0 + size) - row_at(g0)
        if rows <= 0:
            continue
        blocks = (rows + q.mb - 1) // q.mb
        last = rows - (blocks - 1) * q.mb
        n = blocks * q.n_tiles
        for w in range(g0, g0 + size):
            u0, u1 = n * (w - g0) // size, n * (w - g0 + 1) // size
            if u1 <= u0:
                continue
            take(u1 - u0, u1 // blocks - u0 // blocks, last, min(blocks, u1 - u0),
                 (u1 - 1) // blocks - u0 // blocks + 1)
    return load[0] * q.nr, load[1]


def _any_team_groups_hold(c: PlanCtx, q: Plan, r: Plan) -> bool:
    """any_team_groups_hold: q, of the rules' row groups of any team, stands against r, of the dividing groups:
    the same schedule, or, neither of the blocks schedule, busiest workers of at most UNPRICED_GROUPS_PCT percent
    more output elements and bytes read."""
    if q.col_groups == r.col_groups and q.unit_tiles == r.unit_tiles:
        return True
    (aw, ar), (bw, br) = (partition_load(x, c.p.m, True, c.esz, c.wei_esz) for x in (q, r))
    return (aw >= 0 and bw >= 0 and aw * 100 <= bw * (100 + UNPRICED_GROUPS_PCT)
            and ar * 100 <= br * (100 + UNPRICED_GROUPS_PCT))


def _rules_plan_of(c: PlanCtx) -> Plan:
    """rules_plan (native_planner.cpp): the plan of the rules for the problem of c."""
    p, hp = c.p, c.hp
    fam = c.fam
    q, narrow = _shaped_plan(c, hp["traversal"])
    walk = q.traversal
    if c.on.makespan and walk != hp["traversal"] and _walks_slice_in(q, walk):
        t, t_narrow = _shaped_plan(c, walk)
        if (_walks_slice_in(t, walk)
                and _slice_work(c, t, walk) < gain_bound(_slice_work(c, q, walk), hp["min_gain_pct"])):
            q, narrow = t, t_narrow
    q.scratch_floats = scratch_floats(q, p)
    int8_plan_defaults(c, q)
    q.copy_block = hp["copy_block"]
    q.copy_par_min = hp["bf16_copy_par_min"]
    if fam.fields is not None:
        fam.fields(c, q)
    if fam.refine is not None:
        w = fam.refine(c, q)
        if w is not None:
            return w
    if narrow:
        take_blocks(c, q)
        q.scratch_floats = scratch_floats(q, p)
    return q


def _walks_slice_in(q: Plan, order: str) -> bool:
    return q.traversal == order and q.col_groups == 0 and q.unit_tiles == 0


def _slice_work(c: PlanCtx, q: Plan, order: str) -> int:
    """slice_work: the busiest worker's work in the makespan rule's units when the team takes the tiles of q's
    grid in slices of the order."""
    return slice_makespan(grid_of(q), c.p.m, max(1, c.threads), c.bytes, INT64_MAX, order)


def _shaped_plan(c: PlanCtx, order: str) -> Tuple[Plan, bool]:
    """shaped_plan(c, order): the plan of the rules up to the family's shape, whose makespan rule weighs the
    slices of its grids, and the idle of the slice, in the traversal order, and whether the narrowing gives
    it the blocks schedule after the family's refine."""
    p, uarch, hp, schema = c.p, c.uarch, c.hp, c.schema
    fam = c.fam
    # The tiles of a weight of N not a multiple of its blocks run on its padded width.
    m, n, k = p.m, p.plan_n, p.k
    esz, wei_esz = c.esz, c.wei_esz
    threads = c.threads
    on = c.on
    nbytes = c.bytes
    q = Plan()
    q.kind = c.kind
    q.nr = hp["nr"] if hp["nr"] > 0 else widest_tile(c)
    q.mb = max(1, min(m, hp["mb"] if hp["mb"] > 0 else hp["block_rows"]))

    def count() -> int:
        q.m_blocks = ceil_div(m, q.mb)
        q.n_tiles = n // q.nr if q.nr > 0 else 0
        return q.tiles

    if hp["nr"] > 0:
        count()
    else:
        # A pinned BF16, FP32 or F16 mr stops at the narrowest width with its kernels.
        while (count() < threads and q.m_blocks == 1 and q.nr > hp["min_tile_cols"]
               and (hp["mr"] == 0 or c.int8 or schema.covers(c.kind, hp["mr"], q.nr // 2))):
            q.nr //= 2
    q.mr = call_rows(hp, q.nr, fam.tall_cols)
    if (hp["mb"] == 0 and hp["row_split"] and count() < threads and q.n_tiles > 0 and q.mr > 0
            and q.mb > q.mr):
        blocks = ceil_div(threads, q.n_tiles)
        q.mb = max(q.mr, ceil_div(ceil_div(m, blocks), q.mr) * q.mr)
        count()
    if on.makespan:
        g = makespan_grid(c, threads, grid_of(q), order)
        q.nr, q.mr, q.mb = g.nr, g.mr, g.mb
        count()
    # Source rows a multiple of 4 KiB apart map the rows of one call to one L1
    # set: a tile of several calls takes fewer rows per call, in a family whose
    # source rows alias.  The widened rows of an f16 source the F16 kernels read
    # are never a multiple of 4 KiB apart.
    if (fam.alias_rows and on.alias and hp["mr"] == 0 and k % (ALIAS_BYTES // esz) == 0
            and m > hp["decode_m"] and q.nr >= 32 and q.mb > hp["bf16_alias_mr"]):
        q.mr = min(q.mr, hp["bf16_alias_mr"])
    q.threads = retained_threads(q.tiles, threads, hp["min_tiles_per_thread"])

    dt = c.dt
    q.kc = k
    if hp["kc"] > 0:
        q.kc = min(hp["kc"], k)
    elif not c.int8 and q.nr > 0 and q.mb > q.mr:
        if fam.k_passes is not None:
            fam.k_passes(c, q)
        else:
            rows_k_passes(c, q, RowsPasses())
    # Kernels that accumulate blocks of K steps from the start of each call's K (F16_PH's, K_BLOCKS): K passes of
    # whole blocks keep every block at the same K whatever the plan.
    k_block = K_BLOCKS.get(q.kind, 0)
    if k_block > 0 and q.kc < k:
        q.kc = max(k_block, q.kc // k_block * k_block)

    q.row_unit = hp["row_unit"]

    narrow = False
    if hp["col_groups"] >= 0:
        q.col_groups = hp["col_groups"]
    elif hp["schedule"] == "row_groups":
        q.col_groups = domain_col_groups(q, dt, c.any_team, fam.domain_groups_by_rules)
    elif hp["schedule"] == "blocks":
        take_blocks(c, q)
    elif hp["schedule"] == "auto":
        l3_share = uarch.l3_bytes * hp["l3_pct"] // 100
        if on.makespan and q.n_tiles > 0:
            work = slice_makespan(grid_of(q), m, q.threads, nbytes, INT64_MAX, order)
            team = float(threads) * float(work)
            used = float(grid_work(q, m, nbytes))
            if work > 0 and 100.0 * (team - used) > hp["idle_pct"] * team:
                bound = gain_bound(work, hp["min_gain_pct"])
                divides = idle_col_groups(q, m, max(1, dt), nbytes, bound, False)
                q.col_groups = (_traffic_bounded_groups(
                    c, q, idle_col_groups(q, m, max(1, dt), nbytes, bound, True), divides, l3_share)
                    if c.any_team and not fam.domain_groups_by_rules else divides)
        # The L3 rules below need an L3 (l3_share above 0); a family's small weight keeps the slice.
        terms = (fam.schedule_terms or schedule_terms)(c, q)
        if q.col_groups == 0 and on.traffic:
            if dt > 1 and l3_share > 0 and not terms.small_weight:
                q.col_groups = traffic_col_groups(q, m, n, k, esz, wei_esz, dt, l3_share, c.any_team,
                                                  fam.domain_groups_by_rules)
                if c.any_team and not fam.domain_groups_by_rules:
                    q.col_groups = _traffic_bounded_groups(
                        c, q, q.col_groups,
                        traffic_col_groups(q, m, n, k, esz, wei_esz, dt, l3_share, False, False), l3_share)
        elif q.col_groups == 0:
            domain_bytes = m * k * esz + int(float(dt) * q.nr * k * wei_esz)
            if (q.m_blocks > 1 and q.n_tiles % q.threads != 0 and dt > 1 and l3_share > 0
                    and domain_bytes > l3_share):
                divides = domain_col_groups(q, dt, False, False)
                q.col_groups = (_traffic_bounded_groups(
                    c, q, domain_col_groups(q, dt, True, fam.domain_groups_by_rules), divides, l3_share)
                    if c.any_team else divides)
        # Each L3 domain's workers take the units of the domain's share of the row
        # blocks: where that share of the source fits the domain's L3 share, the
        # blocks schedule replaces, from the family's rows (terms.blocks_min_m), the
        # schedule of a plan whose B slab over all of K exceeds the bf16_l2_pct share
        # of L2, or the slice (the INT8 tile's terms).
        domains = ceil_div(q.threads, max(1, dt))
        de = min(max(1, dt), q.threads)
        share_bytes = (m * de + q.threads - 1) // q.threads * k * esz
        slab_bytes = int(float(q.nr) * k * wei_esz)
        if (on.blocks and domains > 1 and m >= terms.blocks_min_m
                and (q.col_groups == 0 if terms.blocks_when == "slice"
                     else slab_bytes * 100 > uarch.l2_bytes * hp["bf16_l2_pct"])
                and share_bytes <= l3_share):
            take_blocks(c, q)
        s = AutoSchedule(l3_share, domains, de, share_bytes, slab_bytes, terms)
        narrow = fam.schedule(c, q, s) if fam.schedule is not None else narrow_blocks(c, q, s)
    q.traversal = hp["traversal"]
    if fam.shape is not None:
        fam.shape(c, q, narrow)
    return q, narrow


def row_groups_split(m: int, unit: int, first: int, threads: int, hp: Dict[str, Any]) -> bool:
    """native_row_groups_split: whether two row groups of first and threads - first threads, of whole units of
    unit rows in proportion to their threads as the partition takes them, each take more than cm_short_rows
    rows, and the larger rows a thread at most cm_group_rows_pct percent of M / threads."""
    unit = max(1, unit)
    a, b = first, threads - first
    if a < 1 or b < 1:
        return False
    rows = min(m, ceil_div(m, unit) * a // threads * unit)
    rest = m - rows
    return (min(rows, rest) > hp["cm_short_rows"]
            and max(rows * threads * b, rest * threads * a) * 100 <= m * hp["cm_group_rows_pct"] * a * b)


def gain_bound_cycles(base: float, hp: Dict[str, Any]) -> float:
    return base * (100 - min(max(hp["cm_gain_pct"], 0), 100)) / 100.0


class RowsModel(NamedTuple):
    """native_rows_model_t: the variants rows_model_plan weighs, as a family sets them: with block_k_bound
    (BF16's), where one core streams slower than its share of the domain's link, the short M blocks of a plan
    whose team fills each L3 domain it spans take only a K above cm_block_k; without short_rows no variant
    takes cm_short_rows rows per call."""

    block_k_bound: bool = False
    short_rows: bool = True


def rows_model_plan(c: PlanCtx, q: Plan, o: RowsModel) -> Plan:
    """native_rows_model_plan: the cost model's plan for the rules' plan q of a priced route of the rows class:
    shorter rows per call, two row groups, a long K pass and short M blocks of a long weight stream, of the
    variants o names."""
    p, uarch, hp, schema = c.p, c.uarch, c.hp, c.schema
    route = c.route
    if route.cls != "rows" or not route.priced or q.nr < MAX_TILE_COLS or q.mr < 1 or q.n_tiles < q.threads:
        return q
    m, k = p.m, p.k
    wei_esz = schema.formats[p.dtype].elem_bits // 8
    short_rows = (o.short_rows and hp["mr"] == 0 and hp["cm_short_rows"] < hp["tall_rows"]
                  and q.mr > hp["cm_short_rows"] and q.mb > hp["cm_short_rows"]
                  and (q.m_blocks == 1 or cm.tall_pct(uarch, hp) > 0))
    # Two row groups of half an even team each where they divide the column tiles; of a family of row groups of
    # any team, of the larger and the smaller half of an odd team, where they read no more bytes in any L3 domain
    # than the slice.
    g = ceil_div(q.threads, 2)
    halves = (q.n_tiles % g == 0 if q.threads % 2 == 0
              else c.any_team and groups_traffic_holds(q, g, 0, m, k, c.esz, c.wei_esz, c.dt,
                                                       uarch.l3_bytes * hp["l3_pct"] // 100))
    split_rows = row_groups_split(m, q.row_unit, g, q.threads, hp)
    short_unit = hp["row_unit"] if hp["row_unit"] != BUILTIN_ROW_UNIT else hp["cm_short_rows"]
    split_short = short_rows and row_groups_split(m, short_unit, g, q.threads, hp)
    row_groups = (hp["col_groups"] < 0 and hp["schedule"] == "auto" and q.col_groups == 0
                  and q.unit_tiles == 0 and q.m_blocks == 1 and q.threads >= 2 and halves
                  and (split_rows or split_short) and cm.slice_skewed(q, hp)
                  and q.nr * k * wei_esz * 100 <= uarch.l2_bytes * hp["cm_group_slab_pct"]
                  and cm.groups_fit_l3(p, q, uarch, hp, schema))
    pass_k = (hp["cm_pass_kib"] * 1024 // (q.nr * wei_esz)) & ~1
    long_pass = (hp["kc"] == 0 and q.m_blocks == 1 and ceil_div(q.mb, q.mr) >= hp["cm_pass_calls"]
                 and pass_k >= 2 and pass_k > q.kc and pass_k < k)
    block_k = (o.block_k_bound and cm.core_streams(uarch, hp)
               and team_fills_domains(q.threads, cm.domain_threads(uarch, hp)))
    short_blocks = (hp["mb"] == 0 and hp["kc"] == 0 and q.m_blocks == 1 and m > 2 * q.mr
                    and hp["tile_rows"] < q.mr
                    and (m + q.nr) * k * wei_esz * 100 <= uarch.l2_bytes * hp["bf16_l2_pct"]
                    and (k > hp["cm_block_k"] or not block_k))
    if not short_rows and not row_groups and not long_pass and not short_blocks:
        return q
    base = cm.plan_cost(q, p, uarch, hp, schema).cycles
    if not base > 0:
        return q
    state = {"best": q, "bound": gain_bound_cycles(base, hp)}

    def consider(cand: Plan) -> bool:
        if validate_plan(cand, p, schema) is not None:
            return False
        cycles = cm.plan_cost(cand, p, uarch, hp, schema).cycles
        if not cycles < state["bound"]:
            return False
        state["best"] = cand
        state["bound"] = cycles
        return True

    if short_rows:
        consider(rules_plan(p, uarch, dict(hp, tall_rows=hp["cm_short_rows"]), schema))
    took_groups = False
    if row_groups:
        groups = dict(hp, col_groups=g)
        if split_rows:
            took_groups = consider(rules_plan(p, uarch, groups, schema))
        if split_short:
            groups = dict(groups, tall_rows=hp["cm_short_rows"], row_unit=short_unit)
            if consider(rules_plan(p, uarch, groups, schema)):
                took_groups = True
    best = state["best"]
    # The busiest worker's core and stream are those of full L3 domains where the block would keep a K pass
    # shorter than K (the long pass, or best's own passes), and those of the threads of its domain where best
    # streams all of K in one pass.
    drift = long_pass and cm.core_streams(uarch, hp)
    if (drift or short_blocks) and (not took_groups or split_rows):
        full = cm.plan_cost(best, p, uarch, hp, schema, True)
        cost = full if best.kc < k else cm.plan_cost(best, p, uarch, hp, schema)
        r = dict(hp)
        if best.unit_tiles > 0:
            r["schedule"] = "blocks"
            r["unit_tiles"] = best.unit_tiles
            r["nb"] = 0
        else:
            r["col_groups"] = best.col_groups
        if drift and full.core > full.stream and full.stream_kib > hp["cm_drift_kib"]:
            r["kc"] = pass_k
        elif (short_blocks and best.col_groups == 0 and best.unit_tiles == 0 and cost.core <= cost.stream
              and cost.stream_kib > hp["cm_block_kib"]):
            r["mb"] = hp["tile_rows"]
        else:
            return best
        s = rules_plan(p, uarch, r, schema)
        if validate_plan(s, p, schema) is None:
            return s
    return best


def heuristic_plan(p: Problem, uarch: Any, hp: Dict[str, Any], schema: Any) -> Plan:
    """heuristic_plan(p, uarch, params): the rules' plan and, with cost_model, the model's choice,
    then the fields of an M = 1 call (gemv_plan); a team of more threads than the physical cores
    plans as a domain_threads pin of team_domain_threads where none is set, and with or without one
    prices the memory terms of the cost model on the cores of a domain (shared_cores); a team bound to places
    of a machine whose CPU set holds it takes their cores (team_place_cores), as the library's process planner
    gives them; a campaign's machine whose dump read its CPU set takes the topology of the team first
    (team_uarch)."""
    uarch = team_uarch(uarch, p.threads)
    dt = team_domain_threads(p.threads, uarch)
    if dt > 0:
        hp = dict(hp, domain_threads=hp["domain_threads"] if hp["domain_threads"] > 0 else dt, shared_cores=True)
    places = team_place_cores(uarch, p.threads)
    if places:
        hp = dict(hp, place_cores=places)
    return gemv_plan(p, uarch, hp, schema, tile_plan(p, uarch, hp, schema))


def layout_bytes(p: Problem, schema: Any) -> int:
    """native_packed_bytes of p's weight: blocks of 32 columns of K groups of one word per column
    (k_per_word elements), then the column sums of a quantized format of other than group scales
    only (s8), rounded up to 64."""
    f = schema.formats[p.dtype]
    word = f.elem_bits * f.k_per_word // 8
    sums = 4 if f.quantized and not f.grouped else 0
    nbytes = (ceil_div(p.k, f.k_per_word) * word + sums) * LAYOUT_PACK_NR * ceil_div(p.n, LAYOUT_PACK_NR)
    return (nbytes + 63) // 64 * 64


def gemv_units(q: Plan, p: Problem) -> int:
    """gemv_units: the units of the call's columns a thread takes whole: blocks of 32 columns; for
    a gated call whose tiles pair its halves (paired_width), a gate block and its up block, or a
    run of 16 gate columns and its up run where the halves are not whole blocks."""
    if paired_width(q, p) == 0:
        return ceil_div(p.n, LAYOUT_PACK_NR)
    return p.n // (2 * LAYOUT_PACK_NR) if p.n // 2 % LAYOUT_PACK_NR == 0 else p.n // LAYOUT_PACK_NR


def gemv_unit_blocks(q: Plan, p: Problem) -> int:
    """The blocks of a unit of the call's columns (gemv_units): 2 for a gated call whose tiles pair
    its halves as whole blocks (a gate block and its up block), else 1."""
    return 2 if paired_width(q, p) and p.n // 2 % LAYOUT_PACK_NR == 0 else 1


def gemv_read_blocks(q: Plan, p: Problem) -> int:
    """The most blocks one GEMV kernel call of q reads: gemv_call_blocks, or a thread's units where
    they are fewer (its share takes one kernel call whatever more q allows)."""
    unit = gemv_unit_blocks(q, p)
    share = ceil_div(gemv_units(q, p), max(1, q.gemv_threads))
    return min(q.gemv_call_blocks // unit, share) * unit


def gemv_schedule(q: Plan, p: Problem) -> Tuple:
    """An M = 1 call's schedule: on the GEMV kernels their threads and the most blocks one of their
    calls reads (gemv_read_blocks), on the tiles whether they run on the calling thread."""
    return ("gemv", q.gemv_threads, gemv_read_blocks(q, p)) if q.gemv else ("tiles", q.one_thread)


def worker_threads(q: Plan) -> int:
    """The threads that take the call's work: an M = 1 call's on the GEMV kernels (gemv_threads) or
    on the calling thread (one), else the plan's."""
    if q.gemv:
        return q.gemv_threads
    return 1 if q.one_thread else q.threads


def one_thread(q: Plan, p: Problem, uarch: Any, schema: Any) -> bool:
    """native_one_thread: p's layout is at most gemv_one_thread_pct percent of L2 (0 but at M 1)."""
    return layout_bytes(p, schema) <= uarch.l2_bytes * q.gemv_one_thread_pct // 100


def gemv_threads(q: Plan, p: Problem, uarch: Any, schema: Any) -> int:
    """native_gemv_threads: one where the call runs on the calling thread, else the plan's team, at
    most one per unit of the call's columns."""
    if one_thread(q, p, uarch, schema):
        return 1
    return max(1, min(q.threads, gemv_units(q, p)))


def gemv_call_blocks(q: Plan, p: Problem, uarch: Any, schema: Any, threads: int) -> int:
    """native_gemv_call_blocks: the plan's gemv_blocks; else 2, or 4 for a float route where a
    thread's share of p's layout fits half of L2 (an INT8 or INT4 route 2, its most); in whole units
    of the call's columns, one at least (a call whose halves pair as whole blocks reads 2 for 1 or 3)."""
    blocks = q.gemv_blocks
    if blocks == 0 and schema.route(p).cls != "rows":
        blocks = GEMV_MAX_INT_BLOCKS
    if blocks == 0:
        nbytes = layout_bytes(p, schema)
        share = nbytes if threads <= 1 else nbytes // threads
        blocks = GEMV_MAX_BLOCKS if share <= uarch.l2_bytes // 2 else 2
    unit = gemv_unit_blocks(q, p)
    return max(1, blocks // unit) * unit


def gemv_plan(p: Problem, uarch: Any, hp: Dict[str, Any], schema: Any, q: Plan) -> Plan:
    """q with the fields of an M = 1 call (m1_fields): gemv_one_thread_pct, and on the GEMV kernels
    of its route unless gemv is off or the family has no GEMV kernels (gemv_kernels: a build with the
    F16_PH tile kernels has their GEMV kernels) the gemv_blocks pin at most the route's blocks; then
    whether the call runs on the calling thread and, on the GEMV kernels, its threads and blocks per
    kernel call."""
    if p.m != 1:
        return q
    q = replace(q, gemv_one_thread_pct=hp["gemv_one_thread_pct"])
    q.one_thread = one_thread(q, p, uarch, schema)
    fam = problem_family_plan(p, q.kind) if q.kind in FAMILY else None
    if not hp["gemv"] or (fam is not None and fam.gemv_kernels is not None and not fam.gemv_kernels(schema)):
        return q
    q.gemv = True
    q.gemv_blocks = min(hp["gemv_blocks"], GEMV_MAX_BLOCKS if schema.route(p).cls == "rows" else GEMV_MAX_INT_BLOCKS)
    q.gemv_threads = gemv_threads(q, p, uarch, schema)
    q.gemv_call_blocks = gemv_call_blocks(q, p, uarch, schema, q.gemv_threads)
    return q


def cost_model_plan(c: PlanCtx, q: Plan) -> Plan:
    """native_cost_model_plan: with cost_model, the cost model's choice for the rules' plan q: its family's
    model_plan, else the core's rows_model_plan; q at cost_model 0."""
    if c.hp["cost_model"] == 0:
        return q
    if c.fam.model_plan is not None:
        return c.fam.model_plan(c, q)
    return rows_model_plan(c, q, RowsModel())


def tile_plan(p: Problem, uarch: Any, hp: Dict[str, Any], schema: Any) -> Plan:
    """The rules' plan and its family's plan for it: the family's tile_plan, else cost_model_plan."""
    q = rules_plan(p, uarch, hp, schema)
    if hp["cost_model"] == 0 and problem_family_plan(p, q.kind).tile_plan is None:
        return q
    c = plan_ctx(p, uarch, hp, schema)
    if c.fam.tile_plan is not None:
        return c.fam.tile_plan(c, q)
    return cost_model_plan(c, q)


def has_accel_families(schema: Any) -> bool:
    """kNativeHasAccelFamilies: a family of the dump's tables runs on the accel engine."""
    return any(f.engine != "vec" for f in schema.families.values())


def accel_plan_misfit(q: Plan, p: Problem, schema: Any) -> Optional[str]:
    """native_accel_plan_misfit: None when accel plan q fits problem p on the accel engine of the dump's
    machine (hw.accel) with its registry's kernels, else the rule it breaks: kernels of its route on its
    grid (the route of its family that computes the problem's route, whose kernels serve that route's
    scheme: the routes of a family register their grids apart); the rows and columns of that grid (mr of
    tile_mt accumulators of tile_rows rows, nr of tile_nt accumulators of row_bytes / 4 columns); a route of
    its family that computes the problem's route; the tiles, not the GEMV kernels."""
    a = schema.hw.accel
    fmt = schema.formats[p.dtype]
    base = schema.route(p)
    route = next((r for r in fmt.routes if r.family == q.kind and fmt.base_of(r) is base), None)
    scheme = route_scheme(route or base)
    if not any(c.kind == q.kind and c.tile_mt == q.tile_mt and c.tile_nt == q.tile_nt and c.serves(scheme)
               for c in schema.kernels):
        return "no accel kernel of %s on the grid %dx%d%s" % (
            q.kind, q.tile_mt, q.tile_nt, " for %s" % scheme if (route or base).schemes else "")
    if q.mr != a.tile_rows * q.tile_mt or q.nr != a.row_bytes // 4 * q.tile_nt:
        return "mr=%d or nr=%d is not that of the grid %dx%d of accumulators" % (q.mr, q.nr, q.tile_mt, q.tile_nt)
    if route is None:
        return "no route of %s computes the problem's route" % q.kind
    if q.gemv:
        return "an accel plan is a plan of the tiles, not of GEMV"
    return None


def validate_plan(q: Plan, p: Problem, schema: Any) -> Optional[str]:
    """validate_native_plan: the first rule q breaks for p, or None; the checks of the family of p's route
    (its validate: the INT8 tile's) at their place."""
    narrow = q.nr in (16, 32) and q.nr <= p.pack_nr and p.pack_nr % q.nr == 0
    # A slab of two blocks of MAX_TILE_COLS (F16_PH's) is a tile of its own.
    slab = cm.SLAB_COLS.get(q.kind, 32)
    wide_slab = slab > MAX_TILE_COLS and p.pack_nr == MAX_TILE_COLS and q.nr == slab
    # A build whose registry has no tiles of slabs of a kind lists no such width.
    slabs = slab_tile_width(q.kind, q.nr, p.pack_nr) and schema.caps(q.kind, q.nr) is not None
    if not narrow and not wide_slab and not slabs:
        return ("nr=%d is not 16 or 32 dividing pack_nr=%d, for F16_PH two blocks, or 64 or 128 of slabs of "
                "the kernels' widest call" % (q.nr, p.pack_nr))
    n = p.plan_n
    if (q.mb < 1 or q.mb > p.m or q.m_blocks != ceil_div(p.m, q.mb) or q.n_tiles < 1 or n % q.nr
            or q.n_tiles != n // q.nr):
        return "tile grid mb=%d n_tiles=%d does not cover M=%d N=%d" % (q.mb, q.n_tiles, p.m, n)
    # The rows per call of a vec plan are its kernels', of an accel plan its grid's (accel_plan_misfit).
    accel = q.engine == "accel" and has_accel_families(schema)
    if q.mr < 1 or (not accel and q.mr > MAX_CALL_ROWS):
        return "mr=%d is outside 1 .. 12" % q.mr
    family = schema.families.get(q.kind)
    if q.engine != (family.engine if family is not None else "vec"):
        return "engine=%s is not that of the family of the kernels (%s)" % (q.engine, q.kind)
    if q.engine == "vec":
        bad_engine = bool(q.tile_mt or q.tile_nt)
    else:
        bad_engine = schema.hw is None or not schema.hw.accel.present or q.tile_mt < 1 or q.tile_nt < 1
    if bad_engine:
        return ("a vec plan has a grid of accumulators, or the machine does not offer the accel engine or the "
                "plan has no grid")
    if accel:
        why = accel_plan_misfit(q, p, schema)
        if why:
            return why
        # A float plan's K passes are whole K steps of its family's kernels.
        if not p.int8 and q.kc < p.k and (q.kc < family.k_step or q.kc % family.k_step):
            return "kc=%d is below K and not a whole number of the %s kernels' K steps" % (q.kc, q.kind)
    # A float vec plan runs a family of its format's routes, with a kernel for every row count up to mr at nr, over K
    # passes of whole K steps of its kernels and of whole blocks of a family that accumulates blocks; the reasons
    # are the family's (its rows_reasons).
    if not p.int8 and not accel:
        kind = q.kind if q.kind in p.families else schema.route(p).family
        why = family_plan(kind).rows_reasons
        if kind != q.kind or not schema.covers(kind, q.mr, q.nr):
            return why.no_kernel.format(mr=q.mr, nr=q.nr)
        k_step = schema.families[kind].k_step
        if q.kc < p.k and (q.kc < k_step or q.kc % k_step):
            return why.kc.format(kc=q.kc)
        k_block = K_BLOCKS.get(kind, 0)
        if k_block > 0 and q.kc < p.k and q.kc % k_block:
            return why.k_block.format(kc=q.kc)
    if not 1 <= q.threads <= p.threads:
        return "threads=%d is outside 1 .. %d" % (q.threads, p.threads)
    any_team = any_team_family(q.kind, schema)
    if (q.col_groups < 0 or q.col_groups > min(q.threads, q.n_tiles)
            or (not any_team and q.col_groups > 0 and (q.threads % q.col_groups or q.n_tiles % q.col_groups))):
        return ("col_groups is outside 0 .. min(threads, n_tiles), or does not divide threads and n_tiles in a "
                "family without row groups of any team (or in a build before them)")
    if q.unit_tiles < 0 or q.unit_tiles > q.n_tiles or q.domain_threads < 1 or (q.unit_tiles > 0 and q.col_groups):
        return ("unit_tiles=%d is outside 0 .. n_tiles=%d, domain_threads=%d is below 1, or the blocks "
                "schedule has col_groups=%d" % (q.unit_tiles, q.n_tiles, q.domain_threads, q.col_groups))
    if q.row_unit < 1 or q.copy_block < 1 or q.copy_par_min < 0:
        return "row_unit, copy_block or copy_par_min out of range"
    fam = problem_family_plan(p, schema.route(p).family)
    if fam.validate is not None:
        why = fam.validate(q, p, schema)
        if why:
            return why
    if q.scratch_floats != scratch_floats(q, p):
        return "scratch size mismatch"
    return None


def scratch_floats(q: Plan, p: Problem) -> int:
    """native_plan_scratch_floats: one row call's accumulators for a non-INT8 plan of one K
    pass, else a row block's for each tile a unit computes between K passes."""
    passes = not p.int8
    if passes and q.kc >= p.k:
        return q.mr * q.nr
    return q.mb * q.nr * (max(1, q.unit_tiles) if passes else 1)


def paired_plan(planned: Plan, p: Problem, width: int) -> Plan:
    """The plan the paired tiles of a gated call run at width (native_paired_plan)."""
    q = replace(planned)
    if width > planned.nr:
        q.nr = width
        q.paired_wider = True
        q.n_tiles = p.plan_n // q.nr
        if q.unit_tiles > 0:
            q.unit_tiles = max(1, q.unit_tiles * planned.nr // width)
        units = planned.n_tiles * planned.m_blocks
        if (q.unit_tiles == 0 and q.col_groups == 0 and q.n_tiles * q.m_blocks < q.threads
                and units > q.n_tiles * q.m_blocks):
            want = min(units, q.threads)
            m_blocks = min(p.m, ceil_div(want, q.n_tiles))
            q.mb = ceil_div(p.m, m_blocks)
            q.m_blocks = ceil_div(p.m, q.mb)
        q.scratch_floats = scratch_floats(q, p)
    q.scratch_floats = max(q.scratch_floats, q.mb * q.nr)
    return q


def paired_width(q: Plan, p: Problem) -> int:
    """native_paired_width: the width at which the tiles of a gated call pair its [gate | up] halves,
    from the plan's tiles, row blocks and team; 0 for another call, or for one that stages its rows
    instead (N not whole 32-column blocks, or halves not whole blocks of an M = 1 f32 or f16 call,
    whose GEMV kernels read a block's second 16 columns right after its first).  An accel plan keeps the
    columns of its grid: it pairs at its own width, else stages its rows."""
    if p.epilogue != "gated" or q.nr <= 0 or q.nr % 16 or p.n % 32:
        return 0
    if (p.f16 or p.f32) and gemv_kind(q, p) != "none" and p.n // 2 % 32:
        return 0
    width = 32
    if q.nr >= 64:
        width = q.nr
    elif p.n % 64 == 0:
        team = max(1, q.threads)
        tiles = p.n // 64 * q.m_blocks
        if tiles % team == 0 or tiles >= 8 * team:
            width = 64
    return 0 if q.engine == "accel" and width != q.nr else width


def paired_log_fields(planned: Plan, p: Problem) -> Dict[str, Dict[str, str]]:
    """A gated call's log fields at the width its tiles pair its halves at (the line's pairing=<width>)
    when that is wider than the plan's; {} for other calls."""
    w = paired_width(planned, p)
    return {str(w): plan_log_fields(paired_plan(planned, p, w), p)} if w > planned.nr else {}


def log_pairing(planned: Plan, p: Problem) -> Optional[str]:
    """The pairing= of a gated call's line: the width its tiles pair its halves at, or staged where they
    stage its rows; None for another call, whose line names none."""
    if p.epilogue != "gated":
        return None
    w = paired_width(planned, p)
    return str(w) if w > 0 else "staged"


def compare_pairing(want: Optional[str], logged: Dict[str, str]) -> List[str]:
    """The line's pairing= against the expected one (log_pairing); a side without one is not compared."""
    got = logged.get("pairing")
    return ["pairing: model %s, log %s" % (want, got)] if want and got and got != want else []


@dataclass
class Resolution:
    plan: Plan
    applied: bool  # False: the override was dropped for this problem (built-in plan)
    reason: Optional[str] = None


def builtin_plan(p: Problem, uarch: Any, schema: Any) -> Plan:
    return heuristic_plan(p, uarch, builtin_params(schema), schema)


def scheme_config(config: Dict[str, Any], p: Problem, schema: Any) -> Dict[str, Any]:
    """native_config_for_scheme: config without the keys the problem's INT8 scheme does
    not apply (a problem of another weight type, or of per-channel scales, applies all)."""
    if not p.int8 or p.int8_scheme == "per_channel":
        return config
    out = {}
    for k, v in config.items():
        spec = schema.key_map.get(k)
        # The schema lists no INT8 scheme for a key of the other tiles; every scheme keeps it.
        if spec is None or spec.applies == "bf16" or p.int8_scheme in spec.int8_schemes:
            out[k] = v
    return out


def resolve(p: Problem, config: Dict[str, Any], uarch: Any, schema: Any) -> Resolution:
    """The plan of p with config as the only source (native_planner_t's fallback).
    A config that sets a key heuristic_plan does not read resolves to no plan the
    tuner can vouch for: it counts as dropped."""
    if not config:
        return Resolution(builtin_plan(p, uarch, schema), True)
    unread = [k for k in config if not mirrored(k)]
    if unread:
        return Resolution(builtin_plan(p, uarch, schema), False, "%s: not mirrored" % ", ".join(unread))
    scoped = scheme_config(config, p, schema)
    if not scoped:
        return Resolution(builtin_plan(p, uarch, schema), False,
                          "%s: not applied by %s calls" % (", ".join(config), p.int8_scheme))
    config = scoped
    q = heuristic_plan(p, uarch, params_from_config(config, schema), schema)
    why = validate_plan(q, p, schema)
    if why:
        return Resolution(builtin_plan(p, uarch, schema), False, why)
    return Resolution(q, True)


def rows_signature(q: Plan, p: Problem, paired: bool, row_groups: bool) -> List[Any]:
    """The rows routes' part of a plan's signature (effective_signature): the rows of a call it takes (in a
    slice, at most its row block's), its K pass, and with trans_a the source copy."""
    sig: List[Any] = [q.mr if row_groups else min(q.mr, q.mb), min(q.kc, p.k)]
    if p.trans_a:
        sig += [q.copy_block, p.m * p.k >= q.copy_par_min]
    return sig


def effective_signature(q: Plan, p: Problem) -> Tuple:
    """What the call executes under q (a gated call: the plan its tiles pair its halves at): equal
    signatures run the same work.  The core gives the kernels, the tile width, the rows of a row block,
    the threads and the schedule (the blocks schedule's units and domain threads, the row groups with
    their row unit and traversal, or the slice with its traversal and superblocks); the family of p's
    format gives the rest (its signature, else the rows routes' rows_signature).

    Fields the call cannot observe for p are left out (traversal of a one-row or
    one-column grid or of the blocks schedule, row_unit of a slice or blocks
    schedule).  Unknown cases keep the raw field, so two different plans are
    never merged.  An M = 1 call adds the GEMV kernels' threads and the most
    blocks one of their calls reads (gemv_read_blocks), or whether it runs on
    the tiles on the calling thread.
    """
    m1: List[Any] = []
    if p.m == 1:
        m1 = [gemv_schedule(q, p)]
    width = paired_width(q, p)
    if width > q.nr:
        q = paired_plan(q, p, width)
    row_groups = q.col_groups > 0
    sig: List[Any] = [q.kind, q.nr, q.mb, q.threads]
    if q.unit_tiles > 0:
        sig += ["blocks", q.unit_tiles, q.domain_threads]
    elif row_groups:
        sig += ["row_groups", q.col_groups, q.row_unit, q.traversal]
    else:
        sig += ["slice", q.traversal if q.m_blocks > 1 and q.n_tiles > 1 else "-", q.sb_blocks]
    part = problem_family_plan(p, p.families[0]).signature or rows_signature
    return tuple(sig + part(q, p, width > 0, row_groups) + m1)


def rows_features(q: Plan, p: Problem) -> Dict[str, float]:
    """The rows routes' part of a plan's features (plan_features): its K passes of kc, its calls of mr rows a
    tile, no pass budget."""
    return {"k_passes": float(ceil_div(p.k, max(1, min(q.kc, p.k)))),
            "calls_per_tile": float(ceil_div(min(q.mb, p.m), max(1, q.mr))), "pass_budget": 0.0}


def plan_features(q: Plan, p: Problem) -> Dict[str, float]:
    """Numeric description of a resolved plan for the surrogate model; the family of p's format gives its K
    passes, calls a tile and pass budget (its features, else the rows routes' rows_features)."""
    part = (problem_family_plan(p, p.families[0]).features or rows_features)(q, p)
    per_thread = q.tiles / float(q.threads)
    return {
        "nr": float(q.nr), "mr": float(q.mr), "mb": float(q.mb), "m_blocks": float(q.m_blocks),
        "n_tiles": float(q.n_tiles), "threads_used": float(q.threads),
        "thread_frac": q.threads / float(p.threads),
        "tiles_per_thread": per_thread,
        "imbalance": ceil_div(q.tiles, q.threads) / per_thread if per_thread else 1.0,
        "k_passes": part["k_passes"], "row_groups": float(q.col_groups > 0),
        "col_groups": float(q.col_groups), "unit_tiles": float(q.unit_tiles),
        "n_inner": float(q.traversal == "n_inner"),
        "row_unit": float(q.row_unit), "calls_per_tile": part["calls_per_tile"],
        "int8_cw_mask": float(q.int8_cw_mask), "int8_wide_rows": float(q.int8_wide_rows),
        "int8_src_u8": float(q.int8_src_u8), "direct": float(q.int8_direct_store),
        "int8_dq": float(("separate", "worker", "shared").index(q.int8_dq)),
        "pass_budget": part["pass_budget"],
        "copy_block": float(q.copy_block), "copy_parallel": float(p.m * p.k >= q.copy_par_min),
        "gemv": float(q.gemv), "gemv_threads": float(q.gemv_threads), "gemv_blocks": float(q.gemv_call_blocks),
        "one_thread": float(q.one_thread), "sb_blocks": float(q.sb_blocks),
    }


# The fields of the [MATMUL.NATIVE_BRGEMM] line the core writes for the tuner to compare with its plan
# (plan_log_fields, rows_plan_line_pass): the plan's, and the GEMV kernels of the call (gemv) with their threads
# and blocks per call.  A family module's hooks add theirs (its LOG_FIELDS) to LOG_PLAN_FIELDS.
CORE_LOG_FIELDS = ("nr", "mb", "kc", "tiles", "threads", "col_groups", "unit_tiles", "nb", "domain_threads", "gemv",
                   "gemv_threads", "gemv_blocks", "mr", "row_unit", "traversal", "sb_blocks", "copy_block")
# Fields the line prints only for some plans, and their value when it does not.
LOG_OPTIONAL_FIELDS = {"unit_tiles": "0", "sb_blocks": "0", "int8_wide": "0", "int8_src": "s8"}
# Every field the line prints: the call, the plan, the call's choices that are not
# plan fields (gemv, int8_dq, direct, dequant_bias, wei, order, team, padded_n, pairing,
# gemv_threads, gemv_blocks), its provenance (source, cfg) and transA.  int8_dq is the mode the call
# quantized its source in: the plan's (Plan.int8_dq), or separate where its region could not.
LOG_LINE_FIELDS = ("M", "N", "K", "pack_nr", "nr", "mb", "kc", "kernels", "tiles", "threads", "col_groups",
                   "unit_tiles", "nb", "domain_threads", "transA", "gemv", "mr", "row_unit", "traversal",
                   "sb_blocks", "int8_rows", "int8_cw", "int8_dq", "int8_wide", "int8_src", "int8_scheme",
                   "direct", "wei", "gs", "order", "pass_budget", "int8_pass", "dequant_bias", "copy_block",
                   "source", "cfg", "team", "padded_n", "pairing", "gemv_threads", "gemv_blocks")


def _gemv_kinds() -> Tuple[str, ...]:
    """none, then the GEMV kernels' names of the routes, those of the float routes first, each
    once (the schema dump's plan_line_gemv)."""
    routes = [r for f in FORMATS.values() for r in f["routes"]]
    names = ["none"]
    for r in [r for r in routes if r["class"] == "rows"] + [r for r in routes if r["class"] != "rows"]:
        if r["gemv"] not in names:
            names.append(r["gemv"])
    return tuple(names)


# The values of the line's gemv field: the GEMV kernels an M = 1 call runs on, those of its
# route, and none for a call on the tiles.
GEMV_KINDS = _gemv_kinds()


def gemv_kind(q: Plan, p: Problem) -> str:
    """The GEMV kernels the call runs on (the plan's gemv): an M = 1 call, unless gemv is off,
    runs on those of its route, the route of its format on its plan's kernels that serves its
    INT8 scheme (the group and the one-group routes of a format of group scales only run kernels
    of one name); none on the tiles.  A GEMV kernel takes all of K for each block of columns:
    the plan's tiles, M blocks and K passes do not apply to the call."""
    if not q.gemv:
        return "none"
    routes = [r for r in FORMATS[p.dtype]["routes"] if r["family"] == q.kind]
    return next((r for r in routes if p.int8_scheme in r["int8_schemes"]), routes[0])["gemv"]


def rows_plan_line_pass(q: Plan, p: Problem, out: Dict[str, str]) -> None:
    """The K pass of the line of a plan of the rows routes (plan_line_pass): kc."""
    out["kc"] = str(q.kc)


def plan_log_fields(q: Plan, p: Problem) -> Dict[str, str]:
    """The fields of the API-log line this plan should print (log_plan_line) that the tuner
    compares: the plan's and the call's GEMV kernels; the family of p's format gives the fields of
    its K pass (plan_line_pass) and of its tile (plan_line_tile)."""
    fam = family_plan(p.families[0])
    out = {
        "nr": str(q.nr), "mb": str(q.mb), "tiles": str(q.tiles),
        "threads": str(q.threads), "col_groups": str(q.col_groups), "gemv": gemv_kind(q, p), "mr": str(q.mr),
        "row_unit": str(q.row_unit), "traversal": q.traversal, "copy_block": str(q.copy_block),
    }
    if q.sb_blocks > 0:
        out["sb_blocks"] = str(q.sb_blocks)
    if fam.plan_line_pass is not None:
        fam.plan_line_pass(q, p, out)
    # The blocks schedule names the fields its deal reads: the unit width, in tiles and in
    # columns, and the threads of a domain.
    if q.unit_tiles > 0:
        out["unit_tiles"] = str(q.unit_tiles)
        out["nb"] = str(q.nr * q.unit_tiles)
        out["domain_threads"] = str(q.domain_threads)
    # The threads of a call on the GEMV kernels and the most blocks one of their calls reads,
    # which the line names when a layer sets gemv_blocks or gemv_one_thread_pct.
    if q.gemv:
        out["gemv_threads"] = str(q.gemv_threads)
        out["gemv_blocks"] = str(gemv_read_blocks(q, p))
    if fam.plan_line_tile is not None:
        fam.plan_line_tile(q, p, out)
    return out


def compare_fields(want: Dict[str, str], logged: Dict[str, str]) -> List[str]:
    """Fields where a logged plan differs from the expected log fields; an optional field
    the line leaves out has its value when absent, and a field one side lacks is not
    compared, but the GEMV kernels' threads, which a line without them (no GEMV key set)
    bounds by its team: a region of fewer threads ran fewer."""
    out = []
    for f in LOG_PLAN_FIELDS:
        absent = LOG_OPTIONAL_FIELDS.get(f)
        a, b = want.get(f, absent), logged.get(f, absent)
        if a is not None and b is not None and a != b:
            out.append("%s: model %s, log %s" % (f, a, b))
    workers, team = want.get("gemv_threads", ""), logged.get("team", "")
    if "gemv_threads" not in logged and workers.isdigit() and team.isdigit() and int(team) < int(workers):
        out.append("gemv_threads: model %s, log team %s" % (workers, team))
    return out


def compare_with_log(q: Plan, p: Problem, logged: Dict[str, str]) -> List[str]:
    """Fields where the library's logged plan differs from this model's plan.  A gated call
    whose tiles paired its halves logs the paired plan (pairing=<width>), at the model's width."""
    out = compare_pairing(log_pairing(q, p), logged)
    pairing = logged.get("pairing")
    if pairing is not None and pairing.isdigit():
        q = paired_plan(q, p, int(pairing))
    return out + compare_fields(plan_log_fields(q, p), logged)


# The family modules, which call the core above: the build key of BF16 row groups of any team, and the
# defaults of the INT8 tile's fields every plan carries.
from .families import MODULES as FAMILY_MODULES  # noqa: E402
from .families import bf16 as bf16_family  # noqa: E402
from .families.int8 import int8_plan_defaults  # noqa: E402

# kNativeFamilyPlans: the rows of the family modules, by kernel kind in the order of the kinds, then those of the
# GGML formats' families in the order of the formats.
_ROWS = KERNEL_KINDS + tuple(GGML_FAMILIES.values())
FAMILY: Dict[str, FamilyPlan] = dict(sorted(((kind, row) for m in FAMILY_MODULES for kind, row in m.PLANS.items()),
                                            key=lambda kv: _ROWS.index(kv[0])))
# A kind of no row (an accel family of the dump): no row groups of any team.
NO_FAMILY = FamilyPlan(tall_cols=0, row_groups_any_team=False, alias_rows=False)
# The fields the tuner compares with its plan (compare_fields): the core's and those the family modules' hooks
# write, in the line's order.
LOG_PLAN_FIELDS = tuple(f for f in LOG_LINE_FIELDS
                        if f in CORE_LOG_FIELDS or any(f in m.LOG_FIELDS for m in FAMILY_MODULES))
# heuristic_params_t{}: the keys of the core's table and of the family modules', in the order of the schema of
# fixtures/schema_dump.json, each at its default or auto value there.
_FIXTURE_KEYS = load_schema(FIXTURE).keys
_MIRRORED = set(KEYS).union(*(m.KEYS for m in FAMILY_MODULES))
BUILTIN_PARAMS: Dict[str, Any] = {k.name: k.default if k.default is not None else k.auto
                                  for k in _FIXTURE_KEYS if k.name in _MIRRORED}
# Keys whose built-in value a rule or the hardware decides (an auto value in the schema).
AUTO_KEYS = AUTO + tuple(k for m in FAMILY_MODULES for k in m.AUTO)
# The rule switches of the core and of the families, in the schema's order.
_ORDER = {k.name: i for i, k in enumerate(_FIXTURE_KEYS)}
RULE_SWITCHES = tuple(sorted(SWITCHES + tuple(s for m in FAMILY_MODULES for s in m.SWITCHES), key=_ORDER.get))
RULE_OFF_VALUES: Dict[str, Any] = dict(RULE_OFF)
for _m in FAMILY_MODULES:
    RULE_OFF_VALUES.update(_m.RULE_OFF)
