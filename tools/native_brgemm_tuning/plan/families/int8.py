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
"""The INT8 family: the INT8 tile of s8 weights, of per-channel (the channel class) and per-group (the group
class) scales.  The helpers of the INT8 tile's fields, which every plan carries (int8_col_width, int8_call_rows,
int8_pass_cols, int8_pass_quads, cw_mask, and int8_wide_col_width and int8_wide_call_rows of a plain per-channel
tile, which may take wide calls); its widest tile (64 columns of a per-channel plan of wide calls, from
int8_wide_min_m rows), its schedule terms (the blocks schedule of the slice from int8_blocks_min_m rows), its
fields (the per-channel tile's wide calls, u8 view of an s8 source, the INT8 form of the L1 pass, the copy
threshold), its model plan (row groups, blocks of three calls), its checks (the tile's
misfit), its terms of the cost model (with the accumulator sets of its kernels and the K passes of a channel tile
by its rows), its fields of the plan line and its part of a plan's signature (the K passes of the calls a tile
takes in turn and the source its tiles read).  The int4 family builds on them."""

from dataclasses import replace
from math import gcd
from typing import Any, Dict, List, Optional, Tuple

from ... import cost as cm
from ...cost import SLAB_COLS, TileInputs, TileTerms, ceil_div
from ...problems import FORMATS, Problem
from ...schema import GGML_FAMILIES, route_scheme
from ..core import (MAX_CALL_ROWS, MAX_TILE_COLS, FamilyPlan, Plan, PlanCtx, ScheduleTerms, fit_pass_k,
                    gain_bound_cycles, groups_traffic_holds, l1_pass_pct, l1_pass_rows, pack_tile_cols,
                    plan_l2_caches, row_groups_split, rules_plan, short_tall_pass, validate_plan)

KEYS = ("int8_mr", "int8_cw", "int8_l2_pct", "int8_kc", "direct_store", "bias_in_dequant", "int8_copy_par_min",
        "int8_blocks_min_m", "cm_int8_l1_pct", "int8_wide_min_m", "int8_u8_src", "int8_dq_fuse",
        "int8_dq_fuse_max_m")
AUTO = ("int8_kc", "int8_blocks_min_m", "int8_wide_min_m", "int8_u8_src", "int8_dq_fuse", "int8_dq_fuse_max_m")
SWITCHES = ()
# A build without the keys of the wide calls, the u8 view or the quantization of the source in the tile region has
# none of them: it quantizes the source before the region.
RULE_OFF: Dict[str, Any] = {"int8_wide_min_m": 0, "int8_u8_src": 0, "int8_dq_fuse": 0, "int8_dq_fuse_max_m": 0}
BUILDS_ON = ()

CW_BITS = {16: 1, 32: 2}
# Columns of one vector of an INT8 call (native_int8_call_rows' nv).
VECTOR_COLS = 16
# kInt8BlocksMinM: the rows from which an INT8 plan at int8_blocks_min_m -1 takes the blocks schedule where
# the tile's B slab over all of K fills L1 and the L3 domain is not wide; half as many rows more otherwise.
BLOCKS_MIN_M = 2048
# The columns of a wide per-channel call, two pack blocks (kNativeInt8WideCols), and its vectors
# (kNativeInt8WideNv).
WIDE_COLS = 2 * MAX_TILE_COLS
WIDE_NV = WIDE_COLS // VECTOR_COLS
# The flag of the machine model the module declares (kNativeInt8WideDotFlag, int8_uarch.hpp): INT8 dot products
# issue well beyond the rate of the other paths, faster than a call of 32 columns keeps up with.
WIDE_DOT = "int8_wide_dot"
# The flags of the machine model the module declares, which its cases set (CASE_MODEL).
FLAGS = (WIDE_DOT,)
# The rows from which the per-channel plans take wide calls at int8_wide_min_m -1 on a machine of int8_wide_dot
# (kInt8WideMinM), the share of the busiest worker with wide tiles over its share with tiles of 32 columns up to
# which the rule takes the wide tiles of a call of at most l1_pass_max_mb rows (kInt8WideUnevenNum over
# kInt8WideUnevenDen, wide_tiles_even), the rows from which their tiles read an s8 source as u8 at int8_u8_src -1
# there (kInt8U8SrcMinM) and the products of the call per thread from which they do (kInt8U8SrcMinWork);
# another machine takes none of them by the rules.
WIDE_MIN_M = 32
WIDE_UNEVEN_NUM, WIDE_UNEVEN_DEN = 9, 8
U8_SRC_MIN_M = 64
U8_SRC_MIN_WORK = 30 << 20
# Where a call quantizes a bf16 / f32 source per token or per group (native_int8_plan_t::dq, Plan.int8_dq): the
# most rows of a call whose tile region quantizes it at int8_dq_fuse_max_m -1 (kInt8DqFuseMaxM).
DQ_FUSE_MAX_M = 256
# The modes of int8_dq_fuse 0, 1 and 2 (native_int8_dq_t).
DQ_MODES = ("separate", "worker", "shared")


def cw_mask(widths: List[int]) -> int:
    m = 0
    for w in widths:
        m |= CW_BITS[w]
    return m


def cw_widths(mask: int) -> List[int]:
    return [w for w in (32, 16) if mask & CW_BITS[w]]


def int8_col_width(q: Any, remaining: int) -> int:
    """native_int8_col_width: the widest allowed INT8 call width within remaining columns."""
    if q.int8_cw_mask & 2 and remaining >= 32:
        return 32
    return 16


def int8_wide_col_width(q: Any, remaining: int) -> int:
    """native_int8_wide_col_width: the widest call of a plain per-channel tile within remaining columns, a wide
    call's where the plan takes them, else int8_col_width (which a paired or a tail tile, and the tiles of the
    other routes, take)."""
    if q.int8_wide_rows > 0 and remaining >= WIDE_COLS:
        return WIDE_COLS
    return int8_col_width(q, remaining)


def int8_pass_cols(q: Any) -> int:
    """native_int8_pass_cols: the columns of one K pass of an INT8 tile, its call width or, for
    a tile of several slabs, whose calls take each row call in turn, paired or not, the tile's,
    unless the pairing widened the plan's tiles."""
    return q.nr if q.nr > SLAB_COLS.get(q.kind, 32) and not q.paired_wider else int8_col_width(q, q.nr)


def int8_call_rows(q: Any, nv: int) -> int:
    """native_int8_call_rows."""
    return q.int8_rows_nv2 if nv == 2 else q.int8_rows_nv1


def int8_wide_call_rows(q: Any, nv: int) -> int:
    """native_int8_wide_call_rows: the rows of a call of nv vectors of a tile that may take wide calls: WIDE_NV,
    a wide call's; 1 or 2, int8_call_rows."""
    if nv == WIDE_NV:
        return q.int8_wide_rows
    return int8_call_rows(q, nv)


def int8_pass_quads(q: Any, k_quads: int, cw: int, rows: int, max_mr: int) -> int:
    """native_int8_pass_quads: quads per K pass of a tile cw wide and rows tall."""
    if q.int8_pass_quads > 0:
        return min(q.int8_pass_quads, k_quads)
    quad_bytes = 4 * (cw + max_mr)
    budget = q.int8_pass_budget
    if rows <= max_mr or k_quads * quad_bytes <= budget:
        return k_quads
    per = max(1, budget // quad_bytes)
    passes = ceil_div(k_quads, per)
    return ceil_div(k_quads, passes)


def int8_kernel_sets(mr: int, nv: int) -> int:
    """native_int8_kernel_sets: the independent accumulator sets of an INT8 or INT4 kernel of mr
    rows and nv vectors, over which it splits K."""
    return 4 if mr * nv <= 2 else (2 if mr * nv <= 4 else 1)


def wide_min_m(c: PlanCtx) -> int:
    """wide_min_m (int8_plan.cpp): the rows from which the per-channel INT8 plans of the context's call take
    tiles of WIDE_COLS columns and wide calls (int8_wide_min_m, at -1 WIDE_MIN_M on a machine of int8_wide_dot),
    or 0 for none: a plain call (not a gated one) over blocks of 32 columns and an N of whole such tiles, whose
    int8_cw allows calls of a whole block, on a build with the kernels of that width."""
    p = c.p
    if (c.route.cls != "channel" or p.epilogue == "gated" or p.pack_nr != MAX_TILE_COLS
            or p.plan_n % WIDE_COLS or 32 not in c.hp["int8_cw"] or c.schema.int8_wide_max_mr < 1):
        return 0
    if c.hp["int8_wide_min_m"] >= 0:
        return c.hp["int8_wide_min_m"]
    return WIDE_MIN_M if c.machine.has(WIDE_DOT) else 0


def wide_tiles_even(n: int, threads: int) -> bool:
    """wide_tiles_even: whether threads workers that take whole column tiles take the columns of n in tiles of
    WIDE_COLS columns about as evenly as in tiles of half as many: the busiest at most WIDE_UNEVEN_NUM /
    WIDE_UNEVEN_DEN times the columns."""
    wide, workers = n // WIDE_COLS, max(1, threads)
    return 2 * ceil_div(wide, workers) * WIDE_UNEVEN_DEN <= ceil_div(2 * wide, workers) * WIDE_UNEVEN_NUM


def wide_tiles(c: PlanCtx) -> bool:
    """wide_tiles: whether the per-channel INT8 plans of the context's call take those tiles: from wide_min_m
    rows; by the rule (int8_wide_min_m -1) a call of at most l1_pass_max_mb rows only where the call's threads
    take the wide tiles of its N evenly."""
    min_m = wide_min_m(c)
    if min_m <= 0 or c.p.m < min_m:
        return False
    return (c.hp["int8_wide_min_m"] >= 0 or c.p.m > c.hp["l1_pass_max_mb"]
            or wide_tiles_even(c.p.plan_n, c.threads))


def tile_cols(c: PlanCtx) -> int:
    """native_int8_tile_cols: the widest tile of an INT8 plan without a pinned nr: WIDE_COLS columns of a
    per-channel plan of wide calls (wide_tiles), else the core's pack_tile_cols."""
    return WIDE_COLS if wide_tiles(c) else pack_tile_cols(c)


def schedule_terms(c: PlanCtx, q: Plan) -> ScheduleTerms:
    """native_int8_schedule_terms: the blocks schedule replaces the slice of an INT8 plan from int8_blocks_min_m
    rows, at -1 from BLOCKS_MIN_M rows where the tile's B slab over all of K fills L1 and the L3 domain is not
    wide, and from half as many rows more otherwise."""
    min_m = c.hp["int8_blocks_min_m"]
    if min_m <= 0:
        min_m = BLOCKS_MIN_M
        slab_bytes = int(float(q.nr) * c.p.k * c.wei_esz)
        if slab_bytes < c.uarch.l1d_bytes or c.machine.wide_domain:
            min_m += BLOCKS_MIN_M // 2
    return ScheduleTerms(False, min_m, "slice")


def dq_mode(c: PlanCtx) -> str:
    """dq_mode (int8_plan.cpp): where the calls of the context's problem quantize a source they quantize with a
    quantizer of the region, per token or per group (Plan.int8_dq): in their tile region for a bf16 / f32 source
    the call quantizes, not transposed, of 2 to int8_dq_fuse_max_m rows (-1: DQ_FUSE_MAX_M), on any route of the
    INT8 or s4 kernels, GGML formats included; by int8_dq_fuse, at -1 a share of the source each ("shared").  A
    library whose schema lists no quantizers of the region (src_quants: a build before them) takes the region on
    the per-channel s8 route and the routes of the s4 kernels alone, of a weight of no GGML format."""
    p, hp, route = c.p, c.hp, c.route
    max_m = DQ_FUSE_MAX_M if hp["int8_dq_fuse_max_m"] < 0 else hp["int8_dq_fuse_max_m"]
    if c.schema.src_quants:
        fused = route.family in ("int8", "int4")
    else:
        fused = ((route.family == "int4" or (route.family == "int8" and route.cls == "channel"))
                 and p.dtype not in GGML_FAMILIES)
    if (not fused or not p.dynamic or p.src not in ("bf16", "f32") or p.trans_a or not 2 <= p.m <= max_m
            or hp["int8_dq_fuse"] == 0):
        return "separate"
    return DQ_MODES[hp["int8_dq_fuse"]] if hp["int8_dq_fuse"] > 0 else "shared"


def dq_taken(q: Plan, p: Problem) -> str:
    """The mode a call of plan q quantizes its source in, as its line names it (int8_dq): the plan's, else separate
    where the tile region cannot take the source whatever the plan (native_int8_fuses_dq): the u8 view of a
    per-channel plan (the problems' sources quantize to s8), a K of part of a weight word, the GEMV kernels."""
    if (q.int8_dq == "separate" or q.gemv or (p.int8_scheme == "per_channel" and q.int8_src_u8)
            or p.k % FORMATS[p.dtype]["k_per_word"] != 0):
        return "separate"
    return q.int8_dq


def int8_plan_defaults(c: PlanCtx, q: Plan) -> None:
    """native_int8_plan_defaults: the INT8 tile's fields every plan of the rules carries, which the core sets
    before the family's fields (a plan of rows calls does not read them): the rows per call of the route's
    kernels at most int8_mr, the widths, the pass budget of the int8_l2_pct share of L2, the pinned K pass,
    the direct store, the bias placement, the scheme and where the call quantizes its source (dq_mode)."""
    hp, route = c.hp, c.route
    q.int8_rows_nv1 = min(hp["int8_mr"], c.schema.route_max_mr(route, 1))
    q.int8_rows_nv2 = min(hp["int8_mr"], c.schema.route_max_mr(route, 2))
    q.int8_cw_mask = cw_mask(hp["int8_cw"])
    q.int8_pass_budget = c.uarch.l2_bytes * hp["int8_l2_pct"] // 100
    q.int8_pass_quads = min(hp["int8_kc"] // 4, ceil_div(c.p.k, 4)) if hp["int8_kc"] > 0 else 0
    q.int8_direct_store = bool(hp["direct_store"])
    q.int8_bias_in_dequant = bool(hp["bias_in_dequant"])
    q.int8_scheme = c.p.int8_scheme
    q.int8_dq = dq_mode(c)


def fields(c: PlanCtx, q: Plan) -> None:
    """native_int8_fields: the fields of the per-channel tile: the rows of the wide calls of a plan of tiles of
    WIDE_COLS columns or more (int8_mr, at most the kernels of that width), the u8 view of an s8 source and
    by the rule on a machine of int8_wide_dot alone and by the key on any.  The INT8 form of the L1 pass, at
    the tile's pass width and rows per call; equal passes in whole quads, a taller single row block's only
    where the L3 domain is not wide.  Only the per-channel tile reads it.  The copy threshold of the INT8 tile."""
    p, uarch, hp = c.p, c.uarch, c.hp
    k = p.k
    channel = c.route.cls == "channel"
    q.int8_wide_rows = (min(hp["int8_mr"], c.schema.int8_wide_max_mr)
                        if q.nr >= WIDE_COLS and wide_tiles(c) else 0)
    if channel:
        wide_dot = c.machine.has(WIDE_DOT)
        pays = p.m * p.plan_n * k >= U8_SRC_MIN_WORK * max(1, c.threads)
        q.int8_src_u8 = (hp["int8_u8_src"] > 0
                         or (hp["int8_u8_src"] < 0 and p.m >= U8_SRC_MIN_M and wide_dot and pays))
    if channel and hp["int8_kc"] == 0 and c.on.l1_pass and q.nr > 0:
        cw = int8_wide_col_width(q, q.nr)
        rows = int8_wide_call_rows(q, cw // 16)
        tall = q.mb > hp["l1_pass_max_mb"]
        if (l1_pass_rows(q, hp, rows, q.mb, c.single_block)
                and (not tall or not c.machine.wide_domain)):
            pass_cols = int8_pass_cols(q)
            per_k = pass_cols + rows
            if not tall:
                fit = 0
            else:
                fit = fit_pass_k(p, uarch, q.threads, c.dt, q.mb, c.esz, pass_cols)
            pct = l1_pass_pct(c, q, pass_cols, "int8_fit")
            l1 = fit if fit > 0 else uarch.l1d_bytes * pct // 100 // per_k
            quads = max(hp["min_pass_k"], min(l1, q.int8_pass_budget // per_k)) // 4
            k_quads = (k + 3) // 4
            if 1 <= quads < k_quads:
                equal = ceil_div(k_quads, ceil_div(k_quads, quads))
                if not short_tall_pass(p, q, hp, fit, l1, 4 * equal):
                    q.int8_pass_quads = equal
    q.copy_par_min = hp["int8_copy_par_min"]


def model_plan(c: PlanCtx, q: Plan) -> Plan:
    """native_int8_model_plan: the cost model's plan for the rules' INT8 plan q of the channel class."""
    p, uarch, hp, schema = c.p, c.uarch, c.hp, c.schema
    if not cm.cost_int8(p, schema) or q.nr < MAX_TILE_COLS or q.n_tiles < q.threads:
        return q
    cw = int8_wide_col_width(q, q.nr)
    rows = int8_wide_call_rows(q, cw // 16)
    if rows < 1 or hp["int8_mr"] < MAX_CALL_ROWS or q.m_blocks != 1:
        return q
    k = p.k
    # Two row groups of half an even team each where they divide the column tiles; of a family of row groups of
    # any team, of the larger and the smaller half of an odd team, where they read no more bytes in any L3 domain
    # than the slice.
    g = ceil_div(q.threads, 2)
    halves = (q.n_tiles % g == 0 if q.threads % 2 == 0
              else c.any_team and groups_traffic_holds(q, g, 0, p.m, k, c.esz, c.wei_esz, c.dt,
                                                       uarch.l3_bytes * hp["l3_pct"] // 100))
    row_groups = (hp["col_groups"] < 0 and hp["schedule"] == "auto" and q.col_groups == 0
                  and q.unit_tiles == 0 and q.threads >= 2 and halves
                  and row_groups_split(p.m, q.row_unit, g, q.threads, hp) and cm.slice_skewed(q, hp)
                  and q.nr * k * 100 <= uarch.l2_bytes * hp["cm_group_slab_pct"]
                  and cm.groups_fit_l3(p, q, uarch, hp, schema))
    if row_groups:
        base = cm.plan_cost(q, p, uarch, hp, schema).cycles
        r = rules_plan(p, uarch, dict(hp, col_groups=g), schema)
        if (base > 0 and validate_plan(r, p, schema) is None
                and cm.plan_cost(r, p, uarch, hp, schema).cycles < gain_bound_cycles(base, hp)):
            return r
    rows_short = min(hp["tile_rows"], MAX_CALL_ROWS)
    if (hp["cm_int8_l1_pct"] > 0 and q.col_groups == 0 and q.unit_tiles == 0 and hp["int8_kc"] == 0
            and hp["mb"] == 0 and ceil_div(q.mb, rows) == 3 and rows_short < rows
            and cm.core_streams(uarch, hp)
            and (q.nr + rows_short) * k * 100 <= uarch.l2_bytes * hp["int8_l2_pct"]):
        v = dict(hp, int8_mr=rows_short, l1_pct=hp["cm_int8_l1_pct"], col_groups=0)
        r = rules_plan(p, uarch, v, schema)
        if r.int8_pass_quads > 0 and validate_plan(r, p, schema) is None:
            return r
    return q


def int8_tile_misfit(q: Plan, p: Problem, schema: Any, no_kernel: str) -> Optional[str]:
    """native_int8_tile_misfit: the first rule the INT8 tile fields of q break for p, or None: calls of 16
    columns allowed, every allowed call width within nr served at its rows per call by the kernels of the
    problem's route (no_kernel: the text of a call they do not serve, of its rows and width), the K pass and
    its budget not negative."""
    route = schema.route(p)
    if not q.int8_cw_mask & 1:
        return "int8_cw does not allow 16"
    for nv in (1, 2):
        width = 16 * nv
        if width > q.nr or not q.int8_cw_mask & CW_BITS[width]:
            continue
        r = int8_call_rows(q, nv)
        # A format of group scales only takes per-group calls.
        served = ((not schema.formats[p.dtype].grouped or p.int8_scheme == "per_group")
                  and schema.covers(route.family, r, width, route_scheme(route)))
        if not 1 <= r <= MAX_CALL_ROWS or not served:
            return no_kernel % (r, width)
    if q.int8_pass_quads < 0 or q.int8_pass_budget < 0:
        return "int8_pass_quads or int8_pass_budget is negative"
    # Wide calls and the u8 view of an s8 source are the per-channel tile's, on the WIDE_COLS kernels.
    if (q.int8_wide_rows > 0 or q.int8_src_u8) and route.cls != "channel":
        return "wide calls or the u8 source view outside a per-channel plan"
    if q.int8_wide_rows > schema.int8_wide_max_mr:
        return "no INT8 kernel of 64 columns for the rows of a wide call"
    return None


def validate(q: Plan, p: Problem, schema: Any) -> Optional[str]:
    """native_int8_validate."""
    return int8_tile_misfit(q, p, schema, "no INT8 kernel of the call's scheme for %d rows per call at width %d")


def channel_row_passes(q: Any, p: Any, t: TileTerms, step_k: int, l1_pct_bytes: int, rows: int) -> Tuple[int, bool]:
    """channel_row_passes (int8_cost.cpp): the K passes of a channel tile of rows rows and their L1 fit; its K
    pass follows its rows (int8_pass_quads)."""
    k_quads = ceil_div(p.k, step_k)
    quads = max(1, int8_pass_quads(q, k_quads, t.pass_cols, rows, t.mr))
    return ceil_div(k_quads, quads), (t.pass_cols + t.mr) * quads * step_k * 100 <= l1_pct_bytes


def tile_terms(q: Any, p: Any, uarch: Any, hp: Dict[str, Any], schema: Any, inputs: TileInputs) -> Optional[TileTerms]:
    """native_int8_tile_terms: the INT8 tile's calls of its widest allowed width at their rows per call (None
    below one row: the model does not price the plan), the columns of one K pass, the int8_l2_pct share of L2,
    a step at the latency over the accumulator sets of the INT8 kernels (int8_kernel_sets); the group class's
    groups of the weight and the L1 fit of the calls' columns and rows over all of K, the channel class's K
    passes by the rows of each tile (channel_row_passes)."""
    slab_cols = int8_wide_col_width(q, q.nr)
    mr = int8_wide_call_rows(q, slab_cols // VECTOR_COLS)
    if mr < 1:
        return None
    pass_cols = int8_pass_cols(q)
    l2_share = float(uarch.l2_bytes) * hp["int8_l2_pct"] / 100.0
    if schema.route(p).cls != "group":
        return TileTerms(slab_cols, pass_cols, mr, l2_share=l2_share, kernel_sets=int8_kernel_sets,
                         row_passes=channel_row_passes)
    gs = p.group if p.group > 0 else p.k
    l1_fit = (pass_cols * inputs.wei_bytes + mr * inputs.src_bytes) * p.k * 100 <= float(inputs.l1_pct_bytes)
    return TileTerms(slab_cols, pass_cols, mr, groups=ceil_div(p.k, max(1, gs)), l1_fit=l1_fit, l2_share=l2_share,
                     kernel_sets=int8_kernel_sets)


def int8_plan_line_head(q: Plan, p: Problem, out: Dict[str, str]) -> None:
    """The fields of the INT8 tile of the line (plan_line_tile) every INT8 and INT4 plan prints: its rows per
    call, call widths, the mode a call that quantizes its source took (dq_taken) and, for other than per-channel
    scales, its scheme."""
    out["int8_rows"] = "%d/%d" % (q.int8_rows_nv1, q.int8_rows_nv2)
    out["int8_cw"] = "/".join(str(w) for w in cw_widths(q.int8_cw_mask))
    if p.dynamic and p.src in ("bf16", "f32"):
        out["int8_dq"] = dq_taken(q, p)
    if p.int8_scheme != "per_channel":
        out["int8_scheme"] = p.int8_scheme


def plan_line_tile(q: Plan, p: Problem, out: Dict[str, str]) -> None:
    """native_int8_plan_line_tile: the common fields and, per channel, the rows of the plan's wide calls and
    the u8 view of an s8 source (each where the plan has it), then the K pass of the tile."""
    int8_plan_line_head(q, p, out)
    if p.int8_scheme == "per_channel":
        if q.int8_wide_rows > 0:
            out["int8_wide"] = str(q.int8_wide_rows)
        if q.int8_src_u8:
            out["int8_src"] = "u8"
        out["int8_pass"] = str(q.int8_pass_quads) if q.int8_pass_quads > 0 else "rule"


def int8_widths(q: Plan) -> List[int]:
    """The INT8 call widths of one nr-wide tile, left to right (a gated call's plan, whose tiles pair, has no
    wide calls)."""
    out, rem = [], q.nr
    while rem > 0:
        w = int8_wide_col_width(q, rem)
        out.append(w)
        rem -= w
    return out


def int8_turn_runs(q: Plan, p: Problem, paired: bool) -> List[Tuple[int, int, int]]:
    """(call width, calls, K pass columns) of each run of calls of the INT8 tiles of q that take each
    K pass (or batch of groups) and row call in turn (int8_block, native_int8_calls_in_turn): every
    call of a tile of several slabs, else one, in a tile the pairing widened (paired_wider), a tile of
    one slab and the tail tile (compute_int8_tail_tile: the columns past the last whole tile, rounded
    up to 16).  A 32-column call whose second 16 columns are not the next 16 of its pack block (on
    tiles paired at 32, the up run) takes the cache sets of twice its width (native_int8_channel_pass_cols).
    Distinct runs, sorted."""
    def col(n0: int, nr: int, t: int) -> int:
        # native_weight_view_t::tile_col: a paired tile holds runs of 16 columns of each half.
        if not paired:
            return n0 + t
        half = nr // 2
        return n0 // 2 + t if t < half else p.n // 2 + n0 // 2 + t - half

    def runs(n0: int, nr: int, tail: bool) -> List[Tuple[int, int, int]]:
        # A wide call takes two whole adjacent blocks of a plain tile below the weight's N; a paired or a tail
        # tile takes calls inside one block.
        width = int8_col_width if tail or paired else int8_wide_col_width
        calls = 1 if tail or q.paired_wider or nr <= cm.SLAB_COLS["int8"] else nr // width(q, nr)
        out, c = [], 0
        while c < nr:
            cw = width(q, nr - c)
            cols = 0
            for t in range(c, c + calls * cw, cw):
                p0 = col(n0, nr, t)
                p1 = col(n0, nr, t + 16) if paired and cw == 32 else p0 + 16
                cols += 2 * cw if cw == 32 and (p1 != p0 + 16 or p0 % p.pack_nr) else cw
            out.append((cw, calls, cols))
            c += calls * cw
        return out

    whole = p.n // q.nr
    # Which calls read apart repeats every 2 * pack_nr columns of the tiles.
    period = 2 * p.pack_nr // gcd(q.nr, 2 * p.pack_nr)
    found = {r for t in range(min(whole, period)) for r in runs(t * q.nr, q.nr, False)}
    if p.n % q.nr:
        found.update(runs(whole * q.nr, ceil_div(p.n % q.nr, 16) * 16, True))
    return sorted(found)


def signature(q: Plan, p: Problem, paired: bool, row_groups: bool) -> List[Any]:
    """The INT8 tile's part of a plan's signature (effective_signature): its call widths and the rows of each
    width's calls it takes; the K passes of a per-channel tile (its pin, the budget of row groups of several
    calls, else the quads of each run of calls in turn of each row block, int8_turn_runs), the batch budget
    of a group tile past one row call; of a per-channel tile the u8 view of an s8 source; the order of the
    calls of a tile once a call takes more than one row call or K pass, the direct store and the bias of the
    dequantization where the epilogue reads them, the source copy, and where a tile region quantizes the source
    (Plan.int8_dq)."""
    widths = int8_widths(q)
    runs = int8_turn_runs(q, p, paired)
    used = sorted({w for w, _, _ in runs})
    rows_max = p.m if row_groups else q.mb
    sig: List[Any] = [tuple(widths), tuple(min(int8_wide_call_rows(q, w // 16), rows_max) for w in used)]
    k_quads = ceil_div(p.k, 4)
    multi_call = any(rows_max > int8_wide_call_rows(q, w // 16) for w in used)
    if p.int8_scheme == "per_channel":
        if q.int8_pass_quads > 0:
            sig.append(("quads", min(q.int8_pass_quads, k_quads)))
        elif row_groups:
            sig.append(("budget", q.int8_pass_budget) if multi_call else ("whole",))
        else:
            last = p.m - (q.m_blocks - 1) * q.mb
            sig.append(("passes",) + tuple(
                int8_pass_quads(q, k_quads, cols, r, int8_wide_call_rows(q, w // 16))
                for w, _, cols in runs for r in sorted({q.mb, last})))
    else:
        # The group tiles batch their groups by the pass budget only past one row call.
        sig.append(("budget", q.int8_pass_budget) if multi_call else ("whole",))
    if p.int8_scheme == "per_channel" and not q.gemv:
        # The tiles read an s8 source as u8 (a u8 source is read as it is).
        if q.int8_src_u8 and p.src != "u8":
            sig.append(("u8",))
    if multi_call or (p.int8_scheme == "per_channel" and 0 < q.int8_pass_quads < k_quads):
        sig.append(("in_turn",) + tuple(calls for _, calls, _ in runs))
    if p.epilogue == "store" and p.dst in ("bf16", "f32", "f16"):
        sig.append(("direct", q.int8_direct_store))
    if p.has_bias and p.epilogue == "store" and p.int8_scheme == "per_channel":
        sig.append(("dequant_bias", q.int8_bias_in_dequant))
    # A call whose tile region quantizes its source reads it in place: no copy, but of a gated call's rows.
    if paired or dq_taken(q, p) == "separate":
        sig += [q.copy_block, p.m * p.k >= q.copy_par_min]
    if dq_taken(q, p) != "separate":
        sig.append(("dq", dq_taken(q, p)))
    return sig


def features(q: Plan, p: Problem) -> Dict[str, float]:
    """The INT8 tile's part of a plan's features (plan_features): its K passes of int8_pass_quads, its calls a
    tile over its call widths at their rows, its pass budget."""
    k_passes = ceil_div(ceil_div(p.k, 4), q.int8_pass_quads) if q.int8_pass_quads > 0 else 1
    calls = sum(ceil_div(min(q.mb, p.m), max(1, int8_wide_call_rows(q, w // 16))) for w in int8_widths(q))
    return {"k_passes": float(k_passes), "calls_per_tile": float(calls), "pass_budget": float(q.int8_pass_budget)}


def int8_kc_values(p: Problem, schema: Any) -> List[int]:
    return [v for v in (256, 512, 1024, 2048) if v < p.k]


def int8_dq_fuse_max_m_values(p: Problem, schema: Any) -> List[int]:
    """No call's region quantizes its source, or the problem's does at its rows, past the rule's too."""
    return [0, p.m]


# The values the search tries for the keys: lists, or rules of the problem.  The blocks rule takes calls
# from int8_blocks_min_m 1 at every M.  The wide calls and the u8 view: off and on at every M; the requests of
# later blocks: none, and from fewer and more row calls than the rule's.  The quantization of the source: each
# mode, and none or the problem's rows.
SEARCH_VALUES: Dict[str, Any] = {
    "int8_mr": [4, 6, 8], "int8_cw": [[32, 16], [16]], "int8_l2_pct": [25, 100, 200], "int8_kc": int8_kc_values,
    "direct_store": [False], "bias_in_dequant": [False], "int8_copy_par_min": [0, 1 << 40],
    "int8_blocks_min_m": [1], "cm_int8_l1_pct": [50, 100],
    "int8_wide_min_m": [0, 1], "int8_u8_src": [0, 1],
    "int8_dq_fuse": [0, 1, 2], "int8_dq_fuse_max_m": int8_dq_fuse_max_m_values,
}

# The keys of the wide calls, the u8 view, the quantization of the source in the tile region and the requests came
# after the draw's places were given: they take no place and draw from the family's own stream.
CASE_KEYS = {"rule": ((17, "int8_blocks_min_m", ["1", "1024", "3072", "8192"]),
                      (None, "int8_dq_fuse", ["-1", "0", "1", "2"]),
                      (None, "int8_dq_fuse_max_m", ["-1", "0", "2", "16", "64", "128", "4096"])),
             "cost": ((22, "cm_int8_l1_pct", ["0", "50", "100", "200"]),),
             "pin": ((17, "int8_mr", ["1", "5", "12"]), (18, "int8_cw", ["16", "32/16"]),
                     (19, "int8_l2_pct", ["1", "50", "1000"]), (20, "int8_kc", ["4", "64", "1024"]),
                     (None, "int8_wide_min_m", ["-1", "0", "1", "32", "100", "4096"]),
                     (None, "int8_u8_src", ["-1", "0", "1"]))}

# The items of the machine model its rules read (its flag, WIDE_DOT), which the cases of the family and of the
# families that build on it set: (item, percent of the cases that set it, values as ZENDNNL_MATMUL_NATIVE_UARCH
# takes them), drawn from the family's own stream after its keys without a place.  A case that sets none plans on
# the model's default, a machine without the item.
CASE_MODEL = ((WIDE_DOT, 33, ["1"]),)

# The plan-line fields its hooks write besides the core's (LOG_PLAN_FIELDS).
LOG_FIELDS = ("int8_rows", "int8_cw", "int8_dq", "int8_wide", "int8_src", "int8_scheme", "int8_pass")


# The rules of the INT8 tile over a weight stored as s4 (the INT4 kernels, int8_s4_plan.cpp), which each family that
# plans such a weight (int4, and the GGML formats stored as s4) calls with the values of its own keys.
# Row blocks the cost model weighs for a single s4 row block: 2 to this.
S4_ROW_BLOCKS = 4
# The batch share of L1 of the built-in rule where the weight fits the L2 of the plan's threads and the source rows
# of its row block fit one L2 (the group span keeps whole a slab of up to twice the budget: at half of L1 only a slab
# that fits L1 runs whole), and otherwise: a thread whose share of the weight exceeds its L2 is paced by the weight
# stream, and source rows over L2 are read again from L3 by each of a thread's column tiles, in runs of one batch's
# K; a slab of up to 2.5 L1 runs whole from L2.
S4_FIT_L1_PCT = 50
S4_STREAM_L1_PCT = 125


def s4_batch_l1_pct(c: PlanCtx, q: Plan, l1_pct: int) -> int:
    """int4_batch_l1_pct of int8_s4_plan.cpp: the share of L1 the batches of the s4 plan q's groups take in a plan
    of at most decode_m rows: l1_pct, or at -1 S4_FIT_L1_PCT where the weight fits the L2 caches of q's workers
    (plan_l2_caches) and the source rows of its row block fit one L2, else S4_STREAM_L1_PCT."""
    if l1_pct >= 0:
        return l1_pct
    p, uarch, hp = c.p, c.uarch, c.hp
    weight = int(float(p.plan_n) * p.k * c.wei_esz)
    fits = (weight <= uarch.l2_bytes * plan_l2_caches(q, c.machine, p.threads, hp)
            and q.mb * p.k * c.esz <= uarch.l2_bytes)
    return S4_FIT_L1_PCT if fits else S4_STREAM_L1_PCT


def int8_s4_fields(c: PlanCtx, q: Plan, l1_pct: int) -> None:
    """native_int8_s4_fields: the later row calls of an s4 tile read each batch of its groups again: in a plan of
    at most decode_m rows, batches of the l1_pct share of L1 (s4_batch_l1_pct).  The copy threshold of the INT8
    tile."""
    pct = s4_batch_l1_pct(c, q, l1_pct) if c.p.m <= c.hp["decode_m"] else 0
    if pct > 0:
        q.int8_pass_budget = min(q.int8_pass_budget, c.uarch.l1d_bytes * pct // 100)
    q.copy_par_min = c.hp["int8_copy_par_min"]


def s4_row_block_plan(c: PlanCtx, q: Plan, cm_min_m: int) -> Plan:
    """int4_model_plan of int8_s4_plan.cpp: the cost model's plan for the rules' plan q of the INT4 kernels: M
    blocks of ceil(M / b) rows, b 2 to S4_ROW_BLOCKS, for a single row block of cm_min_m rows or more whose slice
    does not divide its column tiles over the threads.  The model's tile is that of the format's per-group route:
    the plans of a weight of one group are weighed at its rows per call and keep their own."""
    p, uarch, hp, schema = c.p, c.uarch, c.hp, c.schema
    if (cm_min_m <= 0 or p.m < cm_min_m or hp["mb"] != 0 or hp["col_groups"] >= 0
            or hp["schedule"] != "auto" or q.nr < MAX_TILE_COLS or q.m_blocks != 1 or q.col_groups != 0
            or q.unit_tiles != 0 or q.n_tiles < q.threads or q.n_tiles % q.threads == 0):
        return q

    group = schema.route_of(p.dtype, "per_group")

    def cost(r: Plan) -> float:
        r = replace(r, int8_rows_nv1=min(r.int8_rows_nv1, schema.route_max_mr(group, 1)),
                    int8_rows_nv2=min(r.int8_rows_nv2, schema.route_max_mr(group, 2)))
        return cm.plan_cost(r, p, uarch, hp, schema).cycles

    base = cost(q)
    if not base > 0:
        return q
    best, bound = q, gain_bound_cycles(base, hp)
    for b in range(2, S4_ROW_BLOCKS + 1):
        mb = ceil_div(p.m, b)
        if mb < hp["tile_rows"]:
            break
        r = rules_plan(p, uarch, dict(hp, mb=mb), schema)
        if r.m_blocks < 2 or validate_plan(r, p, schema) is not None:
            continue
        cycles = cost(r)
        if cycles < bound:
            best, bound = r, cycles
    return best


def int4_pass_quads(q: Any, group_quads: int, cw: int, rows: int, max_mr: int) -> int:
    """native_int4_pass_quads: quads per K pass of the one group of an s4 tile."""
    quad_bytes = 2 * cw + 4 * max_mr
    budget = q.int8_pass_budget
    if rows <= max_mr or group_quads * quad_bytes <= budget:
        return group_quads
    per = max(2, budget // quad_bytes)
    passes = ceil_div(group_quads, per)
    quads = ceil_div(group_quads, passes)
    return min(group_quads, (quads + 1) & ~1)


def s4_group_passes(c: PlanCtx, q: Plan) -> Plan:
    """int4_group_passes of int8_s4_plan.cpp: the cost model's pass budget for the s4 plan q of one group over K
    whose row blocks take K passes at its budget: the int8_l2_pct share of L2."""
    p = c.p
    if p.group < p.k:
        return q
    cw = int8_col_width(q, q.nr)
    rows = int8_call_rows(q, cw // 16)
    quads = ceil_div(p.k, 4)
    if rows < 1 or int4_pass_quads(q, quads, int8_pass_cols(q), q.mb, rows) >= quads:
        return q
    return replace(q, int8_pass_budget=max(q.int8_pass_budget, c.uarch.l2_bytes * c.hp["int8_l2_pct"] // 100))


def int8_s4_model_plan(c: PlanCtx, q: Plan, cm_min_m: int) -> Plan:
    """native_int8_s4_model_plan: the K passes of one group (s4_group_passes) of the row blocks' plan
    (s4_row_block_plan) from cm_min_m rows."""
    return s4_group_passes(c, s4_row_block_plan(c, q, cm_min_m))


def int8_tile_family_plan() -> FamilyPlan:
    """native_int8_tile_family_plan: the row of a family of the INT8 tile (the INT8 and the INT4 rows): its
    schedule terms and cost terms, and the tuner's signature and features of the tile."""
    return FamilyPlan(tall_cols=0, row_groups_any_team=False, alias_rows=False, schedule_terms=schedule_terms,
                      tile_terms=tile_terms, signature=signature, features=features)


PLANS = {"int8": int8_tile_family_plan()._replace(tile_cols=tile_cols, fields=fields, model_plan=model_plan,
                                                  validate=validate, plan_line_tile=plan_line_tile)}
