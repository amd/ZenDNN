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
int8_pass_cols, int8_pass_quads, cw_mask); its schedule terms (the blocks schedule of the slice from
int8_blocks_min_m rows), its fields (the INT8 form of the L1 pass, the copy threshold), its model plan (row groups,
blocks of three calls), its checks (the tile's misfit), its terms of the cost model (with the accumulator sets of
its kernels and the K passes of a channel tile by its rows), its fields of the plan line and its part of a plan's
signature (the K passes of the calls a tile takes in turn).  The int4 family builds on them."""

from math import gcd
from typing import Any, Dict, List, Optional, Tuple

from ... import cost as cm
from ...cost import SLAB_COLS, TileInputs, TileTerms, ceil_div
from ...problems import Problem
from ...schema import route_scheme
from ..core import (MAX_CALL_ROWS, MAX_TILE_COLS, FamilyPlan, Plan, PlanCtx, ScheduleTerms, fit_pass_k,
                    gain_bound_cycles, groups_traffic_holds, l1_pass_pct, l1_pass_rows, row_groups_split,
                    rules_plan, short_tall_pass, validate_plan)

KEYS = ("int8_mr", "int8_cw", "int8_l2_pct", "int8_kc", "direct_store", "bias_in_dequant", "int8_copy_par_min",
        "int8_blocks_min_m", "cm_int8_l1_pct")
AUTO = ("int8_kc", "int8_blocks_min_m")
SWITCHES = ()
RULE_OFF: Dict[str, Any] = {}
BUILDS_ON = ()

CW_BITS = {16: 1, 32: 2}
# Columns of one vector of an INT8 call (native_int8_call_rows' nv).
VECTOR_COLS = 16
# kInt8BlocksMinM: the rows from which an INT8 plan at int8_blocks_min_m -1 takes the blocks schedule where
# the tile's B slab over all of K fills L1 and the L3 domain is not wide; half as many rows more otherwise.
BLOCKS_MIN_M = 2048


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


def int8_pass_cols(q: Any) -> int:
    """native_int8_pass_cols: the columns of one K pass of an INT8 tile, its call width or, for
    a tile of several slabs, whose calls take each row call in turn, paired or not, the tile's,
    unless the pairing widened the plan's tiles."""
    return q.nr if q.nr > SLAB_COLS.get(q.kind, 32) and not q.paired_wider else int8_col_width(q, q.nr)


def int8_call_rows(q: Any, nv: int) -> int:
    """native_int8_call_rows."""
    return q.int8_rows_nv2 if nv == 2 else q.int8_rows_nv1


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


def int8_plan_defaults(c: PlanCtx, q: Plan) -> None:
    """native_int8_plan_defaults: the INT8 tile's fields every plan of the rules carries, which the core sets
    before the family's fields (a plan of rows calls does not read them): the rows per call of the route's
    kernels at most int8_mr, the widths, the pass budget of the int8_l2_pct share of L2, the pinned K pass,
    the direct store, the bias placement and the scheme."""
    hp, route = c.hp, c.route
    q.int8_rows_nv1 = min(hp["int8_mr"], c.schema.route_max_mr(route, 1))
    q.int8_rows_nv2 = min(hp["int8_mr"], c.schema.route_max_mr(route, 2))
    q.int8_cw_mask = cw_mask(hp["int8_cw"])
    q.int8_pass_budget = c.uarch.l2_bytes * hp["int8_l2_pct"] // 100
    q.int8_pass_quads = min(hp["int8_kc"] // 4, ceil_div(c.p.k, 4)) if hp["int8_kc"] > 0 else 0
    q.int8_direct_store = bool(hp["direct_store"])
    q.int8_bias_in_dequant = bool(hp["bias_in_dequant"])
    q.int8_scheme = c.p.int8_scheme


def fields(c: PlanCtx, q: Plan) -> None:
    """native_int8_fields: the INT8 form of the L1 pass, at the tile's pass width and rows per call;
    equal passes in whole quads, a taller single row block's only where the L3 domain is not wide.  Only
    the per-channel tile reads it.  The copy threshold of the INT8 tile."""
    p, uarch, hp = c.p, c.uarch, c.hp
    k = p.k
    if c.route.cls != "group" and hp["int8_kc"] == 0 and c.on.l1_pass and q.nr > 0:
        cw = int8_col_width(q, q.nr)
        rows = int8_call_rows(q, cw // 16)
        if (l1_pass_rows(q, hp, rows, q.mb, c.single_block)
                and (q.mb <= hp["l1_pass_max_mb"] or not c.machine.wide_domain)):
            pass_cols = int8_pass_cols(q)
            per_k = pass_cols + rows
            fit = fit_pass_k(p, uarch, q.threads, c.dt, q.mb, c.esz, pass_cols) if q.mb > hp["l1_pass_max_mb"] else 0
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
    cw = int8_col_width(q, q.nr)
    rows = int8_call_rows(q, cw // 16)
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
    slab_cols = int8_col_width(q, q.nr)
    mr = int8_call_rows(q, slab_cols // VECTOR_COLS)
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
    call, call widths and, for other than per-channel scales, its scheme."""
    out["int8_rows"] = "%d/%d" % (q.int8_rows_nv1, q.int8_rows_nv2)
    out["int8_cw"] = "/".join(str(w) for w in cw_widths(q.int8_cw_mask))
    if p.int8_scheme != "per_channel":
        out["int8_scheme"] = p.int8_scheme


def plan_line_tile(q: Plan, p: Problem, out: Dict[str, str]) -> None:
    """native_int8_plan_line_tile: the common fields and, per channel, the K pass of the tile."""
    int8_plan_line_head(q, p, out)
    if p.int8_scheme == "per_channel":
        out["int8_pass"] = str(q.int8_pass_quads) if q.int8_pass_quads > 0 else "rule"


def int8_widths(q: Plan) -> List[int]:
    """The INT8 call widths of one nr-wide tile, left to right."""
    out, rem = [], q.nr
    while rem > 0:
        w = int8_col_width(q, rem)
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
        calls = 1 if tail or q.paired_wider or nr <= cm.SLAB_COLS["int8"] else nr // int8_col_width(q, nr)
        out, c = [], 0
        while c < nr:
            cw = int8_col_width(q, nr - c)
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
    of a group tile past one row call; the order of the calls of a tile once a call takes more than one row
    call or K pass, the direct store and the bias of the dequantization where the epilogue reads them, and
    the source copy."""
    widths = int8_widths(q)
    runs = int8_turn_runs(q, p, paired)
    used = sorted({w for w, _, _ in runs})
    rows_max = p.m if row_groups else q.mb
    sig: List[Any] = [tuple(widths), tuple(min(int8_call_rows(q, w // 16), rows_max) for w in used)]
    k_quads = ceil_div(p.k, 4)
    multi_call = any(rows_max > int8_call_rows(q, w // 16) for w in used)
    if p.int8_scheme == "per_channel":
        if q.int8_pass_quads > 0:
            sig.append(("quads", min(q.int8_pass_quads, k_quads)))
        elif row_groups:
            sig.append(("budget", q.int8_pass_budget) if multi_call else ("whole",))
        else:
            last = p.m - (q.m_blocks - 1) * q.mb
            sig.append(("passes",) + tuple(
                int8_pass_quads(q, k_quads, cols, r, int8_call_rows(q, w // 16))
                for w, _, cols in runs for r in sorted({q.mb, last})))
    else:
        # The group tiles batch their groups by the pass budget only past one row call.
        sig.append(("budget", q.int8_pass_budget) if multi_call else ("whole",))
    if multi_call or (p.int8_scheme == "per_channel" and 0 < q.int8_pass_quads < k_quads):
        sig.append(("in_turn",) + tuple(calls for _, calls, _ in runs))
    if p.epilogue == "store" and p.dst in ("bf16", "f32", "f16"):
        sig.append(("direct", q.int8_direct_store))
    if p.has_bias and p.epilogue == "store" and p.int8_scheme == "per_channel":
        sig.append(("dequant_bias", q.int8_bias_in_dequant))
    sig += [q.copy_block, p.m * p.k >= q.copy_par_min]
    return sig


def features(q: Plan, p: Problem) -> Dict[str, float]:
    """The INT8 tile's part of a plan's features (plan_features): its K passes of int8_pass_quads, its calls a
    tile over its call widths at their rows, its pass budget."""
    k_passes = ceil_div(ceil_div(p.k, 4), q.int8_pass_quads) if q.int8_pass_quads > 0 else 1
    calls = sum(ceil_div(min(q.mb, p.m), max(1, int8_call_rows(q, w // 16))) for w in int8_widths(q))
    return {"k_passes": float(k_passes), "calls_per_tile": float(calls), "pass_budget": float(q.int8_pass_budget)}


def int8_kc_values(p: Problem, schema: Any) -> List[int]:
    return [v for v in (256, 512, 1024, 2048) if v < p.k]


# The values the search tries for the keys: lists, or rules of the problem.  The blocks rule takes calls
# from int8_blocks_min_m 1 at every M.
SEARCH_VALUES: Dict[str, Any] = {
    "int8_mr": [4, 6, 8], "int8_cw": [[32, 16], [16]], "int8_l2_pct": [25, 100, 200], "int8_kc": int8_kc_values,
    "direct_store": [False], "bias_in_dequant": [False], "int8_copy_par_min": [0, 1 << 40],
    "int8_blocks_min_m": [1], "cm_int8_l1_pct": [50, 100],
}

CASE_KEYS = {"rule": ((17, "int8_blocks_min_m", ["1", "1024", "3072", "8192"]),),
             "cost": ((22, "cm_int8_l1_pct", ["0", "50", "100", "200"]),),
             "pin": ((17, "int8_mr", ["1", "5", "12"]), (18, "int8_cw", ["16", "32/16"]),
                     (19, "int8_l2_pct", ["1", "50", "1000"]), (20, "int8_kc", ["4", "64", "1024"]))}

# The plan-line fields its hooks write besides the core's (LOG_PLAN_FIELDS).
LOG_FIELDS = ("int8_rows", "int8_cw", "int8_scheme", "int8_pass")


def int8_tile_family_plan() -> FamilyPlan:
    """native_int8_tile_family_plan: the row of a family of the INT8 tile (the INT8 and the INT4 rows): its
    schedule terms and cost terms, and the tuner's signature and features of the tile."""
    return FamilyPlan(tall_cols=0, row_groups_any_team=False, alias_rows=False, schedule_terms=schedule_terms,
                      tile_terms=tile_terms, signature=signature, features=features)


PLANS = {"int8": int8_tile_family_plan()._replace(fields=fields, model_plan=model_plan, validate=validate,
                                                  plan_line_tile=plan_line_tile)}
