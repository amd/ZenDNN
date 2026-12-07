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
"""The INT4 family: the INT4 tile of s4 weights (the group kernels, and the kernels of one group over K), which
builds on the INT8 tile (it reads the INT8 tile's keys and takes its schedule terms, its terms of the cost model,
its checks of the tile and its part of a plan's signature): the pass budget of its batches of groups
(int4_batch_l1_pct), the quads of a K pass of its one group (int4_pass_quads), its model plan (row blocks, then
the K passes of one group), its checks' text and its fields of the plan line."""

from dataclasses import replace
from typing import Any, Dict, Optional

from ... import cost as cm
from ...cost import ceil_div
from ...problems import Problem
from ..core import MAX_TILE_COLS, Plan, PlanCtx, gain_bound_cycles, plan_l2_caches, rules_plan, validate_plan
from . import int8
from .int8 import int8_call_rows, int8_col_width, int8_pass_cols

KEYS = ("int4_l1_pct", "cm_int4_min_m")
AUTO = ("int4_l1_pct",)
SWITCHES = ()
RULE_OFF: Dict[str, Any] = {"int4_l1_pct": 0, "cm_int4_min_m": 0}
BUILDS_ON = ("int8",)

# Row blocks the cost model weighs for a single s4 row block: 2 to this.
ROW_BLOCKS = 4
# int4_l1_pct of the built-in rule where the weight fits the L2 of the plan's threads and the source rows of its
# row block fit one L2 (the group span keeps whole a slab of up to twice the budget: at half of L1 only a slab that
# fits L1 runs whole), and otherwise: a thread whose share of the weight exceeds its L2 is paced by the weight
# stream, and source rows over L2 are read again from L3 by each of a thread's column tiles, in runs of one batch's
# K; a slab of up to 2.5 L1 runs whole from L2.
FIT_L1_PCT = 50
STREAM_L1_PCT = 125


def int4_batch_l1_pct(c: PlanCtx, q: Plan) -> int:
    """int4_batch_l1_pct: the share of L1 the batches of the s4 plan q's groups take in a plan of at most
    decode_m rows: int4_l1_pct, or at -1 FIT_L1_PCT where the weight fits the L2 caches of q's workers
    (plan_l2_caches) and the source rows of its row block fit one L2, else STREAM_L1_PCT."""
    hp = c.hp
    if hp["int4_l1_pct"] >= 0:
        return hp["int4_l1_pct"]
    p, uarch = c.p, c.uarch
    weight = int(float(p.plan_n) * p.k * c.wei_esz)
    fits = (weight <= uarch.l2_bytes * plan_l2_caches(q, c.machine, p.threads, hp)
            and q.mb * p.k * c.esz <= uarch.l2_bytes)
    return FIT_L1_PCT if fits else STREAM_L1_PCT


def fields(c: PlanCtx, q: Plan) -> None:
    """native_int4_fields: the later row calls of an s4 tile read each batch of its groups again: in a plan of
    at most decode_m rows, batches of the int4_l1_pct share of L1 (int4_batch_l1_pct).  The copy threshold of
    the INT8 tile."""
    l1_pct = int4_batch_l1_pct(c, q) if c.p.m <= c.hp["decode_m"] else 0
    if l1_pct > 0:
        q.int8_pass_budget = min(q.int8_pass_budget, c.uarch.l1d_bytes * l1_pct // 100)
    q.copy_par_min = c.hp["int8_copy_par_min"]


def row_block_plan(c: PlanCtx, q: Plan) -> Plan:
    """The cost model's plan for the rules' plan q of the INT4 kernels: M blocks of ceil(M / b) rows, b 2 to
    ROW_BLOCKS, for a single row block whose slice does not divide its column tiles over the threads.  The
    model's tile is that of the format's per-group route: the plans of a weight of one group are weighed at
    its rows per call and keep their own."""
    p, uarch, hp, schema = c.p, c.uarch, c.hp, c.schema
    if (hp["cm_int4_min_m"] <= 0 or p.m < hp["cm_int4_min_m"] or hp["mb"] != 0 or hp["col_groups"] >= 0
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
    for b in range(2, ROW_BLOCKS + 1):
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


def group_passes(c: PlanCtx, q: Plan) -> Plan:
    """The cost model's pass budget for the s4 plan q of one group over K whose row blocks
    take K passes at its budget: the int8_l2_pct share of L2."""
    p = c.p
    if p.group < p.k:
        return q
    cw = int8_col_width(q, q.nr)
    rows = int8_call_rows(q, cw // 16)
    quads = ceil_div(p.k, 4)
    if rows < 1 or int4_pass_quads(q, quads, int8_pass_cols(q), q.mb, rows) >= quads:
        return q
    return replace(q, int8_pass_budget=max(q.int8_pass_budget, c.uarch.l2_bytes * c.hp["int8_l2_pct"] // 100))


def model_plan(c: PlanCtx, q: Plan) -> Plan:
    """native_int4_model_plan: the K passes of one group (group_passes) of the row blocks' plan
    (row_block_plan)."""
    return group_passes(c, row_block_plan(c, q))


def validate(q: Plan, p: Problem, schema: Any) -> Optional[str]:
    """native_int4_validate: the INT8 tile's checks (int8.int8_tile_misfit), of the INT4 kernels."""
    return int8.int8_tile_misfit(q, p, schema, "no INT4 kernel for %d rows per call at width %d (the kernels of "
                                               "one group over K, or the group kernels)")


def plan_line_tile(q: Plan, p: Problem, out: Dict[str, str]) -> None:
    """native_int4_plan_line_tile: the INT8 tile's common fields, then the group size and the pass budget."""
    int8.int8_plan_line_head(q, p, out)
    out["gs"] = str(p.group)
    out["pass_budget"] = str(q.int8_pass_budget)


# The values the search tries for the keys.  int4_l1_pct: both shares of the built-in rule, so that the one it
# does not take is searched, the L2 share (0) and a wider one.
SEARCH_VALUES: Dict[str, Any] = {"int4_l1_pct": [0, 50, 125, 250], "cm_int4_min_m": [0, 16, 128]}

CASE_KEYS = {"rule": ((18, "int4_l1_pct", ["0", "50", "125", "400"]),),
             "cost": ((23, "cm_int4_min_m", ["0", "1", "16", "48", "1024"]),)}

# The plan-line fields its hooks write besides the core's and the INT8 tile's (LOG_PLAN_FIELDS).
LOG_FIELDS = ("gs", "pass_budget")

PLANS = {"int4": int8.int8_tile_family_plan()._replace(fields=fields, model_plan=model_plan, validate=validate,
                                                       plan_line_tile=plan_line_tile)}
