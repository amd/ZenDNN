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
its checks of the tile and its part of a plan's signature): the INT8 tile's rules of an s4 weight at its keys (the
pass budget of its batches of groups; its model plan, row blocks then the K passes of one group:
int8.int8_s4_fields and int8.int8_s4_model_plan, which the GGML formats stored as s4 call at keys of their own),
its checks' text and its fields of the plan line."""

from typing import Any, Dict, Optional

from ...problems import Problem
from ..core import Plan, PlanCtx
from . import int8

KEYS = ("int4_l1_pct", "cm_int4_min_m")
AUTO = ("int4_l1_pct",)
SWITCHES = ()
RULE_OFF: Dict[str, Any] = {"int4_l1_pct": 0, "cm_int4_min_m": 0}
BUILDS_ON = ("int8",)

# The rules of the INT8 tile over an s4 weight are the INT8 module's (int8.int8_s4_*), which int4 calls with its keys.
int4_pass_quads = int8.int4_pass_quads


def fields(c: PlanCtx, q: Plan) -> None:
    """native_int4_fields: the batches of an s4 tile's groups at int4_l1_pct and the copy threshold of the INT8
    tile (int8.int8_s4_fields)."""
    int8.int8_s4_fields(c, q, c.hp["int4_l1_pct"])


def model_plan(c: PlanCtx, q: Plan) -> Plan:
    """native_int4_model_plan: int8.int8_s4_model_plan at cm_int4_min_m."""
    return int8.int8_s4_model_plan(c, q, c.hp["cm_int4_min_m"])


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
