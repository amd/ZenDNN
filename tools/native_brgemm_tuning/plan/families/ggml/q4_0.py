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
"""The Q4_0 family: the GGML Q4_0 format, stored as s4, on the INT8 tile and the INT4 kernels.  It builds on the
INT8 tile (its keys, schedule terms, terms of the cost model and checks) and runs the INT8 module's rules of an s4
weight (int8.s4_*) at the values of its own keys, q4_0_l1_pct and cm_q4_0_min_m; the plan line takes the INT4
kernels' fields."""

from typing import Any, Dict, Optional

from ....problems import Problem
from ...core import Plan, PlanCtx
from .. import int8

KEYS = ("q4_0_l1_pct", "cm_q4_0_min_m")
AUTO = ("q4_0_l1_pct",)
SWITCHES = ()
RULE_OFF: Dict[str, Any] = {"q4_0_l1_pct": 0, "cm_q4_0_min_m": 0}
BUILDS_ON = ("int8",)


def fields(c: PlanCtx, q: Plan) -> None:
    """native_q4_0_fields: the batches of the groups at q4_0_l1_pct and the copy threshold of the INT8 tile."""
    int8.int8_s4_fields(c, q, c.hp["q4_0_l1_pct"])


def model_plan(c: PlanCtx, q: Plan) -> Plan:
    """native_q4_0_model_plan: int8.int8_s4_model_plan at cm_q4_0_min_m."""
    return int8.int8_s4_model_plan(c, q, c.hp["cm_q4_0_min_m"])


def validate(q: Plan, p: Problem, schema: Any) -> Optional[str]:
    """native_q4_0_validate: the INT8 tile's checks (int8.int8_tile_misfit), of the INT4 kernels."""
    return int8.int8_tile_misfit(q, p, schema, "no INT4 kernel for %d rows per call at width %d (the kernels of "
                                               "one group over K, or the group kernels)")


# The values the search tries for the keys: those of int4's keys.
SEARCH_VALUES: Dict[str, Any] = {"q4_0_l1_pct": [0, 50, 125, 250], "cm_q4_0_min_m": [0, 16, 128]}

# Keys added after the draw: each from the family's own stream.
CASE_KEYS = {"rule": ((None, "q4_0_l1_pct", ["0", "50", "125", "400"]),),
             "cost": ((None, "cm_q4_0_min_m", ["0", "1", "16", "48", "1024"]),)}

# The plan line takes the INT4 kernels' fields (int4.LOG_FIELDS).
LOG_FIELDS = ()

PLANS = {"q4_0": int8.int8_tile_family_plan()._replace(fields=fields, model_plan=model_plan, validate=validate)}
