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
"""The F16 family: the F16 kernels, over a source widened to f32, and the F16_PH kernels, which multiply-add
in f16.  An f16 call takes the core's rules of the rows routes; the F16_PH kernels add their widest tile (64
columns from f16_wide_min_m rows) and their GEMV kernels, and both the kernels field of the plan line."""

from typing import Any, Dict

from ...problems import Problem
from ..core import MAX_TILE_COLS, FamilyPlan, Plan, PlanCtx, RowsReasons, pack_tile_cols, rows_plan_line_pass

KEYS = ("f16_wide_min_m",)
AUTO = ()
SWITCHES = ()
RULE_OFF: Dict[str, Any] = {"f16_wide_min_m": (1 << 31) - 1}
BUILDS_ON = ()


def f16_ph_tile_cols(c: PlanCtx) -> int:
    """native_f16_ph_tile_cols: the widest F16_PH tile without a pinned nr: 64 columns from f16_wide_min_m rows
    where N is whole tiles of 64 of packs of 32, else the core's pack_tile_cols."""
    p = c.p
    if p.m >= c.hp["f16_wide_min_m"] and p.pack_nr == MAX_TILE_COLS and p.plan_n % 64 == 0:
        return 2 * MAX_TILE_COLS
    return pack_tile_cols(c)


def f16_ph_gemv_kernels(schema: Any) -> bool:
    """native_f16_ph_gemv_kernels: whether the build has the F16_PH GEMV kernels, which it builds with the F16_PH
    tile kernels: whether the schema's registry has F16_PH kernels."""
    return any(k.kind == "f16_ph" for k in schema.kernels)


def plan_line_pass(q: Plan, p: Problem, out: Dict[str, str]) -> None:
    """The K pass of the line of an f16 call's plan and its kernels: kc and kernels, f16 or f16_ph."""
    rows_plan_line_pass(q, p, out)
    out["kernels"] = "f16_ph" if q.kind == "f16_ph" else "f16"


# The F16_PH wide-tile rule takes calls from these Ms: 1 turns it on at every M, 2^30 off.
SEARCH_VALUES: Dict[str, Any] = {"f16_wide_min_m": [1, 64, 1 << 30]}

CASE_KEYS = {"rule": ((12, "f16_wide_min_m", ["1", "64", "192", "1024", "1073741824"]),)}

# The plan-line fields its hooks write besides the core's (LOG_PLAN_FIELDS).
LOG_FIELDS = ("kernels",)

PLANS = {"f16": FamilyPlan(tall_cols=32, row_groups_any_team=False, alias_rows=False, plan_line_pass=plan_line_pass,
                           rows_reasons=RowsReasons("no F16 kernel for every row count 1 .. {mr} at nr {nr}",
                                                    "kc is below 1")),
         "f16_ph": FamilyPlan(tall_cols=32, row_groups_any_team=False, alias_rows=True, tile_cols=f16_ph_tile_cols,
                              gemv_kernels=f16_ph_gemv_kernels, plan_line_pass=plan_line_pass,
                              rows_reasons=RowsReasons("no F16_PH kernel for every row count 1 .. {mr} at nr {nr}",
                                                       "kc is below 1",
                                                       "kc={kc} is below K and not a whole number of F16_PH blocks"))}
