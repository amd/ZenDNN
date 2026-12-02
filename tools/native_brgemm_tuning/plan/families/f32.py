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
"""The FP32 family: no planning rule of its own.  An f32 call takes the core's rules of the rows routes with
its element size (its row of the table holds the core's steps), its route is not priced by the cost model,
and it has no keys of its own."""

from typing import Any, Dict

from ..core import FamilyPlan, RowsReasons, rows_plan_line_pass

KEYS = ()
AUTO = ()
SWITCHES = ()
RULE_OFF: Dict[str, Any] = {}
BUILDS_ON = ()

SEARCH_VALUES: Dict[str, Any] = {}

CASE_KEYS: Dict[str, Any] = {}

# The plan-line fields its hooks write besides the core's (LOG_PLAN_FIELDS).
LOG_FIELDS = ()

PLANS = {"f32": FamilyPlan(tall_cols=32, row_groups_any_team=False, alias_rows=True,
                           plan_line_pass=rows_plan_line_pass,
                           rows_reasons=RowsReasons("no FP32 kernel for every row count 1 .. {mr} at nr {nr}",
                                                    "kc is below 1"))}
