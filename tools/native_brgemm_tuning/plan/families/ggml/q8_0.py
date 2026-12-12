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
"""The Q8_0 family: the GGML Q8_0 format, stored as s8, on the INT8 tile and the INT8 kernels.  It builds on the
INT8 module and takes its hooks of an s8 weight's per-group and per-channel calls; it has no keys yet, and the plan
line takes the INT8 kernels' fields."""

from typing import Any, Dict

from .. import int8

KEYS = ()
AUTO = ()
SWITCHES = ()
RULE_OFF: Dict[str, Any] = {}
BUILDS_ON = ("int8",)

SEARCH_VALUES: Dict[str, Any] = {}

CASE_KEYS: Dict[str, Any] = {}

# The plan line takes the INT8 kernels' fields (int8.LOG_FIELDS).
LOG_FIELDS = ()

# The INT8 row whole, as native_q8_0_family_plan copies it, but for its plan-line hook.
PLANS = {"q8_0": int8.PLANS["int8"]._replace(plan_line_tile=None)}
