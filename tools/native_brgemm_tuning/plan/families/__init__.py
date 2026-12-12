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
"""The family modules of the plan mirror, one per data type (the library's matmul_native/brgemm/families/):
bf16, f32, f16 (the F16 and the F16_PH kernels), int8 (per-channel and per-group scales) and int4, then the families
of the GGML formats (ggml/), q4_0, q8_0 and q4_k, each on the kernels of its storage format.

Each module gives its rows of the core's table (PLANS: a FamilyPlan by kernel kind), the families it builds on
(BUILDS_ON: it takes their keys and some of their rules), the keys of its table (KEYS; AUTO those of an auto value,
SWITCHES its rule switches, RULE_OFF the value that leaves out the rule of a build without the key), the
values the search tries for its keys (SEARCH_VALUES: a list, or a rule of the problem and the schema) and the
keys the cases of tests/plan_cases.py set (CASE_KEYS: by table of the draw, "rule", "cost" or "pin", entries of
(place in the draw, key, values in the override grammar); a key added later takes the place None and draws
from the family's own stream, which no other family's cases read).  A module whose rules read an item of the
machine model also gives the items its cases set (CASE_MODEL: (item, percent of the cases, values), drawn from
the same stream), and a module whose library module declares a flag of the machine model gives its name (FLAGS),
which its cases set.
"""

from . import bf16, f16, f32, int4, int8
from .ggml import q4_0, q4_k, q8_0

MODULES = (bf16, f32, f16, int8, int4, q4_0, q8_0, q4_k)
# The flags of the machine model the family modules declare (the library's kNativeUarchFlags), in module order.
FLAGS = tuple(f for m in MODULES for f in getattr(m, "FLAGS", ()))
