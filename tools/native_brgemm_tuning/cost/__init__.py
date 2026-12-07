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
"""The planner's cost model (native_cost_model.cpp): the framework and the rows terms in core.py;
the INT8 tile's terms, with its kernels' accumulator sets and its K passes by rows, in the int8
family (plan/families/int8.py), the INT4 tile's pass quads in the int4 family."""

from .core import (
    DEFAULT_MEM_CYCLES, DEFAULT_STREAM_CYCLES, MAX_DOMAINS, MAX_SLAB_TILE_COLS, MIN_IPC, SLAB_COLS, UNPRICED_IPC,
    PlanCost, TileInputs, TileModel, TileTerms, ceil_div, core_streams, cost_int8, domain_cores, domain_threads,
    groups_fit_l3, link_threads, mem_cycles, model_l1_pct, places_threads_cores, plan_cost, rows_tile_terms,
    slice_skewed, stream_cycles, tall_pct, team_threads_cores, tile_inputs, tile_slab_cols, tile_terms, weight_bytes)

__all__ = [
    "DEFAULT_MEM_CYCLES", "DEFAULT_STREAM_CYCLES", "MAX_DOMAINS", "MAX_SLAB_TILE_COLS", "MIN_IPC", "SLAB_COLS",
    "UNPRICED_IPC", "PlanCost", "TileInputs", "TileModel", "TileTerms", "ceil_div", "core_streams", "cost_int8",
    "domain_cores", "domain_threads", "groups_fit_l3", "link_threads", "mem_cycles", "model_l1_pct",
    "places_threads_cores", "plan_cost", "rows_tile_terms", "slice_skewed", "stream_cycles", "tall_pct",
    "team_threads_cores", "tile_inputs", "tile_slab_cols", "tile_terms", "weight_bytes"]
