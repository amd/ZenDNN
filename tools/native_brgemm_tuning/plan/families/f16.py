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
columns for single-call decode, M=32 and prefill) and their GEMV kernels, and both the kernels field of the plan
line."""

from typing import Any, Dict, Optional

from ...cost import ceil_div
from ...problems import Problem
from ..core import (MAX_TILE_COLS, FamilyPlan, Plan, PlanCtx, RowsReasons, any_team_family, call_rows, pack_tile_cols,
                    partition_load, retained_threads, rows_plan_line_pass, validate_plan)

KEYS = ("f16_wide_min_m",)
AUTO = ()
SWITCHES = ()
RULE_OFF: Dict[str, Any] = {"f16_wide_min_m": (1 << 31) - 1}
BUILDS_ON = ()

WIDE_DECODE_MIN_M = 8  # kWideDecodeMinM
WIDE_BATCH_M = 32  # kWideBatchM
WIDE_PREFILL_MIN_M = 192  # kWidePrefillMinM
WIDE_TILES_PER_THREAD = 2  # kWideTilesPerThread
WIDE_MAX_WORKER_PCT = 125  # kWideMaxWorkerPct


def f16_ph_tile_cols(c: PlanCtx) -> int:
    """native_f16_ph_tile_cols: 64 columns for whole tiles of two 32-column packs. A positive f16_wide_min_m
    sets the lower bound. At zero, take single-call decode batches starting at eight rows and M=32 if every
    thread has at least two tiles, the original N is a multiple of 64 and the busiest retained worker has at
    most 125% of the average, and prefill from 192 rows."""
    p = c.p
    slab = 2 * MAX_TILE_COLS
    if p.pack_nr != MAX_TILE_COLS or p.plan_n % slab:
        return pack_tile_cols(c)
    min_m = c.hp["f16_wide_min_m"]
    if min_m > 0:
        return slab if p.m >= min_m else pack_tile_cols(c)
    # wide_tiles_fit: the tiles are the plan's row blocks (the mb pin, else block_rows) times the column tiles
    mb = max(1, min(p.m, c.hp["mb"] if c.hp["mb"] > 0 else c.hp["block_rows"]))
    tiles, threads = ceil_div(p.m, mb) * (p.plan_n // slab), c.threads
    workers = retained_threads(tiles, threads, c.hp["min_tiles_per_thread"])
    preferred_wide_rows = (
        WIDE_DECODE_MIN_M <= p.m <= call_rows(c.hp, slab, c.fam.tall_cols) or p.m == WIDE_BATCH_M
    )
    wide = (
        preferred_wide_rows and p.n % slab == 0 and threads > 0
        and tiles // threads >= WIDE_TILES_PER_THREAD
        and 100 * ceil_div(tiles, workers) * workers <= WIDE_MAX_WORKER_PCT * tiles
    )
    return slab if p.m >= WIDE_PREFILL_MIN_M or wide else pack_tile_cols(c)


def wide_plan_holds(c: PlanCtx, q: Plan) -> bool:
    """wide_plan_holds: the plan the automatic rule widened is legal under the call's pins and, as the makespan
    rule and the schedule left it, its busiest worker is within WIDE_MAX_WORKER_PCT percent of the average of
    the threads it keeps. The partition of the blocks schedule and of superblocks cannot be weighed
    (partition_load): a plan of those, which the configs of tuned entries and pins name, keeps its wide tiles."""
    if validate_plan(q, c.p, c.schema) is not None:
        return False
    work, _ = partition_load(q, c.p.m, any_team_family(q.kind, c.schema), c.esz, c.wei_esz)
    if work < 0:
        return True
    return 100 * work * q.threads <= c.p.m * q.n_tiles * q.nr * WIDE_MAX_WORKER_PCT


def f16_ph_narrow_tiles(c: PlanCtx, q: Plan) -> Optional[Dict[str, Any]]:
    """native_f16_ph_narrow_tiles: the parameters that plan the call again with narrow tiles where the plan the
    automatic rule widened below prefill (no pinned nr, f16_wide_min_m 0) no longer holds, else None."""
    hp = c.hp
    if (q.kind != "f16_ph" or q.nr != 2 * MAX_TILE_COLS or hp["nr"] > 0 or hp["f16_wide_min_m"] != 0
            or c.p.m >= WIDE_PREFILL_MIN_M or wide_plan_holds(c, q)):
        return None
    return {**hp, "f16_wide_min_m": (1 << 31) - 1}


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

CASE_KEYS = {"rule": ((12, "f16_wide_min_m", ["0", "1", "64", "192", "1024", "1073741824"]),)}

# The plan-line fields its hooks write besides the core's (LOG_PLAN_FIELDS).
LOG_FIELDS = ("kernels",)

PLANS = {"f16": FamilyPlan(tall_cols=32, row_groups_any_team=False, alias_rows=False, plan_line_pass=plan_line_pass,
                           rows_reasons=RowsReasons("no F16 kernel for every row count 1 .. {mr} at nr {nr}",
                                                    "kc is below 1")),
         "f16_ph": FamilyPlan(tall_cols=32, row_groups_any_team=False, alias_rows=True, tile_cols=f16_ph_tile_cols,
                              narrow_tiles=f16_ph_narrow_tiles, gemv_kernels=f16_ph_gemv_kernels, plan_line_pass=plan_line_pass,
                              rows_reasons=RowsReasons("no F16_PH kernel for every row count 1 .. {mr} at nr {nr}",
                                                       "kc is below 1",
                                                       "kc={kc} is below K and not a whole number of F16_PH blocks"))}
