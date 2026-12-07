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
"""The planner's mirror (native_planner.cpp and the family modules of matmul_native/brgemm/families): the
core's pipeline, grid, passes, schedule, validation, resolution and plan line in core.py, one module per data
type in families/ (bf16, f32, f16, int8, int4).  The names here are the core's."""

from .core import (
    ALIAS_BYTES, AUTO, AUTO_KEYS, BLOCKS_TILES, BUILTIN_PARAMS, BUILTIN_ROW_UNIT, CORE_LOG_FIELDS, FAMILY,
    FAMILY_MODULES, GEMV_KEYS, GEMV_KINDS, GEMV_MAX_BLOCKS, GEMV_MAX_INT_BLOCKS, INT64_MAX, KEYS, K_BLOCKS,
    L1_FIT_PCT, L1_RULES, L1_SHARE_PCT, L1_STREAM_PCT, LOG_LINE_FIELDS, LOG_OPTIONAL_FIELDS, LOG_PLAN_FIELDS,
    MAX_CALL_ROWS, MAX_SPLITS, MAX_TILE_COLS, RULE_OFF, RULE_OFF_VALUES, RULE_SWITCHES, STREAM_PASS_CALLS, SWITCHES,
    TALL_PASS_WORDS, UNPRICED_GROUPS_PCT, WIDE_DOMAIN_CORES, AutoSchedule, FamilyPlan, Grid, Machine, Plan, PlanCtx,
    Resolution, RowsModel, RowsPasses, RowsReasons, Rules, ScheduleTerms, accel_plan_misfit, any_team_build,
    any_team_family, builtin_params, builtin_plan, busiest_work, call_rows, ceil_div, compare_fields,
    compare_pairing, compare_with_log, cost_model_plan, decode_pass_block, domain_col_groups, effective_signature,
    family_plan, fit_pass_k, gain_bound, gain_bound_cycles, gemv_call_blocks, gemv_kind, gemv_plan,
    gemv_read_blocks, gemv_schedule, gemv_threads, gemv_unit_blocks, gemv_units, grid_of, grid_work,
    groups_traffic_holds, has_accel_families, heuristic_plan, idle_col_groups, l1_pass_pct, l1_pass_rows,
    layout_bytes, log_pairing, machine, makespan_grid, mirrored, narrow_blocks, one_thread, pack_tile_cols,
    paired_log_fields, paired_plan, paired_width, params_from_config, partition_load, plan_ctx, plan_features,
    plan_l2_caches, plan_log_fields, resolve, row_group_work, row_groups_split, rows_features, rows_k_passes,
    rows_model_plan, rows_plan_line_pass, rows_signature, rule_switches, rules_plan, schedule_terms, scheme_config,
    scratch_floats, sets_gemv_keys, short_tall_pass, single_block_passes, slab_tile_width, slice_makespan,
    take_blocks, team_fills_domains, team_domain_threads, team_place_cores, team_uarch, tile_plan, tile_work,
    traffic_col_groups, validate_plan, widest_tile, worker_threads)

__all__ = [
    "ALIAS_BYTES", "AUTO", "AUTO_KEYS", "BLOCKS_TILES", "BUILTIN_PARAMS", "BUILTIN_ROW_UNIT", "CORE_LOG_FIELDS",
    "FAMILY", "FAMILY_MODULES", "GEMV_KEYS", "GEMV_KINDS", "GEMV_MAX_BLOCKS", "GEMV_MAX_INT_BLOCKS", "INT64_MAX",
    "KEYS", "K_BLOCKS", "L1_FIT_PCT", "L1_RULES", "L1_SHARE_PCT", "L1_STREAM_PCT", "LOG_LINE_FIELDS",
    "LOG_OPTIONAL_FIELDS", "LOG_PLAN_FIELDS", "MAX_CALL_ROWS", "MAX_SPLITS", "MAX_TILE_COLS", "RULE_OFF",
    "RULE_OFF_VALUES", "RULE_SWITCHES", "STREAM_PASS_CALLS", "SWITCHES", "TALL_PASS_WORDS", "UNPRICED_GROUPS_PCT",
    "WIDE_DOMAIN_CORES", "AutoSchedule", "FamilyPlan", "Grid", "Machine", "Plan", "PlanCtx", "Resolution",
    "RowsModel", "RowsPasses", "RowsReasons", "Rules", "ScheduleTerms", "accel_plan_misfit", "any_team_build",
    "any_team_family", "builtin_params", "builtin_plan", "busiest_work", "call_rows", "ceil_div", "compare_fields",
    "compare_pairing", "compare_with_log", "cost_model_plan", "decode_pass_block", "domain_col_groups",
    "effective_signature", "family_plan", "fit_pass_k", "gain_bound", "gain_bound_cycles", "gemv_call_blocks",
    "gemv_kind", "gemv_plan", "gemv_read_blocks", "gemv_schedule", "gemv_threads", "gemv_unit_blocks", "gemv_units",
    "grid_of", "grid_work", "groups_traffic_holds", "has_accel_families", "heuristic_plan", "idle_col_groups",
    "l1_pass_pct", "l1_pass_rows", "layout_bytes", "log_pairing", "machine", "makespan_grid", "mirrored",
    "narrow_blocks", "one_thread", "pack_tile_cols", "paired_log_fields", "paired_plan", "paired_width",
    "params_from_config", "partition_load", "plan_ctx", "plan_features", "plan_l2_caches", "plan_log_fields",
    "resolve", "row_group_work", "row_groups_split", "rows_features", "rows_k_passes", "rows_model_plan",
    "rows_plan_line_pass", "rows_signature", "rule_switches", "rules_plan", "schedule_terms", "scheme_config",
    "scratch_floats", "sets_gemv_keys", "short_tall_pass", "single_block_passes", "slab_tile_width",
    "slice_makespan", "take_blocks", "team_fills_domains", "team_domain_threads", "team_place_cores", "team_uarch",
    "tile_plan", "tile_work", "traffic_col_groups", "validate_plan", "widest_tile", "worker_threads"]
