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
"""Shared test fixtures: the dumped schemas and records of a fake session."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import random
import sys
from typing import Any, Callable, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from native_brgemm_tuning import schema as schema_mod  # noqa: E402
from native_brgemm_tuning.candidates import Candidate  # noqa: E402
from native_brgemm_tuning.problems import Problem  # noqa: E402

HAVE_NUMPY = importlib.util.find_spec("numpy") is not None

SCHEMA = schema_mod.load_schema()
# The machine the tests' plans are worked out for (8-core L3 domains of 32 MiB), whichever
# machine the schema fixture was dumped on.
UARCH = schema_mod.Uarch(l1d_bytes=48 << 10, l2_bytes=1 << 20, l3_bytes=32 << 20, family_l3_cores=8,
                         num_cores=32, l3_domain_cores=8)
# The fixture's machine, as the hardware blocks of a tuning file read it.
HW = SCHEMA.hw_match
# init's schema for the pod backends, which need one: the fixture stands in for a pod's dump.
MACHINE = ["--schema", schema_mod.FIXTURE]
# Written from the design: the schema of an older build, without the rule keys, the
# blocks schedule and hw_match.
DESIGN = schema_mod.load_schema(os.path.join(os.path.dirname(schema_mod.FIXTURE), "schema_design.json"))

# Every rule switch off.
RULES_OFF = ("makespan=0,l1_pass=0,traffic_groups=0,bf16_alias=0,bf16_narrow_n=0,bf16_traversal=0,"
             "bf16_superblock=0,blocks=0,cost_model=0")

BF16_RULE_KEYS = ("bf16_alias", "bf16_alias_mr", "bf16_narrow_n", "bf16_narrow_n_min_m", "bf16_traversal",
                  "bf16_superblock", "sb_kib")
BLOCKS_RULE_KEYS = ("blocks", "bf16_blocks_min_m", "int8_blocks_min_m")


def without_bf16_rules(s: schema_mod.Schema) -> schema_mod.Schema:
    """s as a build without BF16 tiles of 64 and 128 columns and without the
    rules bf16_alias and bf16_narrow_n."""
    doc = dict(s.doc)
    keys = [dict(k, values=[16, 32]) if k["name"] == "nr" else k for k in doc["keys"]
            if k["name"] not in BF16_RULE_KEYS]
    kernels = [k for k in doc["kernels"] if k["kind"] != "bf16" or k["nr"] <= 32]
    return schema_mod.Schema(dict(doc, keys=keys, kernels=kernels), s.source + " without the BF16 rules")


def without_superblocks(s: schema_mod.Schema) -> schema_mod.Schema:
    """s as a build of the traversal rule before BF16 row groups of any team (no bf16_superblock or
    sb_kib)."""
    keys = [k for k in s.doc["keys"] if k["name"] not in ("bf16_superblock", "sb_kib")]
    return schema_mod.Schema(dict(s.doc, keys=keys), s.source + " without the superblocks")


def without_blocks(s: schema_mod.Schema) -> schema_mod.Schema:
    """s as a build without the blocks schedule, its nb and unit_tiles pins and its rule."""
    keys = [dict(k, values=[v for v in k["values"] if v != "blocks"]) if k["name"] == "schedule" else k
            for k in s.doc["keys"] if k["name"] not in ("nb", "unit_tiles") + BLOCKS_RULE_KEYS]
    return schema_mod.Schema(dict(s.doc, keys=keys), s.source + " without the blocks schedule")


def without_nb(s: schema_mod.Schema) -> schema_mod.Schema:
    """s as a build whose blocks schedule takes its unit in tiles only (unit_tiles), without nb."""
    keys = [k for k in s.doc["keys"] if k["name"] != "nb"]
    return schema_mod.Schema(dict(s.doc, keys=keys), s.source + " without nb")


def with_bf16_slab_tiles_only(s: schema_mod.Schema) -> schema_mod.Schema:
    """s as a build whose tiles of several slabs are BF16's only: no INT8, INT4, FP32 or F16 tile wider
    than 32 columns and no F16_PH tile wider than its tile of two blocks."""
    kernels = [k for k in s.doc["kernels"]
               if k["kind"] == "bf16" or k["nr"] <= (64 if k["kind"] == "f16_ph" else 32)]
    return schema_mod.Schema(dict(s.doc, kernels=kernels), s.source + " with BF16 tiles of slabs only")


def with_newer_key(s: schema_mod.Schema) -> schema_mod.Schema:
    """s with newer_pct, a key of a newer build that the plan mirror does not read."""
    newer = {"name": "newer_pct", "type": "int", "default": 50, "min": 0, "max": 100, "applies": "both",
             "int8_schemes": ["per_channel", "per_group"], "bits": "same", "kind": "param"}
    return schema_mod.Schema(dict(s.doc, keys=s.doc["keys"] + [newer]), s.source + " with a newer key")


# The accumulators of with_accel_family's engine, synthetic.
ACCEL_ROWS, ACCEL_ROW_BYTES = 5, 32


def with_accel_family(s: schema_mod.Schema) -> schema_mod.Schema:
    """s as a build whose tables hold a family of the accel engine, accel_bf16, on a machine that offers the
    engine: its route of the bf16 format computes the format's vec route (base 0), after it as the library's
    routes of another engine come after the vec ones, and its kernels run on grids of 3 x 2 and 1 x 4
    accumulators of ACCEL_ROWS rows of ACCEL_ROW_BYTES bytes."""
    doc = json.loads(json.dumps(s.doc))
    bf16 = next(f for f in doc["families"] if f["name"] == "bf16")
    doc["families"].append(dict(bf16, name="accel_bf16", engine="accel", acc="tiles", a_layout="panel",
                                accel_ops=["bf16"]))
    fmt = next(f for f in doc["formats"] if f["name"] == "bf16")
    fmt["routes"].append(dict(fmt["routes"][0], family="accel_bf16", base=0))
    for mt, nt in ((3, 2), (1, 4)):
        rows = ACCEL_ROWS * mt
        doc["kernels"].append({"kind": "accel_bf16", "nr": ACCEL_ROW_BYTES // 4 * nt, "mr_mask": (1 << rows) - 1,
                               "max_mr": rows, "k_unit": bf16["k_step"], "int8_schemes": [], "engine": "accel",
                               "tile_mt": mt, "tile_nt": nt})
    doc["hw"]["accel"] = dict(doc["hw"]["accel"], version=1, ops=["bf16"], tiles=6, tile_rows=ACCEL_ROWS,
                              row_bytes=ACCEL_ROW_BYTES, os_ready=True,
                              op_k=dict(doc["hw"]["accel"]["op_k"], bf16=bf16["k_step"]))
    return schema_mod.Schema(doc, s.source + " with an accel family")


def with_accel_int8_family(s: schema_mod.Schema) -> schema_mod.Schema:
    """s as a build whose tables hold an INT8 family of the accel engine, accel_int8, on a machine that offers the
    engine: a route of the s8 format for each of its vec routes (per channel, per group), with that route as its
    base, after the vec routes; the routes register their grids apart, the per-channel kernels on 3 x 2
    accumulators of ACCEL_ROWS rows of ACCEL_ROW_BYTES bytes and the per-group kernels on 1 x 4 only."""
    doc = json.loads(json.dumps(s.doc))
    int8 = next(f for f in doc["families"] if f["name"] == "int8")
    doc["families"].append(dict(int8, name="accel_int8", engine="accel", acc="tiles", a_layout="panel",
                                accel_ops=["int8"]))
    fmt = next(f for f in doc["formats"] if f["name"] == "s8")
    fmt["routes"] += [dict(r, family="accel_int8", base=i) for i, r in enumerate(fmt["routes"])]
    for scheme, mt, nt in (("per_channel", 3, 2), ("per_group", 1, 4)):
        rows = ACCEL_ROWS * mt
        doc["kernels"].append({"kind": "accel_int8", "nr": ACCEL_ROW_BYTES // 4 * nt, "mr_mask": (1 << rows) - 1,
                               "max_mr": rows, "k_unit": int8["k_step"], "int8_schemes": [scheme],
                               "engine": "accel", "tile_mt": mt, "tile_nt": nt})
    doc["hw"]["accel"] = dict(doc["hw"]["accel"], version=1, ops=["int8"], tiles=6, tile_rows=ACCEL_ROWS,
                              row_bytes=ACCEL_ROW_BYTES, os_ready=True,
                              op_k=dict(doc["hw"]["accel"]["op_k"], int8=int8["k_step"]))
    return schema_mod.Schema(doc, s.source + " with an accel INT8 family")


# The schemas of builds without those rules, nb or the other types' tiles of slabs, and of a newer build.
OLDER = without_bf16_rules(SCHEMA)
BEFORE_ANY_TEAM = without_superblocks(SCHEMA)
NO_BLOCKS = without_blocks(SCHEMA)
NO_NB = without_nb(SCHEMA)
BF16_SLABS = with_bf16_slab_tiles_only(SCHEMA)
NEWER = with_newer_key(SCHEMA)
ACCEL = with_accel_family(SCHEMA)
ACCEL_INT8 = with_accel_int8_family(SCHEMA)


def strict_json(text: str) -> Any:
    """text parsed as the library's loader parses a tuning file: NaN and infinities are not JSON."""
    def refuse(name: str) -> Any:
        raise ValueError("%s is not a JSON number" % name)

    return json.loads(text, parse_constant=refuse)


def session_records(problems: Dict[str, Problem], batch: Dict[str, List[Candidate]],
                    ratio: Callable[[Problem, Candidate], float], session: str, phase: str = "search",
                    repeats: int = 2, noise: float = 0.0, seed: int = 0,
                    status: Optional[Callable[[Problem, Candidate], str]] = None) -> List[Dict[str, Any]]:
    """Probe and measure records of one session (A B .. B A per repeat), times = ratio x 1 ms."""
    rng = random.Random("%s/%s" % (seed, session))
    out: List[Dict[str, Any]] = []
    for k, cands in batch.items():
        p = problems[k]
        base = {"session": session, "phase": phase, "backend": "test", "pkey": k, "problem": p.to_dict()}
        out.append(dict(base, kind="probe", text="", status="applied", reason=""))
        for c in cands:
            out.append(dict(base, kind="probe", text=c.text, status=status(p, c) if status else "applied",
                            reason=""))
        for rep in range(repeats):
            seq = [None] + list(cands if rep % 2 == 0 else reversed(cands)) + [None]
            for c in seq:
                t = (ratio(p, c) if c is not None else 1.0) * math.exp(rng.gauss(0.0, noise))
                out.append(dict(base, kind="measure", text=c.text if c else "", time_ms=t, repeat=rep))
    return out
