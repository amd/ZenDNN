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
"""Schema of the native BRGEMM planner, as printed by the SchemaDump gtest.

The gtest prints the schema between the lines BEGIN NATIVE TUNING SCHEMA and
END NATIVE TUNING SCHEMA: the config keys (type, range, default or auto
value, dtype, bits), the match keys, the rule features, the kernel registry
and the hardware, with the machine's value of every version 2 hardware key
(hw_match).  load_schema() reads that JSON, a gtest log that holds it, or
fixtures/schema_dump.json (the gtest's output, with an example machine's
hardware, uarch and hw_match: with_machine()) when no path is given;
fixtures/schema_design.json, written from the design, is the schema of an
older build, without the rule keys, the blocks schedule and hw_match.  Field
names are normalized, so small spelling differences of the dump (a key dict
instead of a list, "bits_same" instead of "bits", a "registry" instead of
"kernels") load the same; a dump without hw_match gets the fields its
hardware and uarch give.  The weight types, kernel kinds and their terms
(WEIGHT_DTYPES, KERNEL_KINDS, INT8_DTYPES, the K units) are the fixture's
formats, families and match-key names: this build's tables.
"""

from __future__ import annotations

import json
import math
import os
import re
from typing import Any, Dict, FrozenSet, Iterable, List, NamedTuple, Optional, Sequence, Tuple

BEGIN_MARK = "BEGIN NATIVE TUNING SCHEMA"
END_MARK = "END NATIVE TUNING SCHEMA"
FIXTURE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "fixtures", "schema_dump.json"
)

INT8_SCHEMES = ("per_channel", "per_group")
# The INT8 scheme of a problem that names none: per-channel weight scales.
INT8_SCHEME = "per_channel"


def fixture_tables() -> Dict[str, Any]:
    """The formats, GGML formats, families, match keys and flags of the machine model of
    fixtures/schema_dump.json."""
    if not _FIXTURE_TABLES:
        with open(FIXTURE, encoding="utf-8") as f:
            fixture = json.load(f)
        _FIXTURE_TABLES.update({k: fixture[k] for k in ("formats", "families", "match_keys")})
        _FIXTURE_TABLES["ggml"] = fixture.get("ggml", [])
        _FIXTURE_TABLES["flags"] = fixture["tuning_file"]["uarch_keys"]["flags"]
    return _FIXTURE_TABLES


def ggml_formats(formats: Sequence[Dict[str, Any]], ggml: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The GGML formats of a dump's ggml block as formats of the dump: each its storage format's (its routes,
    kernels and layout), with its own name, the family that plans it, the group of its weight scales, its blocks,
    the bytes of its scales and its affine term."""
    by_name = {f["name"]: f for f in formats}
    out = []
    for g in ggml:
        f = dict(by_name[g["storage"]])
        f.update({"name": g["name"], "storage": g["storage"], "family": g["family"], "group": g["group"],
                  "block": g["block"], "scale_bytes": [g["scale_bytes"]], "offset": g["offset"]})
        out.append(f)
    return out


def fixture_formats() -> List[Dict[str, Any]]:
    """The formats of fixtures/schema_dump.json, then its GGML formats (ggml_formats)."""
    tables = fixture_tables()
    return list(tables["formats"]) + ggml_formats(tables["formats"], tables["ggml"])


_FIXTURE_TABLES: Dict[str, Any] = {}
_FORMATS = {f["name"]: f for f in fixture_formats()}
# The weight types of the GGML formats (native_ggml_t), by name, and the family that plans each.
GGML_FAMILIES = {g["name"]: g["family"] for g in fixture_tables()["ggml"]}
# Weight types as the dtype match key names them, in its order.
WEIGHT_DTYPES = tuple(fixture_tables()["match_keys"]["dtype"])
# The planner's kernel kinds (native_kernel_kind_t), the families of the formats' routes:
# int4 is the kernels of an s4 weight (the group kernels, and those of a weight of one group
# over K), f16 the kernels of an f16 weight over a source widened to f32, f16_ph the kernels
# that multiply-add in f16.
KERNEL_KINDS = tuple(f["name"] for f in fixture_tables()["families"])
# Weight types of the quantized formats, whose tiles are INT8 tiles (the keys the schema
# says apply to int8), and the others.
INT8_DTYPES = tuple(n for n, f in _FORMATS.items() if f["quantized"])
FLOAT_DTYPES = tuple(n for n, f in _FORMATS.items() if not f["quantized"])
# The kinds of the routes of each.
INT8_KINDS = tuple(dict.fromkeys(r["family"] for n in INT8_DTYPES for r in _FORMATS[n]["routes"]))
FLOAT_KINDS = tuple(dict.fromkeys(r["family"] for n in FLOAT_DTYPES for r in _FORMATS[n]["routes"]))
ISA_ORDER = ("avx512f", "avx512bf16", "avx512vnni", "avx512fp16")
# The compute paths of the native kernels (native_dot_path_t), the dot product of a family's inner
# loop, and each family's path in the fixture (for a dump of a build that names none).
DOT_PATHS = ("fp32", "bf16", "int8", "int4", "fp16", "f16_widen")
FIXTURE_PATHS = {f["name"]: f.get("path") for f in fixture_tables()["families"]}
# The items of a machine model (ZENDNNL_MATMUL_NATIVE_UARCH, a version 3 file's uarch block):
# "<path>_<field>" per compute path, and the memory terms, which a file gives both of.
MODEL_PATH_FIELDS = ("ipc", "lat", "chains")
MODEL_MEMORY_KEYS = ("mem_cycles", "stream_cycles")
# Their bounds (apply_native_uarch): an ipc above 0 and at most MODEL_MAX_IPC, a latency 1 to
# MODEL_MAX_LAT, chains 1 to MODEL_MAX_CHAINS, a memory term 1 to MODEL_MAX_CYCLES.
MODEL_MAX_IPC = 64
MODEL_MAX_LAT = 64
MODEL_MAX_CHAINS = 64
MODEL_MAX_CYCLES = 1 << 20
# The accel engine's terms of a machine model (native_accel_terms_t; kNativeUarchAccelKeys): a rate per op
# (kNativeAccelOpNames) above 0 and at most MODEL_MAX_IPC, and the other terms, whole numbers from 1 to their
# largest value (kNativeUarchAccelMax).  No plan of today reads them.
ACCEL_OPS = ("int8", "bf16", "f16", "f32", "int4", "fp8", "fp4", "scaled")
MODEL_ACCEL_TERMS = {"accel_lat": MODEL_MAX_LAT, "accel_drain": MODEL_MAX_CYCLES, "accel_panel": MODEL_MAX_CYCLES,
                     "accel_session": MODEL_MAX_CYCLES, "accel_smt_pct": 100}
MODEL_ACCEL_KEYS = tuple("accel_%s_rate" % o for o in ACCEL_OPS) + tuple(MODEL_ACCEL_TERMS)
# The schema dump's names of the other terms in uarch.accel (beside its rate per op), by item.
DUMP_ACCEL_TERMS = {"accel_lat": "latency", "accel_drain": "drain", "accel_panel": "panel",
                    "accel_session": "session", "accel_smt_pct": "smt_pct"}
# The flags of the machine model, the items of the machine's identity (kNativeUarchFlags, each declared by the
# module of the type whose rules read it, as the family module of the tuner that mirrors those rules declares its
# name in FLAGS), 0 or 1 each: no rate of the cost model, so one leaves the source of the model's rates as it is.
# The fixture's (uarch_keys.flags of the dump's tuning file).
MODEL_FLAG_KEYS = tuple(fixture_tables()["flags"])
MODEL_KEYS = (tuple("%s_%s" % (p, f) for p in DOT_PATHS for f in MODEL_PATH_FIELDS) + MODEL_MEMORY_KEYS
              + MODEL_FLAG_KEYS + MODEL_ACCEL_KEYS)
# Version 2 hardware keys, in the order the loader checks them.
HW_KEYS = ("vendor", "family", "model", "stepping", "isa", "l1d_kib", "l2_kib", "l3_kib", "l3_cores", "smt",
           "l3_threads", "cores", "logical_cpus")
KEY_TYPES = ("int", "int64", "bool", "enum", "list")
BOOL_TRUE = ("1", "true", "on")
BOOL_FALSE = ("0", "false", "off")


class SchemaError(ValueError):
    """The schema cannot be used."""


def kernel_kind(dtype: str) -> str:
    """Kernel kind of a weight type (or a kind's own name): the family of its format's first
    route; an f16 problem runs the last the registry has kernels for (Schema.kind_of)."""
    if dtype in KERNEL_KINDS:
        return dtype
    if dtype in _FORMATS:
        return _FORMATS[dtype]["routes"][0]["family"]
    raise SchemaError("unknown weight type %r" % (dtype,))


def kind_families(kinds: Any) -> Tuple[str, ...]:
    """The kernel kinds of the key applicability "both", "bf16" or "int8": every kind, those of
    the float formats' routes or those of the quantized formats' routes."""
    return {"both": KERNEL_KINDS, "bf16": FLOAT_KINDS, "int8": INT8_KINDS}.get(kinds, ())


def _norm_applies(v: Any) -> str:
    if isinstance(v, (list, tuple)):
        kinds = {_norm_applies(x) for x in v}
        return "both" if {"bf16", "int8"} <= kinds else (kinds.pop() if kinds else "none")
    v = str(v).lower()
    if v in ("both", "all", "any"):
        return "both"
    if v in INT8_DTYPES or v in INT8_KINDS:
        return "int8"
    if v in FLOAT_DTYPES:
        return "bf16"
    return "none"


def _norm_bits(d: Dict[str, Any]) -> Any:
    if "bits" in d:
        b = d["bits"]
        if isinstance(b, dict):
            return {kernel_kind(k): str(v) for k, v in b.items()}
        if isinstance(b, bool):
            return "same" if b else "changes"
        return str(b)
    for name in ("bits_same", "same_bits"):
        if name in d:
            return "same" if d[name] else "changes"
    return "same"


def _max_covered(mask: int) -> int:
    r = 0
    while mask & (1 << r):
        r += 1
    return r


class KeySpec:
    """One config key (DESIGN section 4.2): type, legal values, default, bits."""

    def __init__(self, d: Dict[str, Any], order: int):
        try:
            self.name = str(d["name"])
        except KeyError:
            raise SchemaError("a key without a name: %r" % (d,))
        self.type = str(d.get("type", "int"))
        if self.type not in KEY_TYPES:
            raise SchemaError("key %s: unknown type %r" % (self.name, self.type))
        self.order = order
        self.applies = _norm_applies(d.get("applies", d.get("dtype", "both")))
        # The kernel kinds whose problems the key applies to; a dump without the field: those
        # of applies.
        self.families = tuple(str(f) for f in d.get("families", kind_families(self.applies)))
        self.bits = _norm_bits(d)
        self.kind = str(d.get("kind", "param"))
        self.values = list(d["values"]) if d.get("values") is not None else None
        rng = d.get("range")
        self.min = d.get("min", rng[0] if rng else None)
        self.max = d.get("max", rng[1] if rng else None)
        self.multiple_of = int(d.get("multiple_of", d.get("step", 1)) or 1)
        # The INT8 schemes whose calls apply the key; a dump without the field: every scheme.
        self.int8_schemes = [str(s) for s in d.get("int8_schemes", INT8_SCHEMES)]
        self.must_contain = list(d.get("must_contain", []))
        if self.type == "list" and not self.must_contain:
            self.must_contain = [16] if self.name == "int8_cw" else []
        self.default = self._typed_default(d.get("default"))
        # heuristic_params_t's value of a key left at auto.
        self.auto = d.get("auto") if self.default is None else None

    def _typed_default(self, raw: Any) -> Any:
        """The default as a value of the key; None when a rule decides (auto)."""
        if raw is None:
            return None
        if self.type == "bool":
            return raw if isinstance(raw, bool) else self.parse(str(raw))
        if self.type == "list":
            return self.parse("/".join(str(x) for x in raw)) if isinstance(raw, list) else self.parse(str(raw))
        if self.type == "enum":
            return str(raw)
        if isinstance(raw, bool):
            return int(raw)
        if isinstance(raw, int):
            return raw
        s = str(raw).strip()
        return int(s) if re.fullmatch(r"[+-]?\d+", s) else None

    def applies_to(self, dtype: str) -> bool:
        """The key changes the plan of a problem of weight type dtype (or of kernel kind
        dtype): a family of the routes of dtype's format is one of the key's."""
        kinds = (dtype,) if dtype in KERNEL_KINDS else tuple(
            r["family"] for r in _FORMATS[dtype]["routes"]) if dtype in _FORMATS else ()
        return any(k in self.families for k in kinds)

    def same_bits(self, dtype: str) -> bool:
        """True when changing the key keeps the output bits for dtype."""
        if isinstance(self.bits, dict):
            kind = "int8" if dtype in INT8_DTYPES else ("bf16" if dtype in FLOAT_DTYPES else kernel_kind(dtype))
            return self.bits.get(kind, self.bits.get(kernel_kind(dtype))) == "same"
        return self.bits == "same"

    def parse(self, text: str) -> Any:
        """The value of text in the override grammar; ValueError when malformed."""
        s = text.strip()
        if self.type == "bool":
            low = s.lower()
            if low in BOOL_TRUE:
                return True
            if low in BOOL_FALSE:
                return False
            raise ValueError("%s: %r is not a bool" % (self.name, text))
        if self.type in ("int", "int64"):
            if not re.fullmatch(r"[+-]?\d+", s):
                raise ValueError("%s: %r is not an integer" % (self.name, text))
            return int(s)
        if self.type == "enum":
            return s.lower()
        parts = [p.strip() for p in s.split("/")]
        if not parts or any(not re.fullmatch(r"\d+", p) for p in parts):
            raise ValueError("%s: %r is not a list such as 64/32/16" % (self.name, text))
        return sorted({int(p) for p in parts}, reverse=True)

    def format(self, v: Any) -> str:
        """The value as format_native_config writes it."""
        if self.type == "bool":
            return "1" if v else "0"
        if self.type == "list":
            return "/".join(str(w) for w in sorted(set(v), reverse=True))
        return str(v)

    def to_json(self, v: Any) -> Any:
        """The value as a tuning-file config takes it (DESIGN section 6.2)."""
        if self.type == "bool":
            return bool(v)
        if self.type == "list":
            return sorted({int(w) for w in v}, reverse=True)
        if self.type == "enum":
            return str(v)
        return int(v)

    def from_json(self, j: Any) -> Any:
        """The value of a tuning-file JSON value; ValueError on a wrong JSON type."""
        if self.type == "bool":
            if not isinstance(j, bool):
                raise ValueError("%s takes a JSON boolean" % self.name)
            return j
        if self.type == "list":
            if not isinstance(j, list) or any(isinstance(w, bool) or not isinstance(w, int) for w in j):
                raise ValueError("%s takes an array of integers" % self.name)
            return sorted(set(j), reverse=True)
        if self.type == "enum":
            if not isinstance(j, str):
                raise ValueError("%s takes a string" % self.name)
            return j
        if isinstance(j, bool) or not isinstance(j, int):
            raise ValueError("%s takes a JSON integer" % self.name)
        return j

    def check(self, v: Any) -> Optional[str]:
        """Why v is outside the key's static range (section 11.1), or None."""
        if self.type == "bool":
            return None if isinstance(v, bool) else "%s takes 0 or 1" % self.name
        if self.type in ("int", "int64"):
            if isinstance(v, bool) or not isinstance(v, int):
                return "%s takes an integer" % self.name
            if self.values is not None and v not in self.values:
                return "%s=%d is not one of %s" % (self.name, v, "/".join(map(str, self.values)))
            if (self.min is not None and v < self.min) or (self.max is not None and v > self.max):
                return "%s=%d is outside %s .. %s" % (self.name, v, self.min, self.max)
            if self.multiple_of > 1 and v % self.multiple_of:
                return "%s=%d is not a multiple of %d" % (self.name, v, self.multiple_of)
            return None
        if self.type == "enum":
            return None if v in (self.values or ()) else "%s=%s is not one of %s" % (
                self.name, v, "/".join(self.values or ()))
        if not isinstance(v, (list, tuple)) or not v:
            return "%s takes a non-empty list" % self.name
        if self.values is not None and any(w not in self.values for w in v):
            return "%s lists a width outside %s" % (self.name, "/".join(map(str, self.values)))
        if any(w not in v for w in self.must_contain):
            return "%s must contain %s" % (self.name, "/".join(map(str, self.must_contain)))
        return None


class KernelCaps:
    """What the micro-kernels of one kind offer at one tile width (native_kernel_caps_t).
    An INT8 or INT4 family serves the schemes it lists; one that lists none serves every
    scheme. A kind the tuner does not know (of a newer build) is kept with known False."""

    K_UNITS = {f["name"]: f["k_step"] for f in fixture_tables()["families"]}

    def __init__(self, d: Dict[str, Any]):
        kind = str(d.get("kind", "bf16"))
        self.known = kind in KERNEL_KINDS or kind in WEIGHT_DTYPES
        self.kind = kernel_kind(kind) if self.known else kind
        self.nr = int(d["nr"])
        self.schemes = tuple(str(s) for s in d.get("int8_schemes") or ())
        mask = d.get("mr_mask", 0)
        if isinstance(mask, (list, tuple)):
            mask = sum(1 << (int(r) - 1) for r in mask)
        elif isinstance(mask, str):
            mask = int(mask, 0)
        self.mr_mask = int(mask)
        self.max_mr = int(d.get("max_mr", _max_covered(self.mr_mask)))
        self.k_unit = int(d.get("k_unit", self.K_UNITS.get(self.kind, 1)))
        # The engine of its kernels and, for an accel family, their grid of accumulators.
        self.engine = str(d.get("engine") or "vec")
        self.tile_mt = int(d.get("tile_mt") or 0)
        self.tile_nt = int(d.get("tile_nt") or 0)

    def covers(self, mr: int) -> bool:
        """A kernel exists for every row count 1 .. mr."""
        if mr < 1 or mr > 32:
            return False
        full = (1 << mr) - 1
        return (self.mr_mask & full) == full

    def serves(self, scheme: str) -> bool:
        return not self.schemes or scheme in self.schemes

    @property
    def served(self) -> Tuple[str, ...]:
        """The INT8 schemes the family serves; none for the other kinds."""
        if self.kind not in INT8_KINDS:
            return ()
        return tuple(s for s in INT8_SCHEMES if self.serves(s))


class Family:
    """A kernel family of the dump (native_family_desc_t): the K of one word of the layout,
    its slab, the bits of a source element its kernels multiply and the columns of one
    multiply-add vector."""

    def __init__(self, d: Dict[str, Any]):
        self.name = str(d["name"])
        self.k_step = int(d["k_step"])
        # The K steps its kernels accumulate in a block before they add it at full precision, 0 for kernels that do
        # not (a dump before the field: 0).
        self.k_block = int(d.get("k_block", 0))
        self.slab_cols = int(d["slab_cols"])
        self.operand_bits = int(d["operand_bits"])
        self.vector_cols = int(d["vector_cols"])
        # The compute path of its inner loop (UarchParams::dot).
        self.path = str(d.get("path") or FIXTURE_PATHS.get(self.name) or "fp32")
        # The engine of its kernels (native_family_engine_t): where they hold their sums, how
        # they read A, the ops an accel engine must give them.
        self.engine = str(d.get("engine") or "vec")
        self.acc = str(d.get("acc") or "regs")
        self.a_layout = str(d.get("a_layout") or "rows")
        self.accel_ops = tuple(str(o) for o in d.get("accel_ops") or ())
        # Whether its row groups take any team and column count (native_row_groups_any_shape); None in a dump
        # that predates the field.
        flag = d.get("row_groups_any_team")
        self.row_groups_any_team: Optional[bool] = bool(flag) if flag is not None else None


class Route:
    """A route of a format (native_route_desc_t): the family of its kernels, the INT8 schemes
    they serve, how the planner plans it (rows, channel, group), whether the cost model
    prices its plans and the name of its GEMV kernels in the plan line."""

    def __init__(self, d: Dict[str, Any], index: int = 0):
        self.family = str(d["family"])
        self.schemes = tuple(str(s) for s in d.get("int8_schemes") or ())
        self.cls = str(d["class"])
        self.priced = bool(d["priced"])
        self.gemv = str(d.get("gemv") or "")
        # The rows its calls leave for the finish (native_route_leaves): int32 sums of the
        # per-channel class, f32 sums of every other.
        self.rows = str(d.get("rows") or ("i32" if self.cls == "channel" else "f32"))
        # The position among its format's routes of the vec route it computes (native_route_base):
        # its own (index) for a route of the vector engine, and in a dump that predates the field.
        self.index = index
        self.base = int(d.get("base", index))


class Format:
    """A weight format of the dump (native_format_desc_t): its element bits, the elements and
    planes of a word of the layout, whether it is quantized and has group scales only, the bytes
    of one weight scale of each type its scales take, and its routes."""

    def __init__(self, d: Dict[str, Any]):
        self.name = str(d["name"])
        self.elem_bits = int(d["elem_bits"])
        self.k_per_word = int(d["k_per_word"])
        self.planes = int(d["planes"])
        self.quantized = bool(d["quantized"])
        self.grouped = bool(d["grouped"])
        self.scale_bytes = tuple(int(b) for b in d.get("scale_bytes") or ())
        self.routes = [Route(r, i) for i, r in enumerate(d["routes"])]

    def vec_routes(self) -> List[Route]:
        """Its routes of the vector engine, each its own base route: a problem's route is one of them."""
        return [r for r in self.routes if r.base == r.index]

    def base_of(self, route: Route) -> Route:
        """The vec route route computes (native_route_base)."""
        return self.routes[route.base]


def route_scheme(route: Route) -> str:
    """native_route_scheme: the INT8 scheme route's kernels serve; per_channel for a float
    route."""
    return "per_group" if route.schemes == ("per_group",) else "per_channel"


def _descriptions(doc: Dict[str, Any]) -> Dict[str, Any]:
    """The formats and families of doc; of fixtures/schema_dump.json for a dump of a build
    that gave none, whose tables were the same but for the families' row_groups_any_team,
    which such a build predates: its families state none (plan.any_team_family)."""
    if doc.get("formats") and doc.get("families"):
        return doc
    tables = fixture_tables()
    return dict(tables, families=[{k: v for k, v in f.items() if k != "row_groups_any_team"}
                                  for f in tables["families"]])


def _identity(v: Any) -> Optional[int]:
    """A CPUID family / model / stepping of the dump; None when absent or negative (unknown)."""
    return int(v) if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None


def _count(v: Any) -> int:
    """A count or size of the dump; 0 when absent (unknown)."""
    return int(v) if isinstance(v, int) and not isinstance(v, bool) and v > 0 else 0


class AccelCaps(NamedTuple):
    """native_accel_caps_t of the machine the schema was dumped on: what it gives of the accel
    engine, all zero where it has none (and in a dump that predates it)."""
    version: int = 0
    ops: Tuple[str, ...] = ()
    tiles: int = 0
    tile_rows: int = 0
    row_bytes: int = 0
    scale_groups: int = 0
    os_ready: bool = False
    # K values of a row one step of an op sums into an accumulator element, (op, K) pairs of the ops the engine
    # gives (native_accel_caps_t::op_k).
    op_k: Tuple[Tuple[str, int], ...] = ()

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AccelCaps":
        return cls(_count(d.get("version")), tuple(str(o) for o in d.get("ops") or ()), _count(d.get("tiles")),
                   _count(d.get("tile_rows")), _count(d.get("row_bytes")), _count(d.get("scale_groups")),
                   bool(d.get("os_ready")),
                   tuple((str(o), _count(k)) for o, k in (d.get("op_k") or {}).items() if _count(k)))

    @property
    def present(self) -> bool:
        """The engine exists and the process may run its kernels (native_accel_caps_t::present)."""
        return self.version != 0 and self.os_ready


class Hardware:
    """native_hw() of the machine the schema was dumped on."""

    def __init__(self, d: Dict[str, Any]):
        self.vendor = str(d["vendor"]) if d.get("vendor") else None
        self.family = _identity(d.get("family"))
        self.model = _identity(d.get("model"))
        self.stepping = _identity(d.get("stepping"))
        self._isa = [str(f) for f in d.get("isa") or []]
        self.l1d_kib = _count(d.get("l1d_kib"))
        self.l2_kib = _count(d.get("l2_kib"))
        self.l3_kib = _count(d.get("l3_kib"))
        self.logical_cpus = _count(d.get("logical_cpus"))
        self.smt = _count(d.get("smt"))
        self.physical_cores = _count(d.get("physical_cores"))
        self.l3_domain_threads = _count(d.get("l3_domain_threads"))
        # The CPUs of the dumping process's CPU set (0: not read) and the physical cores of the first n places its
        # team is bound to at n - 1 (native_hw_t::place_cores; empty where it is bound to none in order or its
        # places are not regular).
        self.cpuset_cpus = _count(d.get("cpuset_cpus"))
        # The physical cores of that set and of one L3 domain of it as the plan takes them (native_plan_uarch of
        # the set), and whether the plan took the set's cores as one domain, nothing describing the L3
        # (native_plan_domain_assumed).
        self.cpuset_cores = _count(d.get("cpuset_cores"))
        self.cpuset_l3_cores = _count(d.get("cpuset_l3_cores"))
        self.domain_assumed = bool(d.get("domain_assumed"))
        self.place_cores: Tuple[int, ...] = tuple(int(c) for c in d.get("place_cores") or ())
        self.accel = AccelCaps.from_dict(d.get("accel") or {})

    @property
    def isa(self) -> List[str]:
        return list(self._isa)

    def match_fields(self, uarch: Optional["Uarch"]) -> Dict[str, Any]:
        """The value of every version 2 hardware key this dump gives, as the loader reads
        the machine: l3_cores is the plan's L3 domain (the physical cores of one L3, else
        family_l3_cores), a zero count and an unknown identity are left out."""
        smt = self.smt if self.smt > 0 else 1
        domain = uarch.l3_domain_cores if uarch is not None else 0
        if not domain and self.l3_domain_threads > 0:
            domain = max(1, self.l3_domain_threads // smt)
        if not domain and uarch is not None:
            domain = uarch.family_l3_cores or 0
        given = {"vendor": self.vendor, "family": self.family, "model": self.model, "stepping": self.stepping,
                 "isa": self.isa, "l1d_kib": self.l1d_kib, "l2_kib": self.l2_kib,
                 "l3_kib": self.l3_kib, "l3_cores": domain, "smt": self.smt,
                 "l3_threads": self.l3_domain_threads, "cores": self.physical_cores,
                 "logical_cpus": self.logical_cpus}
        return {k: given[k] for k in HW_KEYS
                if k == "isa" or (k in ("vendor", "family", "model", "stepping") and given[k] is not None)
                or (isinstance(given[k], int) and given[k] > 0)}


class Dot(NamedTuple):
    """One compute path of a core (native_dot_t): dot products a cycle with enough independent
    accumulators, the cycles from one into an accumulator to the next that reads it, and the
    accumulators that keep it at its ipc where a model gives them (given_chains, a count of the
    probe's chain sweep; 0 where not given)."""

    ipc: float
    latency: int
    given_chains: int = 0

    @property
    def chains(self) -> int:
        """native_dot_chains: the independent accumulator chains that keep the path at its ipc, the
        given count or ceil(ipc * latency)."""
        if self.given_chains > 0:
            return self.given_chains
        return max(1, int(math.ceil(self.ipc * self.latency - 1e-9)))


# UarchParams' class default, the prices of a planner without a model: 2 dot products a cycle
# and 6 cycles on every path (cm_fma_pipes' and cm_fma_lat's defaults).
DEFAULT_DOT = {p: Dot(2.0, 6) for p in DOT_PATHS}

# A number of a ZENDNNL_MATMUL_NATIVE_UARCH item: decimal, without spaces (apply_native_uarch).
_UARCH_NUMBER = re.compile(r"[0-9.eE+-]+")


def _uarch_number(v: str) -> float:
    """v as ZENDNNL_MATMUL_NATIVE_UARCH reads a number; ValueError unless finite."""
    value = float(v) if _UARCH_NUMBER.fullmatch(v) else math.nan
    if not math.isfinite(value):
        raise ValueError(v)
    return value


class Uarch:
    """The UarchParams fields the built-in heuristic and its cost model read."""

    FIELDS = ("l1d_bytes", "l2_bytes", "l3_bytes", "family_l3_cores", "num_cores", "l3_domain_cores",
              "physical_cores", "fma_ports")

    def __init__(self, l1d_bytes: int = 32768, l2_bytes: int = 1048576,
                 l3_bytes: int = 33554432, family_l3_cores: Optional[int] = 1,
                 num_cores: int = 1, l3_domain_cores: int = 0, physical_cores: int = 0, fma_ports: int = 2,
                 dot: Optional[Dict[str, Dot]] = None, dot_source: str = "default",
                 mem_cycles: int = 0, stream_cycles: int = 0, accel: Optional[Dict[str, float]] = None,
                 cpuset_cpus: int = 0, place_cores: Sequence[int] = (), domain_assumed: bool = False,
                 cpuset_cores: int = 0, set_domain: int = 0, machine_cores: int = 0, machine_domain: int = 0,
                 flags: Iterable[str] = ()):
        self.l1d_bytes = l1d_bytes
        self.l2_bytes = l2_bytes
        self.l3_bytes = l3_bytes
        # The cores per L3 the CPU family gives.
        self.family_l3_cores = family_l3_cores
        self.num_cores = num_cores
        # Physical cores of one L3 domain; 0 when unknown (the plan then uses family_l3_cores).
        self.l3_domain_cores = l3_domain_cores
        # Physical cores, one L2 each that their SMT siblings share; 0 when unknown (the plan then counts one L2
        # a thread).
        self.physical_cores = physical_cores
        # dot["bf16"].ipc rounded; the cost model reads dot.
        self.fma_ports = fma_ports
        # The compute model per path (UarchParams::dot) and where it comes from: default, env, or
        # fma_ports for a dump of a build without the model (its pipes on every path, the class
        # default's latencies).
        self.dot: Dict[str, Dot] = dict(DEFAULT_DOT)
        self.dot.update(dot or {})
        self.dot_source = dot_source
        # The cost model's memory terms in this machine's cycles (UarchParams::mem_cycles,
        # stream_cycles); 0 where not set.
        self.mem_cycles = mem_cycles
        self.stream_cycles = stream_cycles
        # The accel engine's terms the items set (MODEL_ACCEL_KEYS), by key; no plan of today reads them.
        self.accel: Dict[str, float] = dict(accel or {})
        # The machine's CPU set and the cores of its team's places (Hardware.cpuset_cpus, place_cores) where the
        # schema dump gives them: the library's process planner gives the plans of a team the set holds those
        # cores (heuristic_params_t::place_cores), which no case of the plan check has.
        self.cpuset_cpus = cpuset_cpus
        self.place_cores: Tuple[int, ...] = tuple(place_cores)
        # native_plan_domain_assumed: the plan took the cores of the CPU set as one L3 domain, nothing describing
        # the L3; l3_domain_cores is then those cores.
        self.domain_assumed = domain_assumed
        # The rest of the topology a team takes (team_uarch, native_team_uarch): the cores of the set and of one
        # L3 domain of it, and the machine's cores and domain (0: not described), for a team the set does not hold.
        self.cpuset_cores = cpuset_cores
        self.set_domain = set_domain
        self.machine_cores = machine_cores
        self.machine_domain = machine_domain
        # UarchParams::flags: the flags of the machine model set (of MODEL_FLAG_KEYS), by the CPU's identity or
        # the item of that name; the rules of the types that declare them read them (plan.Machine.flags).
        self.flags: FrozenSet[str] = frozenset(flags)

    def has(self, flag: str) -> bool:
        """native_has_flag: whether the flag of the machine model named flag is set."""
        return flag in self.flags

    @property
    def priced(self) -> bool:
        """native_dot_prices: the cost model prices kernels at dot's dot products a cycle for a
        model ZENDNNL_MATMUL_NATIVE_UARCH sets; otherwise at 2 a cycle on every path.  A build
        without the model priced with its fma_ports."""
        return self.dot_source in ("env", "fma_ports")

    @property
    def accel_priced(self) -> bool:
        """native_accel_terms_t::priced: every term of the accel engine but its rates is set."""
        return all(self.accel.get(k, 0) > 0 for k in MODEL_ACCEL_TERMS)

    def dot_of(self, path: str) -> Dot:
        return self.dot.get(path, DEFAULT_DOT.get(path, Dot(2.0, 6)))

    @property
    def plan_domain(self) -> Optional[int]:
        """The L3 domain the built-in plan uses when domain_threads is unset."""
        return self.l3_domain_cores if self.l3_domain_cores else self.family_l3_cores

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Uarch":
        u = cls()
        for k in cls.FIELDS:
            if d.get(k) is not None:
                setattr(u, k, int(d[k]))
        dot = d.get("dot")
        if isinstance(dot, dict) and dot:
            for name, e in dot.items():
                v = Dot(float(e["ipc"]), int(e["latency"]))
                # A count other than ceil(ipc * latency) is one the model gives.
                if e.get("chains") and int(e["chains"]) != v.chains:
                    v = v._replace(given_chains=int(e["chains"]))
                u.dot[str(name)] = v
            u.dot_source = str(d.get("dot_source") or "default")
            u.mem_cycles = int(d.get("mem_cycles") or 0)
            u.stream_cycles = int(d.get("stream_cycles") or 0)
        elif d.get("fma_ports") is not None:
            u.dot = {p: v._replace(ipc=float(u.fma_ports)) for p, v in DEFAULT_DOT.items()}
            u.dot_source = "fma_ports"
        u.flags = frozenset(k for k in MODEL_FLAG_KEYS if d.get(k))
        # The accel terms the model's items set (uarch.accel); a zero term is one no item set.
        accel = d.get("accel")
        if isinstance(accel, dict):
            for op, v in (accel.get("rate") or {}).items():
                if v:
                    u.accel["accel_%s_rate" % op] = float(v)
            for k, name in DUMP_ACCEL_TERMS.items():
                if accel.get(name):
                    u.accel[k] = int(accel[name])
        return u

    @classmethod
    def from_hw(cls, hw: Hardware) -> "Uarch":
        """l1d / l2 / l3, the L3 domain and the physical cores from the hardware; family_l3_cores is not in it
        (None)."""
        domain = max(1, hw.l3_domain_threads // (hw.smt or 1)) if hw.l3_domain_threads > 0 else 0
        return cls(l1d_bytes=hw.l1d_kib * 1024, l2_bytes=hw.l2_kib * 1024, l3_bytes=hw.l3_kib * 1024,
                   family_l3_cores=None, l3_domain_cores=domain, physical_cores=hw.physical_cores)

    def with_overrides(self, text: str) -> "Uarch":
        """A copy with "field=value,..." applied (e.g. "family_l3_cores=8"), the machine model's
        "<path>_ipc=v", "<path>_lat=n", "mem_cycles=n", "stream_cycles=n", the flags of the machine model
        (MODEL_FLAG_KEYS, "<flag>=0|1", which leave the source of the rates as it is) and the accel terms
        (MODEL_ACCEL_KEYS) as ZENDNNL_MATMUL_NATIVE_UARCH takes them, and fma_ports, which sets every path's
        ipc.  As the library, it refuses an empty item, a space inside an item and a number that is not
        finite or out of its range."""
        u = Uarch(**{k: getattr(self, k) for k in self.FIELDS}, dot=self.dot, dot_source=self.dot_source,
                  mem_cycles=self.mem_cycles, stream_cycles=self.stream_cycles, accel=self.accel,
                  cpuset_cpus=self.cpuset_cpus, place_cores=self.place_cores, domain_assumed=self.domain_assumed,
                  cpuset_cores=self.cpuset_cores, set_domain=self.set_domain, machine_cores=self.machine_cores,
                  machine_domain=self.machine_domain, flags=self.flags)
        dot_set = False
        for item in [t.strip(" \t") for t in text.split(",")] if text.strip() else []:
            k, eq, v = item.partition("=")
            path, _, field = k.rpartition("_")
            try:
                if not item or any(c.isspace() for c in item):
                    raise ValueError(item)
                if eq and path in DOT_PATHS and field in MODEL_PATH_FIELDS:
                    d = u.dot_of(path)
                    value = _uarch_number(v)
                    if field == "ipc" and not 0 < value <= MODEL_MAX_IPC:
                        raise ValueError(item)
                    if field == "lat" and not (1 <= value <= MODEL_MAX_LAT and value == int(value)):
                        raise ValueError(item)
                    if field == "chains" and not (1 <= value <= MODEL_MAX_CHAINS and value == int(value)):
                        raise ValueError(item)
                    u.dot[path] = (d._replace(ipc=value) if field == "ipc" else d._replace(latency=int(value))
                                   if field == "lat" else d._replace(given_chains=int(value)))
                    u.dot_source = "env"
                    dot_set = True
                    continue
                if eq and k in MODEL_ACCEL_KEYS:
                    value = _uarch_number(v)
                    top = MODEL_ACCEL_TERMS.get(k)
                    if top is None and not 0 < value <= MODEL_MAX_IPC:
                        raise ValueError(item)
                    if top is not None and not (1 <= value <= top and value == int(value)):
                        raise ValueError(item)
                    u.accel[k] = value if top is None else int(value)
                    continue
                if eq and k in MODEL_MEMORY_KEYS:
                    value = _uarch_number(v)
                    if not (1 <= value <= MODEL_MAX_CYCLES and value == int(value)):
                        raise ValueError(item)
                    setattr(u, k, int(value))
                    u.dot_source = "env"
                    continue
                if eq and k in MODEL_FLAG_KEYS:
                    value = _uarch_number(v)
                    if value not in (0, 1):
                        raise ValueError(item)
                    u.flags = u.flags | {k} if value == 1 else u.flags - {k}
                    continue
                if not eq or k not in self.FIELDS:
                    raise ValueError(item)
                setattr(u, k, int(v))
                # A pinned topology holds for every team (team_uarch): the cores replace those of the set, of its
                # places and of the machine; the L3 domain those of the set and of the machine.
                if k == "physical_cores":
                    u.cpuset_cores = u.machine_cores = int(v)
                    u.place_cores = ()
                elif k == "l3_domain_cores":
                    u.set_domain = u.machine_domain = int(v)
                if k == "fma_ports":
                    u.dot = {p: d._replace(ipc=float(u.fma_ports)) for p, d in u.dot.items()}
                    u.dot_source = "fma_ports"
            except (ValueError, OverflowError):
                raise SchemaError("bad uarch override %r (fields: %s, <path>_ipc, <path>_lat, mem_cycles, "
                                  "stream_cycles, %s, accel_<op>_rate, %s; paths: %s; ops: %s)"
                                  % (item, ", ".join(self.FIELDS), ", ".join(MODEL_FLAG_KEYS),
                                     ", ".join(MODEL_ACCEL_TERMS), ", ".join(DOT_PATHS),
                                     ", ".join(ACCEL_OPS))) from None
        if dot_set:
            u.fma_ports = max(1, int(math.floor(u.dot_of("bf16").ipc + 0.5)))
        return u

    @property
    def complete(self) -> bool:
        """Every field the heuristic reads is known; the L3 domain may come from either field."""
        return self.plan_domain is not None and all(
            getattr(self, k) is not None for k in self.FIELDS if k not in ("family_l3_cores", "l3_domain_cores"))

    def to_dict(self) -> Dict[str, Any]:
        d = {k: getattr(self, k) for k in self.FIELDS}
        d["dot"] = {p: {"ipc": v.ipc, "latency": v.latency, "chains": v.chains} for p, v in self.dot.items()}
        d["dot_source"] = self.dot_source
        d["mem_cycles"] = self.mem_cycles
        d["stream_cycles"] = self.stream_cycles
        d["priced"] = self.priced
        d.update((k, k in self.flags) for k in MODEL_FLAG_KEYS)
        d["accel"] = dict({"rate": {o: float(self.accel.get("accel_%s_rate" % o, 0.0)) for o in ACCEL_OPS}},
                          **{name: int(self.accel.get(k, 0)) for k, name in DUMP_ACCEL_TERMS.items()},
                          priced=self.accel_priced)
        return d


class Schema:
    """Keys, match keys, features, kernel registry and hardware of one dump."""

    def __init__(self, doc: Dict[str, Any], source: str = "<dict>"):
        if not isinstance(doc, dict):
            raise SchemaError("%s: the schema is not a JSON object" % source)
        self.doc = doc
        self.source = source
        self.origin = str(doc.get("origin", ""))
        keys = doc.get("keys")
        if isinstance(keys, dict):
            keys = [dict(v, name=k) for k, v in keys.items()]
        if not keys:
            raise SchemaError("%s: the schema has no keys" % source)
        self.keys = [KeySpec(d, i) for i, d in enumerate(keys)]
        self.key_map = {k.name: k for k in self.keys}
        mk = doc.get("match_keys", {})
        self.match_keys = {k: "any" for k in mk} if isinstance(mk, list) else dict(mk)
        feats = doc.get("features", [])
        self.features = [f["name"] if isinstance(f, dict) else str(f) for f in feats]
        kernels = doc.get("kernels") or doc.get("registry") or doc.get("kernel_caps") or []
        self.kernels = [KernelCaps(d) for d in kernels]
        # The wide calls of the per-channel INT8 tile (kNativeInt8WideCols, the rows of the kernels of that
        # width); none in a dump of a build without them.
        wide = doc.get("int8_wide") or {}
        self.int8_wide_cols = int(wide.get("cols") or 0)
        self.int8_wide_max_mr = int(wide.get("max_mr") or 0)
        # The quantizers of a source the INT8 tile region runs (kNativeSrcQuants); none in a dump of a build
        # before them, whose region quantizes per token alone, on the per-channel s8 and the s4 routes, of a
        # weight of no GGML format.
        self.src_quants = [str(q.get("name", "")) for q in doc.get("src_quants") or []]
        tables = _descriptions(doc)
        # The GGML formats of the dump's ggml block; none in a dump of a build without them, even one whose other
        # formats are the fixture's (_descriptions).
        self.formats = {f.name: f for f in map(Format, list(tables["formats"])
                                               + ggml_formats(tables["formats"], doc.get("ggml") or []))}
        self.families = {f.name: f for f in map(Family, tables["families"])}
        hw = doc.get("hw") or doc.get("hardware") or doc.get("native_hw")
        self.hw = Hardware(hw) if hw else None
        if doc.get("uarch"):
            self.uarch: Optional[Uarch] = Uarch.from_dict(doc["uarch"])
        elif self.hw is not None:
            self.uarch = Uarch.from_hw(self.hw)
        else:
            self.uarch = None
        if self.uarch is not None and self.hw is not None:
            u, hw = self.uarch, self.hw
            u.cpuset_cpus, u.cpuset_cores, u.set_domain = hw.cpuset_cpus, hw.cpuset_cores, hw.cpuset_l3_cores
            u.place_cores, u.domain_assumed = hw.place_cores, hw.domain_assumed
            u.machine_cores = hw.physical_cores
            u.machine_domain = max(1, hw.l3_domain_threads // max(1, hw.smt)) if hw.l3_domain_threads else 0
        # The machine's value of every version 2 hardware key the dump gives.
        match = doc.get("hw_match")
        if isinstance(match, dict):
            self.hw_match: Dict[str, Any] = dict(match)
        else:
            self.hw_match = self.hw.match_fields(self.uarch) if self.hw is not None else {}

    def key(self, name: str) -> KeySpec:
        try:
            return self.key_map[name]
        except KeyError:
            raise SchemaError("unknown config key %r" % (name,))

    def check_problems(self, problems: Iterable[Any]) -> None:
        """SchemaError, naming the schema, for problems of weight types it does not hold: the GGML formats of a
        problem list that a dump of a library without them (no ggml block) does not describe, which its library
        plans as calls of their storage formats."""
        missing = sorted({p.dtype for p in problems if p.dtype not in self.formats})
        if not missing:
            return
        ggml = [d for d in missing if d in GGML_FAMILIES]
        raise SchemaError("the schema %s holds no weight type %s%s: tune them with the schema dump of a library "
                          "that has them, or leave out their problems" % (
                              self.source, ", ".join(missing),
                              " (GGML formats: its dump has no ggml block of %s)" % ", ".join(ggml) if ggml else ""))

    def caps(self, kind: str, nr: int, scheme: Optional[str] = None) -> Optional[KernelCaps]:
        """native_kernel_registry_t::caps: the kernels of kind at width nr; for INT8 and INT4
        the family that serves scheme (the INT4 kernels of one group over K serve per_channel,
        the INT4 group kernels per_group).  Without a scheme, as the library's caps(kind, nr):
        the per-channel INT8 kernels, the INT4 group kernels."""
        if scheme is None:
            first = next((r for f in self.formats.values() for r in f.routes if r.family == kind), None)
            scheme = route_scheme(first) if first is not None else INT8_SCHEME
        for c in self.kernels:
            if c.kind == kind and c.nr == nr and (kind not in INT8_KINDS or c.serves(scheme)):
                return c
        return None

    def covers(self, kind: str, mr: int, nr: int, scheme: Optional[str] = None) -> bool:
        """native_kernel_registry_t::covers (with the scheme for INT8 and INT4): a kernel for
        every row count 1 .. mr at nr."""
        c = self.caps(kind, nr, scheme)
        return c is not None and 1 <= mr <= c.max_mr

    def nr_widths(self, kind: str) -> List[int]:
        return sorted({c.nr for c in self.kernels if c.kind == kind})

    def route_of(self, dtype: str, scheme: str = INT8_SCHEME, one_group: bool = False) -> Route:
        """native_problem_t::route of a weight of type dtype, a route of the vector engine: of a
        quantized format its route of the INT8 scheme, the kernels of one group over K for one
        group over K of a format of group scales only (where the registry has them: a build
        without them runs the group kernels for every weight of the format); of another format
        the last of its routes the registry has kernels for."""
        f = self.formats[dtype]
        vec = f.vec_routes()
        if f.quantized:
            if one_group and f.grouped and any(
                    c.kind == r.family and c.serves("per_channel")
                    for r in vec if "per_channel" in r.schemes for c in self.kernels):
                scheme = "per_channel"
            return next(r for r in vec if scheme in r.schemes)
        route = vec[0]
        for r in vec[1:]:
            if any(c.kind == r.family for c in self.kernels):
                route = r
        return route

    def route(self, p: Any) -> Route:
        """The route of problem p's tiles (a group of 0 is one group over K)."""
        return self.route_of(p.dtype, p.int8_scheme, p.group == 0 or p.group >= p.k)

    def path_of(self, p: Any) -> str:
        """The compute path of problem p's kernels."""
        family = self.families.get(self.route(p).family)
        return family.path if family is not None else "fp32"

    def dot_of(self, p: Any) -> Dot:
        """The machine model of problem p's kernels (UarchParams::dot), the class default without
        a uarch."""
        path = self.path_of(p)
        return self.uarch.dot_of(path) if self.uarch is not None else DEFAULT_DOT.get(path, Dot(2.0, 6))

    def route_max_mr(self, route: Route, nv: int) -> int:
        """Rows per call of the INT8 kernels of route at nr 16 nv: its own for an INT8 route,
        the per-channel kernels' (the channel class) for a float one, whose plan carries them
        unread."""
        if route.cls == "rows":
            route = next(r for f in self.formats.values() for r in f.routes if r.cls == "channel")
        c = self.caps(route.family, 16 * nv, route_scheme(route))
        return c.max_mr if c else 0

    def kind_of(self, dtype: str) -> str:
        """The kernels a problem of weight type dtype plans for."""
        return self.route_of(dtype).family

    def summary(self) -> str:
        lines = ["schema %s (%s)" % (self.source, self.origin or "dump")]
        lines.append("hardware fields: %s" % (json.dumps(self.hw_match) if self.hw_match else "none"))
        lines.append("uarch: %s" % (self.uarch.to_dict() if self.uarch else "none"))
        for k in self.keys:
            rng = ("/".join(map(str, k.values)) if k.values is not None
                   else "%s .. %s" % (k.min, k.max))
            lines.append("  %-20s %-5s default=%-10s %-22s applies=%-4s bits=%s" % (
                k.name, k.type, "auto" if k.default is None else k.format(k.default),
                rng, k.applies, k.bits))
        for c in self.kernels:
            lines.append("  kernel %-4s nr=%-3d max_mr=%-2d mask=%#x k_unit=%d%s" % (
                c.kind, c.nr, c.max_mr, c.mr_mask, c.k_unit,
                " schemes=%s" % "/".join(c.schemes) if c.schemes else ""))
        return "\n".join(lines)


def schema_diff(a: Schema, b: Schema) -> List[str]:
    """Differences of keys and kernels between two schemas (e.g. fixture vs dump)."""
    out = []
    names_a, names_b = [k.name for k in a.keys], [k.name for k in b.keys]
    for n in names_a:
        if n not in b.key_map:
            out.append("key %s only in %s" % (n, a.source))
    for n in names_b:
        if n not in a.key_map:
            out.append("key %s only in %s" % (n, b.source))
    common = [n for n in names_a if n in b.key_map]
    if common != [n for n in names_b if n in a.key_map]:
        out.append("key order differs")
    for n in common:
        ka, kb = a.key_map[n], b.key_map[n]
        for attr in ("type", "default", "auto", "min", "max", "values", "multiple_of", "applies", "bits"):
            if getattr(ka, attr) != getattr(kb, attr):
                out.append("key %s: %s %r vs %r" % (n, attr, getattr(ka, attr), getattr(kb, attr)))
    ka = {(c.kind, c.nr, "/".join(c.served)): (c.mr_mask, c.max_mr, c.k_unit) for c in a.kernels}
    kb = {(c.kind, c.nr, "/".join(c.served)): (c.mr_mask, c.max_mr, c.k_unit) for c in b.kernels}
    for k in sorted(set(ka) | set(kb)):
        if ka.get(k) != kb.get(k):
            scheme = " (%s)" % k[2] if k[2] else ""
            out.append("kernel %s nr %d%s: %r vs %r" % (k[0], k[1], scheme, ka.get(k), kb.get(k)))
    return out


def extract_schema_json(text: str) -> str:
    """The JSON between the SchemaDump markers of a gtest log, or text itself."""
    b = text.find(BEGIN_MARK)
    if b < 0:
        return text
    e = text.find(END_MARK, b)
    if e < 0:
        raise SchemaError("%s without %s" % (BEGIN_MARK, END_MARK))
    body = text[b + len(BEGIN_MARK):e]
    i, j = body.find("{"), body.rfind("}")
    if i < 0 or j < i:
        raise SchemaError("no JSON object between the schema markers")
    return body[i:j + 1]


# The blocks that describe the machine a dump was made on.
MACHINE_BLOCKS = ("hw", "uarch", "hw_match")


def with_machine(doc: Dict[str, Any], machine: Dict[str, Any]) -> Dict[str, Any]:
    """doc with the values of machine's hw, uarch and hw_match, in doc's fields and order.

    fixtures/schema_dump.json describes an example machine whatever machine its dump
    came from: the planner's test compares only these blocks' field names."""
    out = dict(doc)
    missing: List[str] = []
    for block in MACHINE_BLOCKS:
        if block not in doc:
            continue
        values = machine.get(block) or {}
        missing += ["%s.%s" % (block, k) for k in doc[block] if k not in values]
        out[block] = {k: values.get(k) for k in doc[block]}
    if missing:
        raise SchemaError("the example machine has no %s: give it a value" % ", ".join(missing))
    return out


def schema_text(doc: Dict[str, Any], width: int = 112) -> str:
    """A schema document in the layout of fixtures/schema_dump.json: an object's
    entries and a list's objects one per line, a list of names wrapped at width."""
    def compact(v: Any) -> str:
        return json.dumps(v, separators=(", ", ": "))

    def member(name: str, v: Any) -> List[str]:
        head = "  %s: " % json.dumps(name)
        if isinstance(v, dict) and v:
            items = list(v.items())
            return [head + "{"] + ["    %s: %s%s" % (json.dumps(k), compact(x), "," if i < len(items) - 1 else "")
                                   for i, (k, x) in enumerate(items)] + ["  }"]
        if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
            return [head + "["] + ["    %s%s" % (compact(x), "," if i < len(v) - 1 else "")
                                   for i, x in enumerate(v)] + ["  ]"]
        if isinstance(v, list) and v:
            rows: List[List[Any]] = [[]]
            for x in v:
                if rows[-1] and len("    " + ", ".join(json.dumps(y) for y in rows[-1] + [x]) + ",") > width:
                    rows.append([])
                rows[-1].append(x)
            return [head + "["] + ["    %s%s" % (", ".join(json.dumps(x) for x in r), "," if i < len(rows) - 1 else "")
                                   for i, r in enumerate(rows)] + ["  ]"]
        return [head + compact(v)]

    out = ["{"]
    items = list(doc.items())
    for i, (k, v) in enumerate(items):
        lines = member(k, v)
        if i < len(items) - 1:
            lines[-1] += ","
        out += lines
    return "\n".join(out + ["}"]) + "\n"


def load_schema(path: Optional[str] = None, uarch_overrides: Optional[str] = None) -> Schema:
    """The schema of a JSON file or gtest log; fixtures/schema_dump.json when path is None."""
    path = path or FIXTURE
    with open(path, encoding="utf-8") as f:
        text = f.read()
    try:
        doc = json.loads(extract_schema_json(text))
    except json.JSONDecodeError as e:
        raise SchemaError("%s: %s" % (path, e))
    s = Schema(doc, source=path)
    if uarch_overrides:
        s.uarch = (s.uarch or Uarch(family_l3_cores=None)).with_overrides(uarch_overrides)
    return s
