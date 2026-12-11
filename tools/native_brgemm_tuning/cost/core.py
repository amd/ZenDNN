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
"""The planner's cost model (native_cost_model.cpp) line for line: the core.

native_plan_cost() is the modeled time of a plan in cycles of its busiest
worker: kernel calls priced per K step, the weight stream of each L3 domain,
the idle of a stream behind the later calls of a K pass, and the second reads
of row groups from L3.  The terms of a tile (TileTerms: its calls' width and
rows, K passes, groups, L1 fit and L2 share, and the family's accumulator sets
and K passes by rows) are those of the family of the problem's route, its
tile_terms (the INT8 tile's of plan/families/int8.py, which the int4 family
takes too), else the rows terms here.  Every floating-point expression keeps
the library's order of operations (the library builds the model without
contracted multiply-adds), so the planner's comparisons of modeled times come
out the same here.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, NamedTuple, Optional, Sequence, Tuple

from ..schema import fixture_tables

MAX_DOMAINS = 64
# Columns of a slab of each kind's kernels, their widest call (native_slab_cols, the
# families' slab_cols): a wider tile runs it slab by slab.
SLAB_COLS = {f["name"]: f["slab_cols"] for f in fixture_tables()["families"]}
# The widest tile of every kind, whole slabs (kNativeMaxTileCols).
MAX_SLAB_TILE_COLS = 128
# The least dot products a cycle the model takes (kMinIpc).
MIN_IPC = 1e-3
# Dot products a cycle on every path of a machine whose model does not price kernels
# (Uarch.priced; kUnpricedIpc).
UNPRICED_IPC = 2.0
# The memory terms of a machine that has none measured (kDefaultMemCycles, kDefaultStreamCycles).
DEFAULT_MEM_CYCLES = 2400
DEFAULT_STREAM_CYCLES = 600


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def tile_slab_cols(kind: str, nr: int) -> int:
    """native_tile_slab_cols: the columns of one kernel call of kind in a tile nr wide."""
    slab = SLAB_COLS.get(kind, 32)
    return nr if nr < slab else slab


def domain_cores(uarch: Any) -> int:
    """native_plan_domain_cores: the machine's L3 domain cores, else the family's; the rules bounded by the
    cores of an L3 domain read it, whatever domain_threads sets."""
    return max(1, uarch.l3_domain_cores if uarch.l3_domain_cores > 0 else (uarch.family_l3_cores or 0))


def domain_threads(uarch: Any, hp: Dict[str, Any]) -> int:
    """native_plan_domain_threads: domain_threads, else domain_cores."""
    return hp["domain_threads"] if hp["domain_threads"] > 0 else domain_cores(uarch)


def team_threads_cores(threads: int, team: int, cores: int) -> int:
    """native_team_threads_cores: the physical cores threads threads of a team of team threads run on, of the cores
    the team runs on: on more threads than those cores the team takes them in order, as its domains do, threads
    times cores over team, rounded up; else one a thread, at most the cores; threads where the cores are unknown."""
    if cores <= 0:
        return threads
    if team <= cores:
        return min(threads, cores)
    return ceil_div(threads * cores, team)


def places_threads_cores(threads: int, team: int, place_cores: Sequence[int]) -> int:
    """native_places_threads_cores: the physical cores the first threads threads of a team of team threads run on,
    of place_cores, the physical cores of the first n of its places at n - 1 of regular places (native_place_cores:
    no two share a core, each holds the same number of cores; the plan's team_place_cores gives no other): of each
    place, the cores it adds to those before it, at most the threads the team binds there (one a place; on more
    threads than places, team / places each, one more on the first team % places)."""
    places = len(place_cores)
    share = team // places if team > places else 1
    rest = team % places if team > places else 0
    left, cores, before = threads, 0, 0
    for i in range(places):
        if left <= 0:
            break
        held = min(left, share + (1 if i < rest else 0))
        cores += min(held, place_cores[i] - before)
        before = place_cores[i]
        left -= held
    return cores


def link_threads(uarch: Any, hp: Dict[str, Any]) -> int:
    """native_plan_link_threads: the threads of a domain whose link the memory terms divide, the domain's cores
    for a team on shared cores (heuristic_plan's shared_cores, not a key), else domain_threads."""
    return domain_cores(uarch) if hp.get("shared_cores", False) else domain_threads(uarch, hp)


def mem_cycles(uarch: Any, hp: Dict[str, Any]) -> float:
    """native_plan_mem_cycles: cm_mem_cycles, else the machine's (2400 where not measured) over
    the square root of the threads of the domain's link."""
    if hp["cm_mem_cycles"] > 0:
        return float(hp["cm_mem_cycles"])
    cycles = getattr(uarch, "mem_cycles", 0) or DEFAULT_MEM_CYCLES
    return float(cycles) / math.sqrt(link_threads(uarch, hp))


def stream_cycles(uarch: Any, hp: Dict[str, Any]) -> int:
    """native_plan_stream_cycles: cm_stream_cycles, else (at -1) the machine's (600 where not
    measured)."""
    if hp["cm_stream_cycles"] >= 0:
        return int(hp["cm_stream_cycles"])
    return int(getattr(uarch, "stream_cycles", 0) or DEFAULT_STREAM_CYCLES)


def tall_pct(uarch: Any, hp: Dict[str, Any]) -> float:
    """native_plan_tall_pct."""
    if hp["cm_tall_pct"] >= 0:
        return float(hp["cm_tall_pct"])
    doublings = math.log2(link_threads(uarch, hp) / 8.0)
    return min(max(12.5 * doublings, 0.0), 50.0)


def core_streams(uarch: Any, hp: Dict[str, Any]) -> bool:
    """native_plan_core_streams: one core streams slower than its share of the domain's link."""
    return mem_cycles(uarch, hp) < stream_cycles(uarch, hp)


def cost_int8(p: Any, schema: Any) -> bool:
    """native_plan_cost_int8: the INT8 tiles the model prices on their K passes, of a route of
    the channel class."""
    return schema.route(p).cls == "channel"


def weight_bytes(p: Any, schema: Any) -> float:
    """native_plan_weight_bytes: the format's element bytes plus, for a format of group scales
    only, the group's scale per weight element."""
    f = schema.formats[p.dtype]
    elem = f.elem_bits / 8.0
    if not f.grouped:
        return elem
    gs = p.group if p.group > 0 else p.k
    return elem + float(p.scale_bytes) / max(1, gs)


def groups_fit_l3(p: Any, q: Any, uarch: Any, hp: Dict[str, Any], schema: Any) -> bool:
    """native_plan_groups_fit_l3."""
    domains = ceil_div(max(1, q.threads), domain_threads(uarch, hp))
    nbytes = float(p.plan_n) * p.k * (schema.formats[p.dtype].elem_bits / 8.0)
    return nbytes * 100.0 <= float(uarch.l3_bytes) * domains * hp["cm_group_l3_pct"]


def slice_skewed(q: Any, hp: Dict[str, Any]) -> bool:
    """native_plan_slice_skewed."""
    threads = max(1, q.threads)
    tiles = max(1, q.n_tiles)
    return ceil_div(tiles, threads) * threads * 100 >= tiles * hp["cm_group_skew_pct"]


class PlanCost(NamedTuple):
    core: float = 0.0
    memory: float = 0.0
    cycles: float = 0.0
    stream: float = 0.0
    stream_kib: float = 0.0


class TileTerms(NamedTuple):
    """native_tile_terms_t: what the family of a plan's kernels gives the tile model: the columns
    of one call (slab_cols) and of one K pass (pass_cols), the rows of a call, the K of a pass and
    the passes, the weight's groups over K (the calls price their epilogues), whether the later
    calls of a pass read it from L1, the share of L2 the source rows and the B slab of a tile take
    before they are read from L3, the accumulator sets of a call of rows rows at nv vectors over
    which a step takes the path's latency (kernel_sets(rows, nv); None: one), and the K passes and
    their L1 fit of a tile of rows rows where they follow its rows (row_passes(q, p, terms, step_k,
    l1_pct_bytes, rows) -> (passes, l1_fit); None: passes and l1_fit)."""

    slab_cols: int
    pass_cols: int
    mr: int
    kc: int = 1
    passes: int = 1
    groups: int = 0
    l1_fit: bool = False
    l2_share: float = 0.0
    kernel_sets: Optional[Callable[[int, int], int]] = None
    row_passes: Optional[Callable[..., Tuple[int, bool]]] = None


def model_l1_pct(hp: Dict[str, Any]) -> int:
    """The percent of L1 the model weighs a K pass against: l1_pct, all of L1 at -1 (the planner's
    rule)."""
    return hp["l1_pct"] if hp["l1_pct"] > 0 else 100


class TileInputs(NamedTuple):
    """native_tile_inputs_t: what the core of the cost model gives a family's tile terms: the bytes of a
    weight element of the format (elem) and of a source element as the family multiplies it (src_bytes), the
    bytes a tile streams per weight element (wei_bytes: weight_bytes), the percent of L1 a pass is weighed
    against (l1_pct: model_l1_pct) and l1d_bytes times that percent (l1_pct_bytes)."""

    elem: float
    src_bytes: float
    wei_bytes: float
    l1_pct: int
    l1_pct_bytes: int


def tile_inputs(q: Any, p: Any, uarch: Any, hp: Dict[str, Any], schema: Any) -> TileInputs:
    """tile_inputs: the core's inputs of the terms of the tiles of plan q of p."""
    l1_pct = model_l1_pct(hp)
    return TileInputs(schema.formats[p.dtype].elem_bits / 8.0, schema.families[q.kind].operand_bits / 8.0,
                      weight_bytes(p, schema), l1_pct, uarch.l1d_bytes * l1_pct)


def rows_tile_terms(q: Any, p: Any, uarch: Any, hp: Dict[str, Any], schema: Any,
                    inputs: TileInputs) -> Optional[TileTerms]:
    """native_rows_tile_terms: the terms of a tile of the rows routes: calls of the slab of its kernels at
    the plan's rows, K passes of kc whose later calls read from L1 where the pass's B slab and A rows fit the
    model's share of L1, the bf16_l2_pct share of L2."""
    kc = min(max(1, q.kc), p.k)
    l1_fit = (q.nr * inputs.elem + q.mr * inputs.src_bytes) * kc * 100 <= float(uarch.l1d_bytes) * inputs.l1_pct
    return TileTerms(tile_slab_cols(q.kind, q.nr), 0, q.mr, kc=kc, passes=ceil_div(p.k, kc), l1_fit=l1_fit,
                     l2_share=float(uarch.l2_bytes) * hp["bf16_l2_pct"] / 100.0)


def tile_terms(q: Any, p: Any, uarch: Any, hp: Dict[str, Any], schema: Any,
               inputs: TileInputs) -> Optional[TileTerms]:
    """The terms of the tiles of plan q of p on the core's inputs: those of the family of p's route (its
    tile_terms), else the rows terms; None for a plan the model does not price."""
    from ..plan.core import problem_family_plan  # plan.core imports this module
    terms = problem_family_plan(p, schema.route(p).family).tile_terms or rows_tile_terms
    return terms(q, p, uarch, hp, schema, inputs)


class TileModel:
    """tile_model_t: the kernel calls of a tile priced per multiply-add step of the plan's
    kernels, on the terms of the schema's descriptions: the K of a word of the family over the
    planes of the weight's format, the format's element bytes, the family's operand bits and
    vector columns, and on the family's terms of the tile."""

    def __init__(self, q: Any, p: Any, uarch: Any, hp: Dict[str, Any], schema: Any, inputs: TileInputs,
                 terms: TileTerms, full_domains: bool = False):
        self.q, self.p, self.hp = q, p, hp
        self.full = full_domains
        fmt = schema.formats[p.dtype]
        family = schema.families[q.kind]
        self.step_k = family.k_step // fmt.planes
        self.k_steps = float(ceil_div(p.k, self.step_k))
        self.wei_bytes = inputs.wei_bytes
        self.step_bytes = self.step_k * inputs.elem
        self.src_bytes = inputs.src_bytes
        dot = uarch.dot_of(family.path)
        pinned = hp["cm_fma_pipes"]
        self.priced = bool(getattr(uarch, "priced", True))
        if pinned > 0:
            self.ipc = self.epilogue_ipc = float(pinned)
        elif self.priced:
            self.ipc = max(MIN_IPC, dot.ipc)
            self.epilogue_ipc = max(MIN_IPC, uarch.dot_of("fp32").ipc)
        else:
            self.ipc = self.epilogue_ipc = UNPRICED_IPC
        self.latency = max(1, dot.latency)
        self.l1_pct_bytes = inputs.l1_pct_bytes
        self.terms = terms
        self.slab_cols, self.mr = terms.slab_cols, terms.mr
        self.passes, self.groups, self.l1_fit = terms.passes, terms.groups, terms.l1_fit
        self.l2_share = terms.l2_share
        self.slabs = max(1, q.nr // max(1, self.slab_cols))
        self.vectors = float(self.slab_cols) / family.vector_cols
        self.nv = max(1, self.slab_cols // family.vector_cols)
        self.mem_cycles = mem_cycles(uarch, hp)
        self.tall = 1.0 + tall_pct(uarch, hp) / 100.0
        self.stream = stream_cycles(uarch, hp)
        self.dt = domain_threads(uarch, hp)
        self.lt = link_threads(uarch, hp)
        self.team, self.cores = p.threads, uarch.physical_cores
        self.shared = bool(hp.get("shared_cores", False))
        self.places = tuple(hp.get("place_cores") or ())

    def link_price(self, threads: int) -> float:
        """The link's time per KiB for each thread of an L3 domain of threads threads: mem_cycles times threads, at
        most the domain's, over the threads of its link."""
        if self.full or threads >= self.dt:
            return self.mem_cycles * (float(self.dt) / self.lt)
        return self.mem_cycles * threads / self.lt

    def domain_threads(self, w0: int, w1: int) -> int:
        """The threads of an L3 domain of the workers w0 .. w1 - 1 its prices take: all of a full domain's, priced
        as full domains."""
        return self.dt if self.full or w1 - w0 >= self.dt else max(1, w1 - w0)

    def core_floor(self, w0: int, w1: int) -> float:
        """The least time per KiB for each of the workers w0 .. w1 - 1 of an L3 domain: the one-core rate (the
        stream cycles, at most mem_cycles) of each core they stream on, which on shared cores their threads share
        (domain_cores)."""
        one = min(float(self.stream), self.mem_cycles)
        if not self.shared:
            return one
        threads, cores = self.domain_threads(w0, w1), self.domain_cores(w0, w1)
        return one if cores >= threads else one * threads / cores

    def domain_cores(self, w0: int, w1: int) -> int:
        """The physical cores the workers w0 .. w1 - 1 of an L3 domain on shared cores stream on: where the plan has
        the cores of the team's places (hp place_cores), their share of the cores of the places of all the plan's
        workers (places_threads_cores), the workers sharing those cores evenly; else, and priced as full domains,
        the team's proportion of the domain's threads (team_threads_cores); at least 1."""
        threads = self.domain_threads(w0, w1)
        if self.full or not self.places:
            return max(1, team_threads_cores(threads, self.team, self.cores))
        workers = max(1, self.q.threads)
        cores = places_threads_cores(self.q.threads, self.team, self.places)
        return min(max((threads * cores + workers - 1) // workers, 1), threads)

    def domain_price(self, w0: int, w1: int) -> float:
        """Cycles per KiB each of the workers w0 .. w1 - 1 of an L3 domain streams weights in: its link's time per
        KiB for them (link_price), at least the one-core rate of the cores they stream on (core_floor); mem_cycles
        for a full domain of one thread a core.  Priced as full domains, every domain at the price of a full one."""
        return max(self.core_floor(w0, w1), self.link_price(max(1, w1 - w0)))

    def link_bound(self, w0: int, w1: int) -> bool:
        """The link of an L3 domain of the workers w0 .. w1 - 1 limits their streams: its time per KiB for them is
        above the least the cores they stream on take (core_floor)."""
        return self.link_price(max(1, w1 - w0)) > self.core_floor(w0, w1)

    def idle_tiles(self, tiles: int, link_bound: bool) -> float:
        return float(min(tiles, self.hp["cm_sync_tiles"])) if link_bound else float(tiles)

    def call(self, rows: int, from_l2: bool) -> float:
        hp = self.hp
        fma = rows * self.vectors / self.ipc
        if rows > hp["cm_short_rows"]:
            fma *= self.tall
        per = max(fma, self.step_floor(rows))
        if from_l2:
            per = max(per, self.slab_cols * self.step_bytes / max(1, hp["cm_l2_bytes"]))
        return per * self.k_steps + float(self.groups) * rows * self.vectors / self.epilogue_ipc

    def step_floor(self, rows: int) -> float:
        """Cycles a step of a call of rows rows takes at least: cm_fma_lat, or the path's
        latency over the accumulator sets of the call's kernel."""
        if self.hp["cm_fma_lat"] > 0:
            return float(self.hp["cm_fma_lat"])
        sets = self.terms.kernel_sets(rows, self.nv) if self.terms.kernel_sets is not None else 1
        return float(self.latency) / sets

    def tile(self, rows: int) -> "tuple[float, float]":
        """(core, idle) of a tile of rows rows."""
        if rows <= 0:
            return 0.0, 0.0
        p, q, hp = self.p, self.q, self.hp
        passes, l1_fit = self.passes, self.l1_fit
        if self.terms.row_passes is not None:
            passes, l1_fit = self.terms.row_passes(q, p, self.terms, self.step_k, self.l1_pct_bytes, rows)
        full, rest = rows // self.mr, rows % self.mr
        calls = full + (1 if rest > 0 else 0)
        first = self.call(self.mr if full > 0 else rest, False)
        if full > 0:
            later = (full - 1) * self.call(self.mr, not l1_fit) + (self.call(rest, not l1_fit) if rest > 0 else 0.0)
        else:
            later = 0.0
        core = self.slabs * (first + later + float(passes) * calls * hp["cm_call_cycles"])
        if (rows * self.src_bytes + q.nr * self.wei_bytes) * float(p.k) > self.l2_share:
            core += rows * float(p.k) * self.src_bytes / 1024.0 * hp["cm_l3_cycles"]
        per_pass = self.slabs * later / passes
        idle = passes * max(0.0, per_pass - float(hp["cm_prefetch_kib"]) * self.mem_cycles)
        return core, idle

    def combine(self, core: float, memory: float) -> float:
        return max(core, memory) + self.hp["cm_overlap_pct"] / 100.0 * min(core, memory)


def _any_team(q: Any, schema: Any) -> bool:
    """native_row_groups_any_shape: the partition's row groups of q's kernels take any team and column count (in a
    build with them)."""
    from ..plan.core import any_team_family  # plan.core imports this module
    return any_team_family(q.kind, schema)


def _row_group_rows(m: int, unit: int, rg: int, row_groups: int) -> int:
    units = (m + unit - 1) // unit
    r0 = min(m, units * rg // row_groups * unit)
    r1 = min(m, units * (rg + 1) // row_groups * unit)
    return r1 - r0


def plan_cost(q: Any, p: Any, uarch: Any, hp: Dict[str, Any], schema: Any, full_domains: bool = False) -> PlanCost:
    """native_plan_cost: the modeled time of plan q of p; zero for a plan of a route the model
    does not price.  With full_domains every domain streams, and its link limits the streams, as a full one
    does."""
    route = schema.route(p)
    if (not route.priced or q.nr < 1 or q.mr < 1 or q.mb < 1 or q.threads < 1 or q.n_tiles < 1
            or q.m_blocks < 1):
        return PlanCost()
    inputs = tile_inputs(q, p, uarch, hp, schema)
    terms = tile_terms(q, p, uarch, hp, schema, inputs)
    if terms is None:
        return PlanCost()
    model = TileModel(q, p, uarch, hp, schema, inputs, terms, full_domains)
    m = p.m
    tile_kib = float(q.nr) * p.k * model.wei_bytes / 1024.0
    workers = q.threads
    g = q.col_groups
    dt = domain_threads(uarch, hp)
    domains = min(ceil_div(workers, dt), MAX_DOMAINS)

    def first_of(d: int) -> int:
        return d * dt

    def end_of(d: int) -> int:
        return workers if d == domains - 1 else min(workers, (d + 1) * dt)

    domain_kib = [0.0] * MAX_DOMAINS

    def occupancy(d: int) -> int:
        return max(1, end_of(d) - first_of(d))

    def domain_cycles(d: int) -> float:
        return domain_kib[d] * model.domain_price(first_of(d), end_of(d)) / occupancy(d)

    def share_kib(d: int) -> float:
        return domain_kib[d] / max(1, end_of(d) - first_of(d))

    out = [0.0, 0.0, 0.0, 0.0, 0.0]

    def keep(core: float, memory: float, stream: float, d: int) -> None:
        cycles = model.combine(core, memory)
        if cycles > out[2]:
            out[0], out[1], out[2], out[3], out[4] = core, memory, cycles, stream, share_kib(d)

    if q.unit_tiles == 0 and g > 0 and workers % g == 0 and q.n_tiles % g == 0:
        row_groups = workers // g
        cols = q.n_tiles // g
        unit = max(1, q.row_unit)
        weight_kib = float(q.n_tiles) * tile_kib
        l3_share_kib = float(uarch.l3_bytes) * hp["l3_pct"] / 100.0 / 1024.0
        reuse = weight_kib / ceil_div(workers, dt) * hp["cm_reuse_pct"] / 100.0 <= l3_share_kib
        rereads = [False] * MAX_DOMAINS
        for d in range(domains):
            a, b = first_of(d), end_of(d)
            reads = 0
            rg = a // g
            while rg * g < b:
                if _row_group_rows(m, unit, rg, row_groups) > 0:
                    reads += min(b, (rg + 1) * g) - max(a, rg * g)
                rg += 1
            domain_kib[d] = ((min(g, reads) if reuse else reads) * cols) * tile_kib
            rereads[d] = reuse and reads > g
        for rg in range(row_groups):
            rows = _row_group_rows(m, unit, rg, row_groups)
            if rows <= 0:
                continue
            core = idle = 0.0
            m0 = 0
            while m0 < rows:
                tc, ti = model.tile(min(q.mb, rows - m0))
                core += tc
                idle += ti
                m0 += q.mb
            l3 = cols * tile_kib * hp["cm_l3_cycles"]
            last_domain = min(domains - 1, ((rg + 1) * g - 1) // dt)
            for d in range(min(domains - 1, rg * g // dt), last_domain + 1):
                reread = l3 if rereads[d] else 0.0
                link = model.link_bound(first_of(d), end_of(d))
                keep(cols * core, domain_cycles(d) + model.idle_tiles(cols, link) * idle + reread,
                     domain_cycles(d) + reread, d)
        return PlanCost(*out)
    if q.unit_tiles == 0 and 0 < g <= workers and g <= q.n_tiles and _any_team(q, schema):
        # Row groups of g adjacent workers, the last of the workers left, as the partition takes them: a group's
        # rows in proportion to its workers, its tiles (its row blocks of each column, column by column) split
        # evenly over its workers.
        unit = max(1, q.row_unit)
        row_units = (m + unit - 1) // unit

        def row_at(w: int) -> int:
            return min(m, row_units * w // workers * unit)

        def share_of(w: int) -> "tuple[int, int, int, int, int, int]":
            """(tiles, of them the last row block of a column, first column, one past the last, first tile of its
            group's order, row blocks of a column of its group) of worker w."""
            g0 = w // g * g
            size = min(g, workers - g0)
            blocks = (row_at(g0 + size) - row_at(g0) + q.mb - 1) // q.mb
            n = blocks * q.n_tiles
            u0, u1 = n * (w - g0) // size, n * (w - g0 + 1) // size
            if u1 <= u0:
                return 0, 0, 0, 0, 0, 1
            return u1 - u0, u1 // blocks - u0 // blocks, u0 // blocks, (u1 - 1) // blocks + 1, u0, blocks

        weight_kib = float(q.n_tiles) * tile_kib
        l3_share_kib = float(uarch.l3_bytes) * hp["l3_pct"] / 100.0 / 1024.0
        reuse = weight_kib / ceil_div(workers, dt) * hp["cm_reuse_pct"] / 100.0 <= l3_share_kib
        rereads = [False] * MAX_DOMAINS
        for d in range(domains):
            a, b = first_of(d), end_of(d)
            reads, spans, whole = 0, [], False
            g0 = a // g * g
            while g0 < b:
                g1 = min(workers, g0 + g)
                w0, w1 = max(a, g0), min(b, g1)
                first, end = q.n_tiles, 0
                for w in range(w0, w1):
                    count, _, c0, c1, _, _ = share_of(w)
                    if count:
                        reads += c1 - c0
                        first, end = min(first, c0), max(end, c1)
                if end > first:
                    if w0 == g0 and w1 == g1:
                        whole = True
                    elif len(spans) < 2:
                        spans.append((first, end))
                g0 += g
            if whole:
                distinct = q.n_tiles
            else:
                distinct = sum(e - f for f, e in spans)
                if len(spans) == 2:
                    distinct -= max(0, min(spans[0][1], spans[1][1]) - max(spans[0][0], spans[1][0]))
            domain_kib[d] = (distinct if reuse else reads) * tile_kib
            rereads[d] = reuse and reads > distinct
        full_core, full_idle = model.tile(q.mb)
        for g0 in range(0, workers, g):
            size = min(g, workers - g0)
            rows = row_at(g0 + size) - row_at(g0)
            if rows <= 0:
                continue
            blocks = ceil_div(rows, q.mb)
            last_core, last_idle = model.tile(rows - (blocks - 1) * q.mb)
            for w in range(g0, g0 + size):
                count, lasts, c0, c1, u0, wb = share_of(w)
                if count == 0:
                    continue
                d = min(domains - 1, w // dt)
                cols = c1 - c0
                reread = cols * tile_kib * hp["cm_l3_cycles"] if rereads[d] else 0.0
                stream = domain_cycles(d) + reread
                # The stream idles behind each of the worker's tiles, of its first idle_tiles columns.
                end = min(u0 + count, (c0 + int(model.idle_tiles(cols, model.link_bound(first_of(d), end_of(d))))) * wb)
                idled = max(0, end - u0)
                idled_lasts = end // wb - u0 // wb if idled > 0 else 0
                keep((count - lasts) * full_core + lasts * last_core,
                     stream + (idled - idled_lasts) * full_idle + idled_lasts * last_idle, stream, d)
        return PlanCost(*out)
    last = m - (q.m_blocks - 1) * q.mb
    full_core, full_idle = model.tile(q.mb)
    last_core, last_idle = model.tile(last)
    mbs = q.m_blocks
    tiles = mbs * q.n_tiles
    n_inner = q.traversal == "n_inner"
    per, extra = tiles // workers, tiles % workers
    first_last = (mbs - 1) * q.n_tiles
    col_step = (per // mbs, (per + 1) // mbs)
    row_step = (per % mbs, (per + 1) % mbs)

    class Walk:
        __slots__ = ("t0", "col", "row", "err")

        def __init__(self) -> None:
            self.t0 = self.col = self.row = self.err = 0

    def step(c: Walk) -> "tuple[int, int, int]":
        """(count, lasts, cols) of the next worker's share."""
        c.err += extra
        longer = 1 if c.err >= workers else 0
        if longer:
            c.err -= workers
        count = per + longer
        col = c.col + col_step[longer]
        row = c.row + row_step[longer]
        if row >= mbs:
            row -= mbs
            col += 1
        lasts = cols = 0
        if count > 0:
            if not n_inner:
                lasts = col - c.col
                cols = (col - 1 if row == 0 else col) - c.col + 1
            else:
                t1 = c.t0 + count
                lasts = max(0, t1 - max(c.t0, first_last))
                cols = min(q.n_tiles, count)
        c.t0 += count
        c.col = col
        c.row = row
        return count, lasts, cols

    c = Walk()
    for d in range(domains):
        for _ in range(first_of(d), end_of(d)):
            domain_kib[d] += step(c)[2] * tile_kib
    c = Walk()
    for d in range(domains):
        memory = domain_cycles(d)
        link = model.link_bound(first_of(d), end_of(d))
        for _ in range(first_of(d), end_of(d)):
            count, lasts, cols = step(c)
            if count == 0:
                continue
            fulls = count - lasts
            core = fulls * full_core + lasts * last_core
            idle = model.idle_tiles(cols, link) * (full_idle if mbs > 1 or lasts == 0 else last_idle)
            keep(core, memory + idle, memory, d)
    return PlanCost(*out)
