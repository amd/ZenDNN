#!/usr/bin/env python3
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
"""A fake moe_replay: the driver's arguments, environment and output lines,
over a smooth cost model with seeded log-normal noise.  It times nothing and
its numbers mean nothing about any machine.

    python3 backends/synthetic.py --shape E=128,H=2048,I=768,topk=8,act=silu --dtype s8 --tokens 8 \\
        --routing zipf:1.0 [--routings 1] [--layers 4] [--iters 30] [--warmup 3] [--threads 32] [--check 1]
        [--name t] [--seed 1]

It reads ZENDNNL_GRP_MATMUL_ALGO (4, else an ERROR line),
ZENDNNL_GRP_MATMUL_NTILE_FLAT_PARALLEL_CONFIG (with config.py, as the library:
a bad clause dropped with a warning) and ZENDNNL_API_LOG_LEVEL (4: a plan line
per call, behind the logger's prefix, from a simplified mirror of the
library's queue planner, gmm_planner.cpp's plan_queue).  In process: run(argv,
env) -> (exit status, output); run_session(sdir) runs a session's manifest as
its run.sh does.

The cost model plants optima: decode calls want units of 3 per thread (E >= 64)
or 4, shared units in 8 chunks and cost_wei_mult 32 for s8 and s4; prompt calls
want about 10 units per thread (prompt_units 12, as small experts round up),
heavy_light on and, for h >= 4096, chunk_rows 32; s8 plans want l2_frac 0.65;
u8_src auto is right on both machines.  Test hooks
(environment): GMT_SYNTH_NOISE and GMT_SYNTH_PROC_NOISE (log-normal sigma per
pass and per process, 0.02 and 0.01), GMT_SYNTH_MACHINE (turin: no f16 kernels,
u8 sources do not pay; venice), GMT_SYNTH_BITS=name=value (a run where a setting
takes that value hashes other output bits), GMT_SYNTH_IGNORE=name (the setting
is dropped silently), GMT_SYNTH_FAIL=name=value (a run where a setting takes
that value fails), GMT_SYNTH_CRASH=name=value (such a run fails after its plan
lines), GMT_SYNTH_SCALE=f (every run's time times f, as another driver build
would run).
"""

from __future__ import annotations

import hashlib
import math
import os
import random
import re
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from grp_matmul_tuning import config as C  # noqa: E402
    from grp_matmul_tuning import planlog as PL  # noqa: E402
    from grp_matmul_tuning import settings as S  # noqa: E402
    from grp_matmul_tuning.problems import read_profiled  # noqa: E402
    from grp_matmul_tuning.results import median  # noqa: E402
else:
    from .. import config as C
    from .. import planlog as PL
    from .. import settings as S
    from ..problems import read_profiled
    from ..results import median

STEP = 32
WEI_BYTES = {"bf16": 2.0, "f16": 2.0, "s8": 1.0, "s4": 0.5}
SRC_BYTES = {"bf16": 2, "f16": 2, "s8": 1, "s4": 1}
# Dot-product rate of one thread (flop/s) and weight bandwidth of one thread (bytes/s).
RATE = {"bf16": 1.2e11, "f16": 0.9e11, "s8": 2.4e11, "s4": 2.0e11}
BANDWIDTH = 9e9


@dataclass(frozen=True)
class Machine:
    l2_bytes: int
    l3_cores: int
    u8_pays: bool
    f16: bool


MACHINES = {"turin": Machine(1 << 20, 8, False, False), "venice": Machine(1 << 20, 8, True, True)}


@dataclass(frozen=True)
class Layer:
    e: int
    h: int
    i: int
    topk: int
    act: str
    dtype: str
    threads: int

    @property
    def n13(self) -> int:
        return 2 * self.i if self.act != "none" else self.i


def _parse_shape(text: str) -> Dict[str, str]:
    out = {}
    for item in text.split(","):
        k, eq, v = item.partition("=")
        if not eq:
            raise ValueError("--shape item %r has no '='" % item)
        out[k.strip()] = v.strip()
    return out


def parse_args(argv: Sequence[str]) -> Dict[str, str]:
    known = {"--shape", "--dtype", "--group", "--tokens", "--routing", "--layers", "--iters", "--warmup",
             "--threads", "--check", "--name", "--seed", "--routings", "--scale-dt"}
    out: Dict[str, str] = {}
    it = iter(argv)
    for a in it:
        if a not in known:
            raise ValueError("unknown argument %r" % a)
        try:
            out[a[2:]] = next(it)
        except StopIteration:
            raise ValueError("%s needs a value" % a) from None
    for k in ("shape", "dtype", "tokens", "routing"):
        if k not in out:
            raise ValueError("--%s is required" % k)
    return out


def _cum(weights: Sequence[float]) -> List[float]:
    out, acc = [], 0.0
    for w in weights:
        acc += w
        out.append(acc)
    return out


def routings(spec: str, L: Layer, tokens: int, seed: int, draws: int = 1) -> List[Tuple[List[int], float]]:
    """(rows of each expert with rows, weight) per routing of a pass: a profiled file's medoids, or `draws`
    uniform or zipf routings."""
    kind, _, arg = spec.partition(":")
    if kind == "profiled":
        return [(list(rows), float(freq)) for rows, freq in read_profiled(arg)]
    if kind not in ("zipf", "uniform"):
        raise ValueError("unknown routing %r" % spec)
    s = float(arg or "1.0") if kind == "zipf" else 0.0
    rng = random.Random("%d/%s/%d/%d/%d" % (seed, spec, L.e, L.topk, tokens))
    weights = [1.0 / (r + 1) ** s for r in range(L.e)]
    cum = _cum(weights)
    out = []
    for _ in range(max(1, draws)):
        perm = list(range(L.e))
        rng.shuffle(perm)
        rows = [0] * L.e
        if tokens * L.topk <= 4096:
            for _t in range(tokens):
                chosen: set = set()
                while len(chosen) < min(L.topk, L.e):
                    chosen.add(rng.choices(range(L.e), cum_weights=cum)[0])
                for x in chosen:
                    rows[perm[x]] += 1
        else:
            total = sum(weights)
            for r, w in enumerate(weights):
                rows[perm[r]] = min(tokens, int(round(tokens * L.topk * w / total)))
        out.append(([r for r in rows if r > 0], 1.0))
    return out


def l2_chunk_cols(K: int, es: int, step: int, budget: int, chunk_rows: int, col_bytes: float) -> int:
    room = float(budget) - float(chunk_rows) * K * es
    cols = int(room / col_bytes)
    return max(int(cols / step) * step, step)


def l2_budget(M: Machine, frac: float) -> int:
    if S.is_builtin("l2_frac", frac):
        return M.l2_bytes * 4 // 5
    return max(int(M.l2_bytes * frac), 1)


def _clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


def plan_call(L: Layer, rows: Sequence[int], k: Dict[str, Any], budget: int, M: Machine) -> Dict[str, Any]:
    """The queue fields plan_queue gives a call (simplified: one tile of STEP columns per kernel call)."""
    n13, k13, n2, k2 = L.n13, L.h, L.h, L.i
    wei, es = WEI_BYTES[L.dtype], SRC_BYTES[L.dtype]
    max_rows = max(rows) if rows else 0
    prompt = max_rows > S.DECODE_MAX_ROWS
    sweep = max_rows > k["sweep_rows"]
    target = (k["prompt_units"] if prompt else k["units"]) * L.threads
    groups: List[Tuple[int, int]] = []
    for r in rows:
        blocks = -(-r // S.DECODE_MAX_ROWS)
        if sweep:
            groups.append((r, blocks))
        else:
            groups += [(min(S.DECODE_MAX_ROWS, r - S.DECODE_MAX_ROWS * b), 1) for b in range(blocks)]
    groups.sort(key=lambda g: -g[0])

    def cost(n: int) -> float:
        return k["cost_wei_mult"] * wei + n

    total = sum(cost(g[0]) for g in groups) or 1.0
    col13, col2 = -(-n13 // STEP), -(-n2 // STEP)

    def pieces(n: int, room: int) -> int:
        return _clamp(int(round(target * cost(n) / total)), 1, room)

    runs = u13 = u2 = 0
    w_bytes = 0.0
    for g_rows, blocks in groups:
        cuts = 1
        if sweep:
            cuts = _clamp(int(round(math.sqrt(pieces(g_rows, col13 * blocks) * g_rows / n13))), 1, blocks)
        runs += cuts
        u13 += _clamp(-(-pieces(g_rows, col13 * cuts) // cuts), 1, col13) * cuts
        c2 = cuts
        if sweep:
            c2 = _clamp(int(round(math.sqrt(pieces(g_rows, col2 * cuts) * g_rows / n2))), 1, cuts)
        u2 += _clamp(-(-pieces(g_rows, col2 * c2) // c2), 1, col2) * c2
        w_bytes += (cuts * n13 * k13 + c2 * n2 * k2) * wei
    shared = not sweep and k["share_chunks"] > 1 and w_bytes >= k["share_mib"] * (1 << 20) * L.threads
    order = k["unit_order"]
    if order == "auto":
        order = "own" if not prompt and L.threads > M.l3_cores else "queue"
    return {
        "units": u13 + u2, "n13": u13, "runs": runs, "sweep": int(sweep),
        "chunk13": l2_chunk_cols(k13, es, STEP, budget, k["chunk_rows"], k13 * wei + 4.0) if sweep else n13,
        "chunk2": l2_chunk_cols(k2, es, STEP, budget, k["chunk_rows"], k2 * wei + 4.0) if sweep else n2,
        "order": order, "shared": int(shared), "share_chunks": k["share_chunks"] if shared else 1,
        "prompt": prompt, "max_rows": max_rows, "active": len(rows), "rows": sum(rows),
    }


def _sq_log2(x: float, opt: float) -> float:
    return math.log2(max(x, 1e-6) / opt) ** 2


def call_time_us(L: Layer, q: Dict[str, Any], k: Dict[str, Any], pk: Dict[str, Any], M: Machine) -> float:
    """The planted cost of one call; a function of its queue fields and the settings that change its work
    without changing them (planlog.signature's extras), so calls of one signature cost the same."""
    wei = WEI_BYTES[L.dtype]
    per_expert = L.n13 * L.h + L.h * L.i
    mem = q["active"] * per_expert * wei / (L.threads * BANDWIDTH)
    comp = 2.0 * q["rows"] * per_expert / (L.threads * RATE[L.dtype])
    t = 1e6 * (max(mem, comp) + 0.25 * min(mem, comp)) + 4.0
    u = q["units"] / (2.0 * L.threads)
    if q["prompt"]:
        f = 1.0 + 0.2 * _sq_log2(u, 10.0)
        if not q["sweep"]:
            f *= 1.10
        else:
            if k["heavy_light"] == "off":
                f *= 1.06
            opt = l2_chunk_cols(L.h, SRC_BYTES[L.dtype], STEP, l2_budget(M, 0.8), 32 if L.h >= 4096 else 64,
                                L.h * wei + 4.0)
            f *= 1.0 + 0.03 * _sq_log2(q["chunk13"], opt)
        cwm_opt = 16.0
    else:
        f = 1.0 + 0.15 * _sq_log2(u, 3.0 if L.e >= 64 else 4.0)
        big = q["active"] * per_expert * wei / L.threads >= (1 << 20)
        if q["shared"]:
            f *= 1.0 + 0.04 * _sq_log2(q["share_chunks"], 8.0)
            f *= 1.0 + 0.01 * abs(math.log2(k["share_min_steps"] / 2.0))
            f *= 1.0 if big else 1.03
        elif big:
            f *= 1.08
        if L.threads > M.l3_cores and q["order"] == "queue":
            f *= 1.05
        cwm_opt = 32.0 if L.dtype in ("s8", "s4") else 16.0
    f *= 1.0 + 0.05 * _sq_log2(max(k["cost_wei_mult"], 1.0), cwm_opt)
    f *= 1.0 + 2.0 * (pk["l2_frac"] - (0.65 if L.dtype == "s8" else 0.8)) ** 2
    f *= 1.0 + 0.02 * _sq_log2(pk["subtile_rows"], 16.0)
    if L.dtype == "s8":
        u8 = pk["u8_src"] == "on" or (pk["u8_src"] == "auto" and M.u8_pays)
        f *= (1.0 if u8 else 1.06) if M.u8_pays else (1.03 if u8 else 1.0)
    return t * f


def _hook(env: Mapping[str, str], name: str) -> Optional[Tuple[str, str]]:
    v = env.get(name, "")
    k, eq, val = v.partition("=")
    return (k.strip(), val.strip()) if eq else None


def _takes(values: Dict[str, Any], hook: Optional[Tuple[str, str]]) -> bool:
    if hook is None or hook[0] not in values:
        return False
    try:
        return S.BY_NAME[hook[0]].parse(hook[1]) == values[hook[0]]
    except ValueError:
        return False


def _pct(xs: Sequence[float], p: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, int(math.ceil(p * len(s))) - 1)]


def run(argv: Sequence[str], env: Mapping[str, str]) -> Tuple[int, str]:
    """(exit status, output) of one moe_replay run."""
    out: List[str] = []
    try:
        a = parse_args(argv)
    except ValueError as e:
        return 2, "ERROR name=- status=2 what=usage: %s\n" % e
    name = a.get("name", "moe_replay")

    def fail(status: int, what: str) -> Tuple[int, str]:
        out.append("ERROR name=%s status=%d what=%s" % (name, status, what))
        return 1, "\n".join(out) + "\n"

    try:
        shape = _parse_shape(a["shape"])
        threads = int(a.get("threads") or env.get("OMP_NUM_THREADS") or 1)
        L = Layer(int(shape["E"]), int(shape["H"]), int(shape["I"]), int(shape["topk"]), shape.get("act", "silu"),
                  a["dtype"], threads)
        tokens, layers = int(a["tokens"]), int(a.get("layers", 4))
        iters, warmup, seed = int(a.get("iters", 30)), int(a.get("warmup", 3)), int(a.get("seed", 1))
    except (KeyError, ValueError) as e:
        return fail(2, "usage: %s" % e)
    if L.dtype not in WEI_BYTES or L.act not in S.ACTS:
        return fail(2, "usage: dtype %s act %s" % (L.dtype, L.act))
    M = MACHINES.get(env.get("GMT_SYNTH_MACHINE", "turin"), MACHINES["turin"])
    if env.get("ZENDNNL_GRP_MATMUL_ALGO") != "4":
        return fail(-1, "synthetic moe_replay runs ZENDNNL_GRP_MATMUL_ALGO=4 only")
    if L.dtype == "f16" and not M.f16:
        return fail(-21, "isa_unsupported: f16 experts need AVX512-FP16")
    try:
        level = int(env.get("ZENDNNL_API_LOG_LEVEL") or 2)
    except ValueError:
        level = 2
    text = env.get(C.ENV, "")
    clauses, warnings = C.parse_config(text)
    ignore = env.get("GMT_SYNTH_IGNORE", "").strip()
    if ignore:
        for c in clauses:
            c.settings.pop(ignore, None)
        clauses = [c for c in clauses if c.settings]
    clock = [0.0]

    def log(kind: str, msg: str) -> None:
        clock[0] += 0.001
        out.append("[API    ][%s][%10.6f]: %s" % (kind, clock[0], msg))

    if level >= 3:
        log("info", "%s machine: synthetic l2=%dK l3_cores=%d u8_src=%d" % (
            PL.CONFIG_TAG, M.l2_bytes >> 10, M.l3_cores, int(M.u8_pays)))
        log("info", "%s hardware: l1d_kib=48 l2_kib=%d l3_kib=32768 l3_cores=%d cores=32 isa=%s" % (
            PL.CONFIG_TAG, M.l2_bytes >> 10, M.l3_cores,
            "avx512f+avx512bf16+avx512vnni" + ("+avx512fp16" if M.f16 else "")))
    if level >= 3 and text:
        log("info", "%s %s='%s': %d clause(s)" % (PL.CONFIG_TAG, C.ENV, text, len(clauses)))
    for w in warnings:
        log("warning", "%s %s" % (PL.CONFIG_TAG, w))
    try:
        rts = routings(a["routing"], L, tokens, seed, int(a.get("routings", 1)))
    except (OSError, ValueError) as e:
        return fail(-2, "routing: %s" % e)
    out.append("CONFIG name=%s algo=4 config=%s threads=%d dtype=%s E=%d H=%d I=%d topk=%d act=%s routing=%s "
               "layers=%d routings=%d tokens=%d" % (name, text or "-", threads, L.dtype, L.e, L.h, L.i, L.topk,
                                                    L.act, a["routing"], layers, len(rts), tokens))
    pk, _ = C.resolve_plan(clauses, L.dtype, "routed")
    budget = l2_budget(M, pk["l2_frac"])
    bits, fails, crashes = _hook(env, "GMT_SYNTH_BITS"), _hook(env, "GMT_SYNTH_FAIL"), _hook(env, "GMT_SYNTH_CRASH")
    hit_bits, hit_fail, hit_crash = _takes(pk, bits), _takes(pk, fails), _takes(pk, crashes)
    calls = []
    for rows, weight in rts:
        call_tokens = tokens if not a["routing"].startswith("profiled:") else sum(rows) // max(1, L.topk)
        call = C.Call(phase=S.PROMPT if max(rows) > S.DECODE_MAX_ROWS else S.DECODE, dtype=L.dtype, api="routed",
                      act=L.act, e=L.e, active=len(rows), topk=L.topk, h=L.h, i=L.i, tokens=call_tokens,
                      max_rows=max(rows), threads=threads)
        k, given = C.resolve_call(clauses, call)
        hit_bits = hit_bits or _takes(k, bits)
        hit_fail = hit_fail or _takes(k, fails)
        hit_crash = hit_crash or _takes(k, crashes)
        q = plan_call(L, rows, k, budget, M)
        line = ("%s api=routed fmt=%s family=%s act=%s phase=%s E=%d active=%d topk=%d tokens=%d rows=%d "
                "max_rows=%d threads=%d h=%d i=%d units=%d n13=%d runs=%d sweep=%d chunk13=%d chunk2=%d order=%s "
                "shared=%d share_chunks=%d source=%s cfg=%s" % (
                    PL.TAG, L.dtype, L.dtype, L.act, call.phase, L.e, q["active"], L.topk, call_tokens, q["rows"],
                    q["max_rows"], threads, L.h, L.i, q["units"], q["n13"], q["runs"], q["sweep"], q["chunk13"],
                    q["chunk2"], q["order"], q["shared"], q["share_chunks"], "env" if given else "builtin",
                    C.describe_call_settings(k, given)))
        calls.append((call_time_us(L, q, k, pk, M), weight, line))
    if hit_fail:
        return fail(-1, "synthetic failure (GMT_SYNTH_FAIL=%s)" % env.get("GMT_SYNTH_FAIL"))
    wsum = sum(w for _, w, _ in calls)
    per_pass = sum(t * w for t, w, _ in calls) / wsum * float(env.get("GMT_SYNTH_SCALE", "1"))
    rng = random.Random("%d/%s" % (seed, name))
    sigma, proc = float(env.get("GMT_SYNTH_NOISE", "0.02")), float(env.get("GMT_SYNTH_PROC_NOISE", "0.01"))
    factor = math.exp(rng.gauss(0.0, proc))
    for _ in range(warmup + iters):
        for _layer in range(layers):
            if level >= 4:
                for _, _, line in calls:
                    log("verbose", line)
        if hit_crash:
            return fail(-1, "synthetic failure after its plan lines (GMT_SYNTH_CRASH=%s)" % env.get("GMT_SYNTH_CRASH"))
    passes = [per_pass * factor * math.exp(rng.gauss(0.0, sigma)) for _ in range(max(1, iters))]
    med = median(passes)
    mad = median([abs(p - med) for p in passes])
    out.append("RESULT name=%s passes=%d median_us=%.3f mean_us=%.3f min_us=%.3f p90_us=%.3f mad_us=%.3f" % (
        name, len(passes), med, sum(passes) / len(passes), min(passes), _pct(passes, 0.9), mad))
    if a.get("check", "0") == "1":
        parts = (a["shape"], L.dtype, a.get("group", "-"), tokens, a["routing"], seed, layers)
        key = "|".join(str(x) for x in parts)
        if hit_bits:
            key += "|bits"
        out.append("CHECK name=%s hash=%s" % (name, hashlib.sha256(key.encode()).hexdigest()[:16]))
    return 0, "\n".join(out) + "\n"


def run_session(sdir: str, env: Optional[Mapping[str, str]] = None, force: bool = False) -> int:
    """Runs a session's manifest in process, writing what its run.sh writes (out/, probe/, same.txt, done)."""
    if __package__ in (None, ""):
        from grp_matmul_tuning import session as SE  # noqa: E402
        from grp_matmul_tuning.campaign import DONE  # noqa: E402
    else:
        from .. import session as SE
        from ..campaign import DONE
    man = SE.load_manifest(sdir)
    if os.path.exists(os.path.join(sdir, DONE)) and not force:
        raise RuntimeError("session %s already ran" % sdir)
    base = {k: v for k, v in (os.environ if env is None else env).items() if not k.startswith("ZENDNNL_")}
    base.update({"ZENDNNL_GRP_MATMUL_ALGO": "4", "OMP_NUM_THREADS": str(man["threads"]), "OMP_PROC_BIND": "close",
                 "OMP_PLACES": "cores"})
    base.update({k: str(v) for k, v in man["env"].items()})
    for sub in ("out", "probe"):
        os.makedirs(os.path.join(sdir, sub), exist_ok=True)
    sigs: Dict[Tuple[str, str], int] = {}
    same: Dict[Tuple[str, int], int] = {}
    log, same_lines = [], []
    for r in man["runs"]:
        pid, j = r["pid"], r["slot"]
        s = man["slots"][pid][j]
        if r["kind"] == "timed" and (pid, j) in same:
            log.append("skip %s: %s slot %d plans as slot %d" % (r["id"], pid, j, same[(pid, j)]))
            continue
        e = dict(base)
        if s["env"] != "-":
            e[C.ENV] = s["env"]
        if r["level"]:
            e["ZENDNNL_API_LOG_LEVEL"] = str(r["level"])
        rc, text = run(r["argv"], e)
        with open(os.path.join(sdir, "out", r["id"] + ".txt"), "w", encoding="utf-8") as f:
            f.write(text)
        with open(os.path.join(sdir, "out", r["id"] + ".rc"), "w", encoding="utf-8") as f:
            f.write("%d\n" % rc)
        log.append("run %s rc=%d" % (r["id"], rc))
        if r["kind"] != "probe":
            continue
        plan = [line for line in text.splitlines() if PL.TAG in line]
        with open(os.path.join(sdir, "probe", "%s.%d.plan" % (pid, j)), "w", encoding="utf-8") as f:
            f.write("".join(line + "\n" for line in plan))
        sig = PL.signature(PL.plan_lines("\n".join(plan)), *s["extras"])
        with open(os.path.join(sdir, "probe", "%s.%d.sig" % (pid, j)), "w", encoding="utf-8") as f:
            f.write(sig + "\n")
        if not man["dedup"] or not sig or rc != 0 or not re.search(SE.CHECK_LINE_ERE, text):
            continue
        if (pid, sig) in sigs:
            same[(pid, j)] = sigs[(pid, sig)]
            same_lines.append("%s %d %d\n" % (pid, j, sigs[(pid, sig)]))
        else:
            sigs[(pid, sig)] = j
    with open(os.path.join(sdir, SE.SAME), "w", encoding="utf-8") as f:
        f.write("".join(same_lines))
    with open(os.path.join(sdir, "session.log"), "a", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")
    with open(os.path.join(sdir, DONE), "w", encoding="utf-8") as f:
        f.write("in process\n")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    rc, text = run(sys.argv[1:] if argv is None else argv, os.environ)
    sys.stdout.write(text)
    sys.stdout.flush()
    return rc


if __name__ == "__main__":
    sys.exit(main())
