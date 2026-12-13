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
"""Group matmul ALGO 4 tuner CLI.  See README.md.

  tune.py problems -w W --threads T [--models ..] [--dtypes bf16,s8,s4] [--batches 8,32]
  tune.py space    -w W [--problem PID]
  tune.py search   -w W [--replay CMD]        (the next round's candidates and its session scripts)
  tune.py session  -w W [--round N | --problem PID --config TEXT ...] [--replay CMD]
  tune.py collect  -w W [SESSION_DIR ...]     (finished sessions into results.jsonl)
  tune.py status   -w W [--stage confirm] [--problem PID] [--all]
  tune.py confirm  -w W [--replay CMD]        (the winners again, more repeats)
  tune.py export   -w W [-o tuning.json] [--hw l2_kib=1024 ...]
  tune.py check    tuning.json [-w W | --problems problems.jsonl]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from grp_matmul_tuning import export as EX  # noqa: E402
from grp_matmul_tuning import problems as PR  # noqa: E402
from grp_matmul_tuning import search as SR  # noqa: E402
from grp_matmul_tuning import session as SE  # noqa: E402
from grp_matmul_tuning import settings as S  # noqa: E402
from grp_matmul_tuning import space as SP  # noqa: E402
from grp_matmul_tuning.campaign import COLLECTED, DONE, Campaign  # noqa: E402
from grp_matmul_tuning.planlog import GOOD  # noqa: E402
from grp_matmul_tuning.problems import Problem  # noqa: E402
from grp_matmul_tuning.results import summarize  # noqa: E402

RUN_KEYS = ("repeats", "layers", "iters", "warmup", "env", "omp", "preload")


def log(msg: str = "") -> None:
    print(msg, flush=True)


def _csv(text: str) -> List[str]:
    return [t.strip() for t in text.split(",") if t.strip()]


def _models(text: str) -> List[PR.Model]:
    if text == "all":
        return list(PR.MODELS)
    out = []
    for k in _csv(text):
        if k not in PR.MODEL_BY_KEY:
            raise SystemExit("unknown model %r (models: %s)" % (k, ", ".join(PR.MODEL_BY_KEY)))
        out.append(PR.MODEL_BY_KEY[k])
    return out


def _env_items(items: Optional[Sequence[str]]) -> Optional[Dict[str, str]]:
    if not items:
        return None
    out = {}
    for item in items:
        k, eq, v = item.partition("=")
        if not eq or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k) or k.startswith("ZENDNNL_"):
            raise SystemExit("--env %r: KEY=VALUE with KEY a variable name, not a ZENDNNL_ variable (the session "
                             "sets those)" % item)
        out[k] = v
    return out


def _run_params(camp: Campaign, a: argparse.Namespace, confirm: bool = False) -> Dict[str, Any]:
    """The session parameters: the arguments given, else the campaign's (kept for later sessions, so every
    session of a campaign runs alike); dedup for this invocation only."""
    c = camp.c
    if a.omp == "iomp" and not (a.preload or c.get("preload")):
        raise SystemExit("--omp iomp needs --preload with libiomp5 (e.g. $CONDA_PREFIX/lib/libiomp5.so)")
    if a.l3_mib is not None and a.l3_mib <= 0:
        raise SystemExit("--l3-mib: a positive size")
    given = {"repeats": a.repeats, "layers": a.layers, "iters": a.iters, "warmup": a.warmup,
             "env": _env_items(a.env), "omp": a.omp, "preload": a.preload,
             "l3_bytes": a.l3_mib << 20 if a.l3_mib else None}
    key = {"repeats": "confirm_repeats" if confirm else "repeats"}
    changed = False
    for k, v in given.items():
        if v is not None and c.get(key.get(k, k)) != v:
            c[key.get(k, k)] = v
            changed = True
    if a.preload is not None and c.get("preload_auto", True):
        c["preload_auto"] = False
        changed = True
    if changed:
        camp.save()
    preload = c.get("preload") or ""
    if c.get("omp", "auto") == "auto" and not preload:
        # vLLM's libraries as this host has them, kept only with libiomp5 (so that every session binds
        # alike): a list without it is looked for again, and a session's host completes it.
        preload = SE.default_preload()
        if "libiomp5" in preload:
            c["preload"], c["preload_auto"] = preload, True
            camp.save()
        else:
            log("warning: no libiomp5 here ($CONDA_PREFIX unset or without it): a session's runs bind as libgomp "
                "does unless the host that runs it has $CONDA_PREFIX/lib/libiomp5.so")
    if not c.get("l3_bytes"):
        # The L3 auto layers size from (--l3-mib), else fixed at the first sessions: the probes' if a round
        # ran, else the default, so that every round times as many layers.
        c["l3_bytes"] = _team_l3(camp) or SE.DEFAULT_L3_BYTES
        camp.save()
    out = {k: c[key.get(k, k)] for k in RUN_KEYS}
    out.update(seed=c["seed"], match_threads=c["match_threads"], api=c["api"], dedup=not a.no_dedup,
               l3_bytes=c["l3_bytes"], preload=preload, preload_auto=bool(c.get("preload_auto", True)))
    return out


def _team_l3(camp: Campaign) -> Optional[int]:
    """The L3 bytes of the campaign's team, from the probes' hardware facts (None before any probe)."""
    facts, _ = camp.hardware()
    if not facts or not facts.get("l3_kib") or not facts.get("l3_cores"):
        return None
    return int(facts["l3_kib"]) * 1024 * -(-int(camp.c["threads"]) // int(facts["l3_cores"]))


def _layers_arg(v: str) -> Any:
    if v == "auto":
        return v
    try:
        n = int(v)
    except ValueError:
        raise argparse.ArgumentTypeError("layers takes a count or auto, not %r" % v)
    if n < 1:
        raise argparse.ArgumentTypeError("layers takes at least 1")
    return n


def _passes_arg(least: int) -> Any:
    def parse(v: str) -> Any:
        if v == "auto":
            return v
        try:
            n = int(v)
        except ValueError:
            raise argparse.ArgumentTypeError("takes a count or auto, not %r" % v)
        if n < least:
            raise argparse.ArgumentTypeError("takes at least %d" % least)
        return n
    return parse


def _problems_of(camp: Campaign, pids: Optional[Sequence[str]]) -> List[Problem]:
    if not pids:
        return list(camp.problems)
    missing = [p for p in pids if p not in camp.by_id]
    if missing:
        raise SystemExit("unknown problem(s): %s" % ", ".join(missing))
    return [camp.by_id[p] for p in pids]


def write_sessions(camp: Campaign, kind: str, n: int, stage: str, cands: Dict[str, List[Dict[str, Any]]],
                   params: Dict[str, Any], replay: str,
                   drivers: Optional[Sequence[Tuple[str, Sequence[str]]]] = None) -> List[str]:
    """One session per group of the problems with candidates (drivers: a driver A/B's); returns their
    scripts."""
    groups: Dict[Any, List[Problem]] = defaultdict(list)
    for p in camp.problems:
        if cands.get(p.pid):
            groups[p.group_key].append(p)
    scripts = []
    taken: Dict[str, int] = defaultdict(int)
    for key, probs in sorted(groups.items(), key=lambda kv: (kv[1][0].dtype, kv[1][0].model, str(kv[0]))):
        # Groups of one model and dtype (other shapes, teams or groups) each get their own session.
        sid = "%s%03d_%s_%s" % (kind, n, probs[0].dtype, probs[0].model)
        taken[sid] += 1
        if taken[sid] > 1:
            sid += "_%d" % taken[sid]
        man = SE.build_manifest(sid, stage, n, probs, {p.pid: cands[p.pid] for p in probs}, shlex.split(replay),
                                params, drivers)
        scripts.append(SE.write_session(camp.path("sessions", sid), man))
    return scripts


def _report_scripts(camp: Campaign, scripts: Sequence[str]) -> None:
    for s in scripts:
        man = SE.load_manifest(os.path.dirname(s))
        timed = sum(r["kind"] == "timed" for r in man["runs"])
        log("  %s  (%d problems, %d probes, up to %d timed runs)" % (
            s, len(man["problems"]), sum(r["kind"] == "probe" for r in man["runs"]), timed))
    if scripts:
        log("run each on a pod (bash <session>/run.sh, one at a time on the cores of the campaign), then: "
            "tune.py collect -w %s" % camp.workdir)


def _no_pending(camp: Campaign, force: bool) -> None:
    pending = camp.pending()
    if pending and not force:
        raise SystemExit("%d session(s) not collected yet (%s); collect them first (or --force)"
                         % (len(pending), ", ".join(os.path.basename(d) for d in pending)))


# ---------------------------------------------------------------- commands

def cmd_problems(a: argparse.Namespace) -> int:
    models = _models(a.models)
    if a.verify_hf is not None:
        diffs = PR.verify_models(models, a.verify_hf or PR.HF_CACHE)
        for d in diffs:
            log("hf: " + d)
        log("hf: %d model(s) checked, %d difference(s)" % (len(models), len(diffs)))
    if a.file:
        probs, notes = PR.read_problems(a.file), []
        if a.threads:
            probs = [Problem.from_dict(dict(p.to_dict(), threads=a.threads)) for p in probs]
    else:
        if not a.threads:
            raise SystemExit("--threads: the team every run of the campaign takes")
        probs, notes = PR.build_problems(models, _csv(a.dtypes), _csv(a.phases), [int(b) for b in _csv(a.batches)],
                                         a.threads, a.inputs, a.zipf, a.group, a.routings)
    if a.workdir:
        prev = Campaign.settings_in(a.workdir)
        if not a.no_token_ranges and prev["token_ranges"]:
            ranges = SP.token_ranges(probs, not a.no_match_threads and prev["match_threads"])
            probs, more = PR.range_routings(probs, ranges, os.path.join(a.workdir, "routings"))
            notes = notes + more
    for n in notes:
        log("note: " + n)
    for p in probs:
        routing = "profiled:" + os.path.basename(p.routing) if p.routing.startswith("profiled:") else p.routing
        log("%-34s %-6s %-6s tokens=%-5d %-34s weight=%g %s" % (
            p.pid, p.dtype, p.phase, p.tokens, p.shape_arg, p.weight, routing))
    log("%d problems" % len(probs))
    if a.workdir:
        camp = Campaign.create(a.workdir, probs, {
            "threads": probs[0].threads if probs else a.threads, "seed": a.seed, "min_gain": a.min_gain, "z": a.z,
            "match_threads": False if a.no_match_threads else None,
            "token_ranges": False if a.no_token_ranges else None, "api": a.api, "replay": a.replay},
            force=a.force)
        log("wrote %s" % camp.path("problems.jsonl"))
    return 0


def cmd_space(a: argparse.Namespace) -> int:
    camp = Campaign(a.workdir)
    names = _csv(a.settings) if a.settings else None
    out = {}
    for p in _problems_of(camp, a.problem):
        vals = SP.values(p, names)
        out[p.pid] = {k: [S.BY_NAME[k].format(v) for v in vs] for k, vs in vals.items()}
        if a.json:
            continue
        log("%s (%s %s, %s, %d threads)" % (p.pid, p.dtype, p.phase, p.shape_arg, p.threads))
        for k, vs in vals.items():
            s = S.BY_NAME[k]
            log("  %-16s %-5s built-in %-5s grid %s" % (k, s.scope, s.builtin_text, " ".join(out[p.pid][k])))
        log("  %d one-setting candidates; env of the first: %s" % (
            sum(len(v) for v in vals.values()), SP.env(p, SP.singles(p, names)[0], camp.c["match_threads"],
                                                       camp.c["api"]) if vals else "-"))
    if a.json:
        print(json.dumps(out, indent=1, sort_keys=True))
    return 0


def cmd_session(a: argparse.Namespace) -> int:
    camp = Campaign(a.workdir)
    replay = camp.replay(a.replay)
    if a.config:
        probs = _problems_of(camp, a.problem)
        cfgs = [S.parse_settings(t) for t in a.config]
        n = camp.next_round("a")
        cands = {p.pid: cfgs for p in probs}
        camp.write_round("a", n, {"candidates": {pid: {"stage": "adhoc", "texts": [SP.text(c) for c in cfgs]}
                                                 for pid in cands}})
        scripts = write_sessions(camp, "a", n, a.stage, cands, _run_params(camp, a, a.stage == "confirm"), replay)
    else:
        kind = "c" if a.stage == "confirm" else "r"
        rounds = {r["round"]: r for r in camp.rounds(kind)}
        if not rounds:
            raise SystemExit("no %s round yet: tune.py %s writes one" % (a.stage, a.stage))
        n = a.round or max(rounds)
        if n not in rounds:
            raise SystemExit("no round %d" % n)
        cands = {pid: [SP.parse(t) for t in e["texts"]] for pid, e in rounds[n]["candidates"].items()}
        scripts = write_sessions(camp, kind, n, a.stage, cands, _run_params(camp, a, a.stage == "confirm"), replay)
    log("%d session(s):" % len(scripts))
    _report_scripts(camp, scripts)
    return 0


def cmd_collect(a: argparse.Namespace) -> int:
    camp = Campaign(a.workdir)
    dirs = [os.path.abspath(d) for d in a.sessions] if a.sessions else camp.pending()
    total = 0
    for d in dirs:
        done = os.path.exists(os.path.join(d, DONE))
        if os.path.exists(os.path.join(d, COLLECTED)) and not a.force:
            log("%s: collected before (--force collects it again, adding its records twice)" % d)
            continue
        if not a.partial and not done:
            log("%s: not finished (no done file); --partial reads what it has" % os.path.basename(d))
            continue
        recs = SE.collect(d, partial=a.partial)
        n = camp.db.append(recs)
        SE.mark_collected(d, n, partial=not done)
        total += n
        probes = [r for r in recs if r["kind"] == "probe"]
        timed = [r for r in recs if r["kind"] == "timed"]
        bad: Dict[str, int] = defaultdict(int)
        for r in probes:
            if r["status"] not in GOOD:
                bad[r["status"]] += 1
        rejected = ", ".join("%d %s" % (v, k) for k, v in sorted(bad.items()))
        msg = "%s: %d records (%d probes%s, %d timed runs, %d failed, %d candidates planned as an earlier slot)" % (
            os.path.basename(d), n, len(probes), ": " + rejected if rejected else "", len(timed),
            sum(r["status"] != "ok" for r in timed), sum(r["kind"] == "same" for r in recs))
        differ = sum(bool(r.get("script_sig_differs")) for r in probes)
        if differ:
            msg += "; the script's signatures differ from the tuner's for %d probes" % differ
        log(msg)
    log("%d records into %s" % (total, camp.db.path))
    return 0


def _flags(cs: Any, min_gain: float) -> str:
    out = []
    if cs.significant(min_gain):
        out.append("significant")
    if cs.regresses(min_gain):
        out.append("regression")
    if cs.same_as is not None:
        out.append("same plan as %s" % (cs.same_as or "built-in"))
    if cs.status != "applied":
        out.append(cs.status)
    return ",".join(out)


def cmd_ab(a: argparse.Namespace) -> int:
    """Writes a driver A/B round: each problem (all, or --problem's) timed with driver A in the built-in slot
    and driver B in the next, both at the built-in settings, interleaved as a search session's slots."""
    camp = Campaign(a.workdir)
    _no_pending(camp, a.force)
    if a.label_a == a.label_b:
        raise SystemExit("the drivers need two labels")
    probs = _problems_of(camp, a.problem)
    da, db = shlex.split(a.driver_a), shlex.split(a.driver_b)
    for d in (da, db):
        if not d:
            raise SystemExit("a driver needs a command line")
    params = _run_params(camp, a)
    n = camp.next_round("b")
    text_b = SE.driver_text(a.label_b)
    camp.write_round("b", n, {"ab": {"a": {"label": a.label_a, "driver": da}, "b": {"label": a.label_b, "driver": db}},
                              "candidates": {p.pid: {"stage": "ab", "texts": [text_b], "problem": p.to_dict()}
                                             for p in probs}})
    scripts = write_sessions(camp, "b", n, "ab", {p.pid: [{}] for p in probs}, params, a.driver_a,
                             drivers=[(a.label_a, da), (a.label_b, db)])
    _report_scripts(camp, scripts)
    log("then: tune.py collect -w %s; tune.py ab-report -w %s" % (camp.workdir, camp.workdir))
    return 0


def cmd_ab_report(a: argparse.Namespace) -> int:
    """Per problem of an A/B round: driver B's time over A's (below 1: B faster), its noise and whether B is
    faster or slower beyond it; then the weighted geomean of A over B (above 1: B faster)."""
    camp = Campaign(a.workdir)
    rounds = camp.rounds("b")
    if not rounds:
        raise SystemExit("no A/B round in %s" % camp.workdir)
    rd = next((r for r in rounds if int(r["round"]) == a.round), None) if a.round else rounds[-1]
    if rd is None:
        raise SystemExit("no A/B round %d" % a.round)
    n, la, lb = int(rd["round"]), rd["ab"]["a"]["label"], rd["ab"]["b"]["label"]
    text_b = SE.driver_text(lb)
    recs = [r for r in camp.records() if r.get("stage") == "ab" and r.get("round") == n]
    summ = summarize(recs, ("ab",), camp.c["z"])
    rows, logs, ws = [], [], []
    for p in camp.problems:
        if p.pid not in rd["candidates"]:
            continue
        ps = summ.get(p.pid)
        cs = ps.cands.get(text_b) if ps else None
        if cs is None:
            why = (ps.excluded.get(text_b) if ps else None) or "no result"
            rows.append({"pid": p.pid, "verdict": "excluded", "why": why})
            continue
        verdict = "faster" if cs.significant(0.0) else "slower" if cs.regresses(0.0) else "same"
        rows.append({"pid": p.pid, "a_us": ps.builtin_us, "b_over_a": cs.ratio, "noise": cs.noise,
                     "sessions": len(cs.sessions), "verdict": verdict})
        logs.append(math.log(1.0 / cs.ratio) * p.weight)
        ws.append(p.weight)
    speedup = math.exp(sum(logs) / sum(ws)) if ws else None
    if a.json:
        print(json.dumps({"round": n, "a": la, "b": lb, "speedup": speedup, "problems": rows}, indent=1))
        return 0
    log("A/B round %d: A=%s B=%s (B/A below 1: B faster; noise: the larger of the two drivers' run-to-run "
        "spreads, times z)" % (n, la, lb))
    for r in rows:
        if r["verdict"] == "excluded":
            log("%-36s excluded: %s" % (r["pid"], r["why"]))
        else:
            log("%-36s A %10.2f us  B/A %.4f  noise %.4f  %d session(s)  %s" % (
                r["pid"], r["a_us"], r["b_over_a"], r["noise"], r["sessions"], r["verdict"]))
    if speedup is not None:
        log("speedup of B over A, weighted geomean over %d problems: %.4f (above 1: B faster)" % (len(ws), speedup))
    return 0


def cmd_status(a: argparse.Namespace) -> int:
    camp = Campaign(a.workdir)
    mg, z = camp.c["min_gain"], camp.c["z"]
    recs = camp.records()
    summ = summarize(recs, (a.stage,), z)
    log("%s: %d problems, %d with %s results, %d search round(s), %d confirmation(s), %d session(s) pending" % (
        camp.workdir, len(camp.problems), len(summ), a.stage, len(camp.rounds("r")), len(camp.rounds("c")),
        len(camp.pending())))
    machines = {re.sub(r"\(measured, [\d.]+ ms\)", "(measured)", r["machine"])
                for r in recs if r.get("kind") == "probe" and r.get("machine")}
    for m in sorted(machines):
        log("machine (the library's view in the probes): " + m)
    facts, differ = camp.hardware()
    if facts is not None:
        log("hardware (what export builds its hardware block of): %s" % ", ".join(
            "%s=%s" % (k, "+".join(v) if isinstance(v, list) else v) for k, v in sorted(facts.items())))
    for d in differ:
        log("hardware differs between probes: %s" % d)
    if a.json:
        print(json.dumps({pid: {"builtin_us": ps.builtin_us, "noise": ps.builtin_noise, "sessions": ps.sessions,
                                "cands": {t: {"ratio": c.ratio, "noise": c.noise, "ratios": c.ratios,
                                              "significant": c.significant(mg), "status": c.status,
                                              "same_as": c.same_as} for t, c in ps.cands.items()},
                                "excluded": ps.excluded} for pid, ps in summ.items()}, indent=1, sort_keys=True))
        return 0
    for p in _problems_of(camp, a.problem):
        ps = summ.get(p.pid)
        if ps is None:
            log("%-34s no %s results" % (p.pid, a.stage))
            continue
        best = ps.best(mg, significant_only=True)
        log("%-34s built-in %10.2f us (rel. MAD %.3f, %d sessions), %3d judged, %2d excluded, best %s" % (
            p.pid, ps.builtin_us, ps.builtin_noise, ps.sessions, len(ps.cands), len(ps.excluded),
            "%s %.4f" % (best.text, best.ratio) if best else "-"))
        if not (a.all or a.problem):
            continue
        for cs in sorted(ps.cands.values(), key=lambda c: (c.ratio, c.text)):
            log("    %-44s %.4f  noise %.4f  per session %s  %s" % (
                cs.text, cs.ratio, cs.noise, " ".join("%.4f" % r for r in cs.ratios), _flags(cs, mg)))
        for text, why in sorted(ps.excluded.items()):
            log("    %-44s excluded: %s" % (text, why))
    return 0


def cmd_search(a: argparse.Namespace) -> int:
    camp = Campaign(a.workdir)
    _no_pending(camp, a.force)
    names = _csv(a.settings) if a.settings else camp.c.get("settings")
    if a.settings:
        camp.c["settings"] = names
        camp.save()
    plan = SR.plan_round(camp.problems, camp.records(), camp.rounds("r"), camp.c["min_gain"], camp.c["z"],
                         a.top, a.max_attempts, names, camp.c["match_threads"], camp.c["token_ranges"])
    if not plan:
        log("search: nothing left to time (grid, pairs and cross done); next: tune.py confirm -w %s" % camp.workdir)
        return 0
    replay = None if a.no_sessions else camp.replay(a.replay)
    n = camp.next_round("r")
    defs = {p.pid: p.to_dict() for p in camp.problems}
    camp.write_round("r", n, {"candidates": {pid: {"stage": st, "texts": [SP.text(c) for c in cs],
                                                   "problem": defs[pid]}
                                             for pid, (st, cs) in sorted(plan.items())}})
    stages: Dict[str, List[int]] = defaultdict(list)
    for st, cs in plan.values():
        stages[st].append(len(cs))
    log("round %d: %s" % (n, "; ".join("%s: %d candidates over %d problems" % (st, sum(v), len(v))
                                       for st, v in sorted(stages.items()))))
    if a.no_sessions:
        log("sessions not written: tune.py session -w %s --round %d --replay <moe_replay>" % (camp.workdir, n))
        return 0
    scripts = write_sessions(camp, "r", n, "search", {pid: cs for pid, (_, cs) in plan.items()},
                             _run_params(camp, a), replay)
    _report_scripts(camp, scripts)
    return 0


def _winners(camp: Campaign) -> Any:
    summ = summarize(camp.records(), ("search",), camp.c["z"])
    # Entries match the API the driver timed: moe_replay runs the routed one.
    return EX.select_winners(summ, camp.problems, camp.c["min_gain"], camp.c["match_threads"],
                             camp.c["api"] or "routed", camp.c.get("settings"), camp.c["token_ranges"])


def cmd_confirm(a: argparse.Namespace) -> int:
    camp = Campaign(a.workdir)
    _no_pending(camp, a.force)
    winners, notes = _winners(camp)
    for n_ in notes:
        log("no winner: " + n_)
    for w in winners:
        log("winner %-40s %-34s ratio %.4f over %d problem(s)" % (w.entry_id, w.text, w.ratio, len(w.problems)))
    cands = EX.confirm_candidates(winners, camp.problems)
    if not cands:
        log("nothing to confirm")
        return 0
    replay = camp.replay(a.replay)
    n = camp.next_round("c")
    camp.write_round("c", n, {"candidates": {pid: {"stage": "confirm", "texts": [SP.text(c) for c in cs]}
                                             for pid, cs in sorted(cands.items())},
                              "winners": {w.entry_id: w.text for w in winners}})
    scripts = write_sessions(camp, "c", n, "confirm", cands, _run_params(camp, a, confirm=True), replay)
    log("confirmation %d: %d problems" % (n, len(cands)))
    _report_scripts(camp, scripts)
    return 0


def file_drivers(recs: List[Dict[str, Any]], key: str = "driver") -> List[str]:
    """The driver builds a tuning file's numbers came from: its search and confirm sessions' (an A/B round
    times two builds on purpose); with key "omp", the OpenMP bindings they ran with."""
    return sorted({r[key] for r in recs
                   if r.get("kind") == "probe" and r.get(key) and r.get("stage") in ("search", "confirm")})


def cmd_export(a: argparse.Namespace) -> int:
    camp = Campaign(a.workdir)
    mg, z = camp.c["min_gain"], camp.c["z"]
    recs = camp.records()
    winners, notes = _winners(camp)
    conf = summarize(recs, ("confirm",), z)
    weights = {p.pid: p.weight for p in camp.problems}
    kept, rejected, meta_entries = [], {}, {}
    for w in winners:
        ok, why, got = EX.confirmation(w, conf, weights, mg)
        if not ok and not a.unconfirmed:
            rejected[w.entry_id] = "%s: %s" % (w.text, why)
            continue
        kept.append(w)
        per = {pid: dict(st, **{"confirm_" + k: v for k, v in got.get(pid, {}).items()})
               for pid, st in w.per_problem.items()}
        meta_entries[w.entry_id] = {"kind": w.kind, "candidate": w.text, "ratio": round(w.ratio, 5),
                                    "confirmed": ok, "models": w.models, "problems": per}
    if not a.unconfirmed:
        for eid, why in EX.combined_failures(kept, conf, weights, mg).items():
            rejected[eid] = why
            meta_entries.pop(eid, None)
        kept = [w for w in kept if w.entry_id not in rejected]
    for k, v in sorted(rejected.items()):
        log("not exported: %s %s" % (k, v))
    for n_ in notes:
        log("note: " + n_)
    drivers = file_drivers(recs)
    if len(drivers) > 1:
        log("warning: the sessions ran %d driver builds (sha256 %s): their results may not compare"
            % (len(drivers), ", ".join(d[:12] for d in drivers)))
    bindings = file_drivers(recs, "omp")
    if len(bindings) > 1:
        log("error: the sessions bound OpenMP %s: their results do not compare (time them on hosts that bind "
            "alike: the session logs say which)" % " and ".join(bindings))
        return 1
    facts, differ = camp.hardware()
    if differ:
        log("error: the probes ran on machines that differ: %s" % " | ".join(differ))
        return 1
    given = EX.parse_hw(a.hw or [])
    if facts is None:
        if not given and not a.any_hardware:
            log("error: the probes show no hardware line (a driver linked against an older library): give the "
                "hardware block with --hw, or --any-hardware for a file that applies on any CPU")
            return 1
        log("warning: the probes show no hardware line: the hardware block is what --hw gives%s"
            % ("" if given else ", nothing"))
        hw = given
    else:
        ok, why = EX.hardware_holds(given, facts)
        if not ok:
            log("error: --hw does not hold on the machine the probes ran on: %s" % why)
            return 1
        hw = dict(EX.derived_hardware(facts), **given)
    doc = EX.build_doc(kept, hw, {
        "campaign": {"workdir": os.path.basename(camp.workdir), "threads": camp.c.get("threads"), "min_gain": mg,
                     "z": z, "seed": camp.c["seed"], "match_threads": camp.c["match_threads"],
                     "token_ranges": camp.c["token_ranges"], "api": camp.c["api"],
                     "problems": len(camp.problems)},
        "machine": facts, "drivers": drivers, "omp": bindings[0] if bindings else camp.c.get("omp", "gomp"),
        "preload": sorted({r["preload"] for r in recs if r.get("omp") and r.get("preload") is not None
                           and r.get("stage") in ("search", "confirm")}), "entries": meta_entries,
        "not_exported": rejected})
    errors, warnings = EX.validate_doc(doc)
    for w_ in warnings:
        log("warning: " + w_)
    if errors:
        for e in errors:
            log("error: " + e)
        return 1
    out = a.output or camp.path("tuning.json")
    with open(out, "w", encoding="utf-8") as f:
        # The library's parser rejects NaN, and with it the whole file.
        json.dump(doc, f, indent=1, allow_nan=False)
        f.write("\n")
    env = EX.env_text(doc["entries"])
    env_out = a.env_out or os.path.splitext(out)[0] + ".env"
    with open(env_out, "w", encoding="utf-8") as f:
        f.write(env + "\n")
    for e in doc["entries"]:
        log("entry %-40s %s" % (e["id"], S.format_settings(e["config"])))
    log("wrote %s (%d entries; %s=%s)" % (out, len(doc["entries"]), EX.ENV_FILE, out))
    log("wrote %s (the same settings as ZENDNNL_GRP_MATMUL_NTILE_FLAT_PARALLEL_CONFIG):" % env_out)
    log(env or "(empty: nothing to export)")
    return 0


def cmd_check(a: argparse.Namespace) -> int:
    with open(a.file, encoding="utf-8") as f:
        try:
            doc = json.load(f)
        except json.JSONDecodeError as e:
            log("error: not JSON: %s" % e)
            return 1
    errors, warnings = EX.validate_doc(doc)
    camp = Campaign(a.workdir) if a.workdir else None
    if camp is not None and isinstance(doc, dict) and isinstance(doc.get("hardware", {}), dict):
        facts, _ = camp.hardware()
        if facts is not None:
            ok, why = EX.hardware_holds(doc.get("hardware", {}), facts)
            if not ok:
                errors.append("the hardware block does not hold on the machine the workdir's probes ran on: %s"
                              % why)
    for w in warnings:
        log("warning: " + w)
    for e in errors:
        log("error: " + e)
    probs: List[Problem] = []
    if a.problems:
        probs = PR.read_problems(a.problems)
    elif camp is not None:
        probs = camp.problems
    if isinstance(doc, dict) and not errors:
        for p in probs:
            counts: Dict[Any, int] = defaultdict(int)
            open_ = False
            for call, _ in EX.problem_calls(p):
                cid, plid, cfg, op = EX.resolve(doc, call)
                counts[(cid, plid, S.format_settings(cfg))] += 1
                open_ = open_ or op
            parts = ["call %s, plan %s%s: %s" % (cid or "built-in", plid or "built-in",
                                                 " (%d calls)" % n if len(counts) > 1 else "", cfg or "-")
                     for (cid, plid, cfg), n in sorted(counts.items(), key=lambda kv: -kv[1])]
            log("%-34s %s%s" % (p.pid, "; ".join(parts), " (an entry's active or max_rows match is open for this "
                                                         "problem's routing)" if open_ else ""))
    log("%s: %d entries, %d error(s), %d warning(s)" % (
        a.file, len(doc.get("entries", [])) if isinstance(doc, dict) and isinstance(doc.get("entries"), list) else 0,
        len(errors), len(warnings)))
    return 1 if errors else 0


# ---------------------------------------------------------------- arguments

def _run_args(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--replay", help="the moe_replay command line (kept in the campaign for later commands)")
    sp.add_argument("--repeats", type=int, help="interleaved repeats per session (search 3, confirm 6)")
    sp.add_argument("--layers", type=_layers_arg,
                    help="layers of a timed run, or auto (the default): enough that a pass reads its calls' "
                         "expert weights cold, from the problems' shapes and the team's L3")
    sp.add_argument("--l3-mib", type=int, metavar="MIB",
                    help="the L3 of the campaign's team that auto layers size from (kept in the campaign; "
                         "else the probes' if a round ran before the first session, else 256 MiB)")
    sp.add_argument("--iters", type=_passes_arg(1),
                    help="timed passes of a run, or auto (the default): per problem, enough passes over its "
                         "routings and layers for 20000 calls (decode) or 2000 (prompt), 3 to 30")
    sp.add_argument("--warmup", type=_passes_arg(0),
                    help="warm-up passes of a run, or auto (the default): 2000 calls' worth, 1 to 3")
    sp.add_argument("--no-dedup", action="store_true", help="time every candidate, even one planned as another")
    sp.add_argument("--env", action="append", metavar="KEY=VALUE", help="an extra variable of every run")
    sp.add_argument("--omp", choices=("auto", "gomp", "iomp"),
                    help="the runs' OpenMP binding: iomp, as vLLM runs (--preload's libraries, libiomp5 among "
                         "them, pinned by KMP_AFFINITY over the first threads CPUs, KMP_BLOCKTIME=5, "
                         "KMP_TPAUSE=0); gomp (OMP_PROC_BIND/OMP_PLACES); or auto, the default: iomp when the "
                         "preload holds libiomp5 (without --preload, vLLM's: tcmalloc and $CONDA_PREFIX's "
                         "libiomp5) (kept in the campaign)")
    sp.add_argument("--preload", metavar="LIB[:LIB...]",
                    help="LD_PRELOAD of every run under --omp iomp, e.g. libtcmalloc_minimal.so.4 and libiomp5.so")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="tune.py", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("problems", help="build (and with -w write) the problem list")
    sp.add_argument("-w", "--workdir")
    sp.add_argument("--threads", type=int, help="the team of every run (OMP_NUM_THREADS)")
    sp.add_argument("--models", default="all", help="comma-separated keys or all: %s" % ",".join(PR.MODEL_BY_KEY))
    sp.add_argument("--dtypes", default="bf16,s8,s4", help="bf16,f16,s8,s4 (f16 on Venice only)")
    sp.add_argument("--phases", default="decode,prompt")
    sp.add_argument("--batches", default="8,32")
    sp.add_argument("--inputs", default=PR.INPUTS, help="benchdnn moe_fused inputs (profiled routings)")
    sp.add_argument("--zipf", default="1.0", help="zipf exponent of the models without profiled routings")
    sp.add_argument("--group", type=int, default=PR.DEFAULT_GROUP, help="s4 group size")
    sp.add_argument("--routings", type=int, default=8,
                    help="routing draws per pass of a zipf problem (moe_replay --routings; 0: the driver's default)")
    sp.add_argument("--file", help="a problems.jsonl to take instead of building one")
    sp.add_argument("--verify-hf", nargs="?", const="", metavar="HF_CACHE",
                    help="compare the model table with config.json in an HF cache (default %s)" % PR.HF_CACHE)
    sp.add_argument("--seed", type=int, help="moe_replay --seed of every run (1)")
    sp.add_argument("--min-gain", type=float, help="the smallest gain that counts (0.02)")
    sp.add_argument("--z", type=float, help="noise multiplier of the significance test (2.0)")
    sp.add_argument("--no-match-threads", action="store_true", help="entries and candidates match any team")
    sp.add_argument("--no-token-ranges", action="store_true",
                    help="a class's entry holds for every token count of its phase, however many it was timed at")
    sp.add_argument("--api", choices=("routed",),
                    help="entries and candidates match this API only (routed: the replay driver makes routed calls)")
    sp.add_argument("--replay", help="the moe_replay command line")
    sp.add_argument("--force", action="store_true",
                    help="replace problems that have results under another definition (those results are left out)")
    sp.set_defaults(fn=cmd_problems)

    sp = sub.add_parser("space", help="the candidate values per setting of the problems")
    sp.add_argument("-w", "--workdir", required=True)
    sp.add_argument("--problem", action="append")
    sp.add_argument("--settings", help="comma-separated settings to search (default: all that apply)")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(fn=cmd_space)

    sp = sub.add_parser("session", help="write session scripts for a round, or for given problems and configs")
    sp.add_argument("-w", "--workdir", required=True)
    sp.add_argument("--round", type=int, help="the round (default: the latest)")
    sp.add_argument("--stage", choices=("search", "confirm"), default="search")
    sp.add_argument("--problem", action="append", help="with --config: the problems (default: all)")
    sp.add_argument("--config", action="append", help="a candidate's settings, e.g. units=3,share_chunks=8")
    _run_args(sp)
    sp.set_defaults(fn=cmd_session)

    sp = sub.add_parser("collect", help="read finished sessions into results.jsonl")
    sp.add_argument("-w", "--workdir", required=True)
    sp.add_argument("sessions", nargs="*", help="session directories (default: every one not collected)")
    sp.add_argument("--partial", action="store_true",
                    help="read a session that was cut off, as far as it ran, and close it (it is not run again)")
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(fn=cmd_collect)

    for name in ("status", "summarize"):
        sp = sub.add_parser(name, help="per problem and candidate: ratios, noise, significance, flags")
        sp.add_argument("-w", "--workdir", required=True)
        sp.add_argument("--stage", choices=("search", "confirm"), default="search")
        sp.add_argument("--problem", action="append")
        sp.add_argument("--all", action="store_true", help="every candidate of every problem")
        sp.add_argument("--json", action="store_true")
        sp.set_defaults(fn=cmd_status)

    sp = sub.add_parser("search", help="the next round's candidates (grid, pairs, cross) and its sessions")
    sp.add_argument("-w", "--workdir", required=True)
    sp.add_argument("--top", type=int, default=3, help="settings per scope whose best values pair up (3)")
    sp.add_argument("--max-attempts", type=int, default=2, help="rounds a candidate without a result is tried")
    sp.add_argument("--settings", help="comma-separated settings to search (kept in the campaign)")
    sp.add_argument("--no-sessions", action="store_true", help="write the round only")
    sp.add_argument("--force", action="store_true", help="plan although sessions are not collected")
    _run_args(sp)
    sp.set_defaults(fn=cmd_search)

    sp = sub.add_parser("confirm", help="time the winners again, alone with the built-in settings")
    sp.add_argument("-w", "--workdir", required=True)
    sp.add_argument("--force", action="store_true")
    _run_args(sp)
    sp.set_defaults(fn=cmd_confirm)

    sp = sub.add_parser("ab", help="write a driver A/B round: two moe_replay builds at the built-in settings")
    sp.add_argument("-w", "--workdir", required=True)
    sp.add_argument("--driver-a", required=True, help="driver A's command line (the baseline)")
    sp.add_argument("--driver-b", required=True, help="driver B's command line (the change)")
    sp.add_argument("--label-a", default="a", help="driver A's label (a)")
    sp.add_argument("--label-b", default="b", help="driver B's label (b)")
    sp.add_argument("--problem", action="append", help="time only this problem (repeatable)")
    sp.add_argument("--force", action="store_true", help="write the round although sessions are not collected")
    _run_args(sp)
    sp.set_defaults(fn=cmd_ab)

    sp = sub.add_parser("ab-report", help="driver B against A per problem, and their geomean")
    sp.add_argument("-w", "--workdir", required=True)
    sp.add_argument("--round", type=int, help="the A/B round (the last)")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(fn=cmd_ab_report)

    sp = sub.add_parser("export", help="write the tuning file and the equivalent config string")
    sp.add_argument("-w", "--workdir", required=True)
    sp.add_argument("-o", "--output", help="the tuning file (default <workdir>/tuning.json)")
    sp.add_argument("--env-out", help="the config string's file (default: the tuning file's, .env)")
    sp.add_argument("--hw", action="append", metavar="FIELD=VALUE",
                    help="hardware block item (%s): a value, a|b (any) or lo-hi; isa=a+b (all of them). The block "
                         "is built of the probes' hardware facts; items given replace theirs and must hold on the "
                         "probes' machine" % ", ".join(EX.HW_FIELDS))
    sp.add_argument("--unconfirmed", action="store_true", help="export winners without a confirmation")
    sp.add_argument("--any-hardware", action="store_true",
                    help="without hardware facts in the probes and no --hw, write a file for any CPU")
    sp.set_defaults(fn=cmd_export)

    sp = sub.add_parser("check", help="validate a tuning file and show the entry each problem matches")
    sp.add_argument("file")
    sp.add_argument("-w", "--workdir")
    sp.add_argument("--problems", help="a problems.jsonl (default: the workdir's)")
    sp.set_defaults(fn=cmd_check)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return a.fn(a)
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError) as e:
        log("error: %s" % e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
