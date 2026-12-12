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
"""Native BRGEMM tuner CLI: shapes and M classes -> problems -> search ->
results store -> confirmation -> tuning file.  See README.md.

  tune.py init     --workdir D --schema G --shapes S.tsv --threads T --backend replay --replay-bin B ...
  tune.py probe    --workdir D --probe-bin P [--local]   (the machine's ceilings: bounds, efficiency)
  tune.py calibrate --workdir D   (A/B the cost model's inputs from the ceilings; before the search)
  tune.py search   --workdir D [--strategy guided --budget 32 --batch 8] [--dry-run]
  tune.py collect  --workdir D            (sessions run by hand after --dry-run)
  tune.py confirm  --workdir D
  tune.py export   --workdir D -o tuning.json
  tune.py check    tuning.json [--workdir D | --problem dtype=s8,m=1,n=4096,k=4096,threads=T]
  tune.py verify   tuning.json --workdir D   (the file against the built-in plan on a pod)
  tune.py merge    -o tuning.json a.json b.json ...   (the entries of several campaigns' files)
  tune.py status   --workdir D
  tune.py schema | problems | space   (inspection)
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from native_brgemm_tuning import calibration as calib_mod  # noqa: E402
from native_brgemm_tuning import candidates as cand_mod  # noqa: E402
from native_brgemm_tuning import export as exp  # noqa: E402
from native_brgemm_tuning import op_perf  # noqa: E402
from native_brgemm_tuning import problems as prob_mod  # noqa: E402
from native_brgemm_tuning import results as res_mod  # noqa: E402
from native_brgemm_tuning import schema as schema_mod  # noqa: E402
from native_brgemm_tuning.backends import BACKENDS  # noqa: E402
from native_brgemm_tuning.backends import jobs  # noqa: E402
from native_brgemm_tuning.plan import plan_log_fields, resolve  # noqa: E402
from native_brgemm_tuning.problems import Problem  # noqa: E402
from native_brgemm_tuning.search import Searcher, SearchSettings  # noqa: E402

CAMPAIGN = "campaign.json"
RESULTS = "results.jsonl"


class Campaign:
    """The settings of one tuning campaign (workdir/campaign.json) and what they build."""

    def __init__(self, workdir: str):
        self.workdir = os.path.abspath(workdir)
        path = os.path.join(self.workdir, CAMPAIGN)
        if not os.path.exists(path):
            sys.exit("no %s in %s: run tune.py init first" % (CAMPAIGN, self.workdir))
        with open(path, encoding="utf-8") as f:
            self.c = json.load(f)
        self.schema = schema_mod.load_schema(self.c.get("schema"), self.c.get("uarch") or None)
        if self.schema.uarch is None or not self.schema.uarch.complete:
            sys.exit("the schema lacks uarch fields: rerun init with --uarch family_l3_cores=<n>[,l2_bytes=..]")
        # The machine model a kept calibration made the campaign's (ZENDNNL_MATMUL_NATIVE_UARCH
        # items; "" for the class default): every later run sets it and the mirror plans under it
        # (uarch), over the schema's machine (schema.uarch).
        self.model = self.c.get("model") or ""
        self.uarch = self.schema.uarch.with_overrides(self.model) if self.model else self.schema.uarch
        try:
            self.problems = [Problem.from_dict(d) for d in self.c["problems"]]
            self.schema.check_problems(self.problems)
        except ValueError as e:
            sys.exit("%s: %s" % (path, e))
        self.by_key = {p.key(): p for p in self.problems}
        self.classes = prob_mod.parse_m_classes(self.c["m_classes"])
        self.db = res_mod.ResultsDB(os.path.join(self.workdir, RESULTS))
        self._spaces: Optional[Dict[str, cand_mod.Space]] = None
        self._ceilings: Any = False
        self._bounds: Optional[Dict[str, Any]] = None

    def save(self) -> None:
        _write_json(os.path.join(self.workdir, CAMPAIGN), self.c)

    @property
    def ceilings(self) -> Any:
        """The machine's ceilings (tune.py probe), or None."""
        if self._ceilings is False:
            self._ceilings = None
            path = os.path.join(self.workdir, op_perf.CEILINGS)
            if os.path.exists(path):
                try:
                    self._ceilings = op_perf.load(path)
                except op_perf.CeilingsError as e:
                    log("ignored %s" % e)
        return self._ceilings

    @property
    def cold(self) -> bool:
        return op_perf.cold_weights(self.c["backend"])

    @property
    def bounds(self) -> Dict[str, Any]:
        """pkey -> the problem's bound on the measured machine (with cold weights, the other
        operands placed by the problem's replay process); empty without ceilings."""
        if self._bounds is None:
            ceil = self.ceilings
            groups = self.backend().groups(self.problems) if ceil is not None and self.cold else None
            self._bounds = op_perf.bounds(self.problems, ceil, self.cold, groups) if ceil is not None else {}
        return self._bounds

    @property
    def calibration(self) -> Dict[str, Dict[str, Any]]:
        """Weight type -> the calibrated cm_* values tune.py calibrate kept ({} when none)."""
        cal = self.c.get("calibration") or {}
        return cal.get("configs", {}) if cal.get("accepted") else {}

    @property
    def spaces(self) -> Dict[str, cand_mod.Space]:
        if self._spaces is None:
            values = cand_mod.parse_values(self.c.get("values") or [], self.schema)
            base = self.calibration
            self._spaces = {}
            for p in self.problems:
                keys = cand_mod.search_keys(self.schema, p.dtype, self.c["allow_bit_changing"],
                                            self.c.get("keys") or None, m=p.m)
                self._spaces[p.key()] = cand_mod.Space(p, self.schema, self.uarch, keys, values,
                                                       self.c["allow_bit_changing"],
                                                       self.c.get("keep_threads", False), base.get(p.dtype))
        return self._spaces

    def backend(self) -> Any:
        return jobs.make_backend(self.c["backend"])

    def evaluator(self, repeats: int, dry_run: bool, alone: bool = False, defaults: Optional[Dict[str, Any]] = None,
                  uarch: Optional[str] = None) -> Any:
        """evaluate(round, phase, batch) of the campaign's backend: its built-in plans those of the spaces (or
        defaults), its runs under the campaign's model (or uarch)."""
        be = self.backend()
        if defaults is None:
            defaults = {k: s.default for k, s in self.spaces.items()}
        if not be.runs_on_pod:
            return be.evaluator(self.by_key, defaults, repeats)
        return jobs.PodEvaluator(be, self.workdir, self.by_key, defaults, self.c.get("launcher"), repeats,
                                 self.c.get("parallel", 1), self.c.get("timeout_s", 7200), self.schema,
                                 dry_run, log=log, pods=self.c.get("pods") or (), alone=alone,
                                 uarch=self.model if uarch is None else uarch)


def log(msg: str) -> None:
    print(msg, flush=True)


def _write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")


def _write_tuning_file(path: str, doc: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(exp.file_bytes(doc))


def _pods(text: Optional[str]) -> List[str]:
    return [p.strip() for p in (text or "").split(",") if p.strip()]


def _no_pending(camp: Campaign, force: bool) -> None:
    pend = jobs.pending_sessions(camp.workdir)
    if pend and not force:
        sys.exit("sessions not collected yet (run them, then tune.py collect):\n  " + "\n  ".join(pend))


def _report_dry_run(e: jobs.DryRun, camp: Campaign) -> None:
    log("sessions written, not launched:")
    for cmd in e.commands:
        log("  " + cmd)
    log("after they ran: tune.py collect --workdir %s, then rerun this command" % camp.workdir)


# ---------------------------------------------------------------- commands

def cmd_schema(a: argparse.Namespace) -> int:
    if a.extract:
        with open(a.extract, encoding="utf-8") as f:
            doc = json.loads(schema_mod.extract_schema_json(f.read()))
        if a.machine_of:
            with open(a.machine_of, encoding="utf-8") as f:
                doc = schema_mod.with_machine(doc, json.loads(schema_mod.extract_schema_json(f.read())))
        out = a.output or "schema.json"
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            f.write(schema_mod.schema_text(doc))
        log("wrote %s" % (a.output or "schema.json"))
        return 0
    s = schema_mod.load_schema(a.schema, a.uarch)
    log(s.summary())
    if a.compare:
        diff = schema_mod.schema_diff(s, schema_mod.load_schema(a.compare))
        log("\n".join(diff) if diff else "no differences in keys and kernels")
    return 0


def _team(threads: Optional[int], what: str) -> int:
    if threads is None:
        sys.exit("%s gives no team: pass --threads" % what)
    return threads


def _positive_int(text: str) -> int:
    """The type of --threads and --pack-nr: refused when the arguments are parsed, not in the problems of the
    shapes they reach."""
    try:
        v = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError("invalid int value: %r" % text) from None
    if v < 1:
        raise argparse.ArgumentTypeError("must be at least 1, not %d" % v)
    return v


def _parse_problem(text: str, threads: Optional[int]) -> Problem:
    """The problem of a --problem text, on its threads= or else on --threads."""
    try:
        return Problem.parse(text, threads)
    except ValueError as e:
        fields = [t.partition("=")[0].strip().lower() for t in text.replace(":", ",").split(",")]
        no_team = threads is None and "threads" not in fields
        sys.exit("--problem: %s%s" % (e, " (threads=, or --threads)" if no_team else ""))


def _read_problems(a: argparse.Namespace, threads: Optional[int]) -> List[Problem]:
    """The problems of the shapes (on a team of threads), of the problems file and of the --problem texts (each on
    its own threads, else on threads)."""
    out: List[Problem] = []
    if a.shapes:
        dtypes = a.dtypes.split(",") if a.dtypes else None
        shapes = prob_mod.read_shapes_tsv(a.shapes, dtypes, min_calls=a.min_calls, group=a.s4_group)
        classes = prob_mod.parse_m_classes(a.m_classes)
        # An s4 weight's scales take the bytes of the backend's scale type.
        scale_bytes = 4 if getattr(a, "scale_dt", "bf16") == "f32" else 2
        try:
            out += prob_mod.problems_from_shapes(shapes, classes, threads=_team(threads, "--shapes"),
                                                 pack_nr=a.pack_nr, scale_bytes=scale_bytes)
        except ValueError as e:
            sys.exit("%s: %s" % (a.shapes, e))
    if a.problems_file:
        with open(a.problems_file, encoding="utf-8") as f:
            try:
                out += [Problem.from_dict(d if "threads" in d else dict(d, threads=_team(threads, a.problems_file)))
                        for d in json.load(f)]
            except ValueError as e:
                sys.exit("%s: %s" % (a.problems_file, e))
    out += [_parse_problem(text, threads) for text in a.problem or []]
    return out


def cmd_problems(a: argparse.Namespace) -> int:
    probs = _read_problems(a, a.threads)
    for p in probs:
        log(p.key())
    if a.output:
        _write_json(a.output, [p.to_dict() for p in probs])
    log("%d problems" % len(probs))
    return 0


def cmd_space(a: argparse.Namespace) -> int:
    s = schema_mod.load_schema(a.schema, a.uarch)
    p = _parse_problem(a.problem, a.threads)
    try:
        s.check_problems([p])
    except schema_mod.SchemaError as e:
        sys.exit(str(e))
    keys = cand_mod.search_keys(s, p.dtype, a.allow_bit_changing, a.keys.split(",") if a.keys else None, m=p.m)
    sp = cand_mod.Space(p, s, s.uarch, keys, cand_mod.parse_values(a.values or [], s), a.allow_bit_changing,
                        a.keep_threads)
    log("problem %s\nbuilt-in plan: %s" % (p.label(team=True), plan_log_fields(sp.default.plan, p)))
    for k in sp.keys:
        log("  %-20s %s" % (k, "/".join(s.key(k).format(v) for v in sp.choices[k])))
    log("grid size before legality and de-duplication: %.3g" % sp.size())
    shown = 0
    for c in cand_mod.unique(sp.iter_grid(a.max_keys), sp):
        if shown >= a.list:
            break
        log("  %s" % c.text)
        shown += 1
    return 0


def _cold_mb(uarch: schema_mod.Uarch, threads: int) -> float:
    """Eight times the L3 of the domains a team of threads spans."""
    domain = uarch.plan_domain or uarch.num_cores or 1
    return 8.0 * uarch.l3_bytes * -(-threads // domain) / 1e6


def cmd_init(a: argparse.Namespace) -> int:
    wd = os.path.abspath(a.workdir)
    if os.path.exists(os.path.join(wd, CAMPAIGN)) and not a.force:
        sys.exit("%s exists (use --force to replace it)" % os.path.join(wd, CAMPAIGN))
    if not a.schema and a.backend != "synthetic":
        sys.exit("a %s campaign needs its machine's schema: --schema <the SchemaDump gtest log of the build, on "
                 "that machine> (the fixture describes an example machine that no tuning file should match)"
                 % a.backend)
    s = schema_mod.load_schema(a.schema, a.uarch)
    if s.uarch is None or not s.uarch.complete:
        sys.exit("the schema lacks uarch fields: pass --uarch family_l3_cores=<n>[,l2_bytes=..]")
    if a.backend == "replay":
        if not a.replay_bin:
            sys.exit("--backend replay needs --replay-bin (built with replay/build.sh)")
        be: Dict[str, Any] = {"backend": "replay", "binary": os.path.abspath(a.replay_bin), "threads": a.threads,
                              "preload": a.preload or "", "layers": a.layers, "iters": a.iters,
                              "warmup": a.warmup, "budget_ms": a.budget_ms, "scale_dt": a.scale_dt,
                              "group_cost": a.group_cost, "group_gb": a.group_gb,
                              "cold_mb": a.cold_mb if a.cold_mb >= 0 else _cold_mb(s.uarch, a.threads)}
    elif a.backend == "benchdnn":
        if not a.benchdnn:
            sys.exit("--backend benchdnn needs --benchdnn <binary>")
        be = {"backend": "benchdnn", "binary": os.path.abspath(a.benchdnn), "threads": a.threads,
              "per_line": not a.whole_file, "iters_scale": a.iters_scale}
    else:
        be = {"backend": "synthetic", "threads": a.threads, "noise": a.noise, "seed": a.seed}
    try:
        backend = jobs.make_backend(be)
    except ValueError as e:
        sys.exit("%s backend: %s" % (a.backend, e))
    probs, skipped = [], []
    read = _read_problems(a, a.threads)
    try:
        s.check_problems(read)
    except schema_mod.SchemaError as e:
        sys.exit(str(e))
    for p in read:
        why = backend.supports(p)
        (skipped if why else probs).append((p, why) if why else p)
    if not probs:
        sys.exit("no problem the %s backend can time%s" % (a.backend, "".join(
            "\n  %s: %s" % (p.label(), why) for p, why in skipped[:5])))
    if a.keys:
        for k in a.keys.split(","):
            s.key(k)
    cand_mod.parse_values(a.values or [], s)
    # The calls of each problem's weight at its M (the rows of the shapes whose M range holds
    # it, else all of the weight's calls) weigh its headroom.
    weights: Dict[str, int] = {}
    if a.shapes:
        rows = prob_mod.calls_by_m(a.shapes, a.dtypes.split(",") if a.dtypes else None, min_calls=a.min_calls,
                                   group=a.s4_group)
        for p in probs:
            mine = rows.get(p.trace_key, [])
            c = prob_mod.calls_at(mine, p.m) or sum(r[2] for r in mine)
            if c:
                weights.setdefault(p.key(), c)
    camp = {
        "schema": os.path.abspath(a.schema) if a.schema else None, "uarch": a.uarch or "",
        "backend": be, "problems": [p.to_dict() for p in probs], "m_classes": a.m_classes,
        "keys": a.keys.split(",") if a.keys else None, "values": a.values or [],
        "allow_bit_changing": a.allow_bit_changing, "keep_threads": a.keep_threads,
        "launcher": a.launcher, "pods": _pods(a.pods), "repeats": a.repeats,
        "confirm_repeats": a.confirm_repeats, "parallel": a.parallel, "timeout_s": a.timeout,
        "min_gain": a.min_gain, "z": a.z, "weights": weights,
    }
    _write_json(os.path.join(wd, CAMPAIGN), camp)
    for p, why in skipped:
        log("skipped %s: %s" % (p.label(), why))
    log("wrote %s: %d problems (%d skipped), backend %s, schema %s" % (
        os.path.join(wd, CAMPAIGN), len(probs), len(skipped), a.backend, s.source))
    if a.backend != "synthetic" and not a.launcher:
        log("no --launcher: search / confirm will write sessions and stop (dry run)")
    return 0


def cmd_search(a: argparse.Namespace) -> int:
    camp = Campaign(a.workdir)
    _no_pending(camp, a.ignore_pending)
    # Overrides for this search only (campaign.json keeps its keys and values).
    if a.keys:
        for k in a.keys.split(","):
            camp.schema.key(k)
        camp.c["keys"] = a.keys.split(",")
    if a.values:
        cand_mod.parse_values(a.values, camp.schema)
        camp.c["values"] = a.values
    if a.parallel:
        camp.c["parallel"] = a.parallel
    if a.pods is not None:
        camp.c["pods"] = _pods(a.pods)
    probs = camp.problems
    if a.ms:
        want = {int(m) for m in a.ms.split(",")}
        probs = [p for p in probs if p.m in want]
        if not probs:
            sys.exit("no problem of the campaign has M in %s" % a.ms)
    attainable = None
    if a.prioritize or a.skip_at_pct or a.stop_at_pct:
        if camp.ceilings is None:
            sys.exit("--prioritize, --skip-at-pct and --stop-at-pct need the machine's ceilings: run tune.py probe")
        attainable = {k: b.attainable_ms for k, b in camp.bounds.items()}
    st = SearchSettings(strategy=a.strategy, budget=a.budget, batch=a.batch, max_keys=a.max_keys,
                        p_change=a.p_change, init=a.init, pool=a.pool, explore=a.explore, kappa=a.kappa,
                        surrogate=a.surrogate, seed=a.seed, z=camp.c["z"], seeds=a.seeds,
                        min_gain=camp.c["min_gain"], attainable=attainable, weights=camp.c.get("weights") or None,
                        prioritize=bool(a.prioritize), prioritize_by=a.prioritize or "calls",
                        skip_at=(a.skip_at_pct or 0.0) / 100.0,
                        stop_at=(a.stop_at_pct or 0.0) / 100.0, scout=a.scout)
    ev = camp.evaluator(camp.c["repeats"], a.dry_run)
    searcher = Searcher(probs, camp.spaces, ev, camp.db, st, log=log)
    try:
        n = searcher.run(a.rounds)
    except jobs.DryRun as e:
        _report_dry_run(e, camp)
        return 0
    log("%d round(s) done; results in %s" % (n, camp.db.path))
    return cmd_status(a)


def cmd_collect(a: argparse.Namespace) -> int:
    camp = Campaign(a.workdir)
    dirs = a.sessions or jobs.pending_sessions(camp.workdir)
    probes = [] if a.sessions else jobs.pending_probes(camp.workdir)
    if not dirs and not probes:
        log("no pending session")
        return 0
    ran = [d for d in probes if a.force or os.path.exists(os.path.join(d, jobs.PROBE_DONE))]
    for d in probes:
        if d not in ran:
            log("skipped %s: the probe has not finished (--force collects it as failed)" % d)
    if ran:
        _collect_probes(camp, ran)
    be = camp.backend()
    for d in dirs:
        out_dir = os.path.join(d, "out")
        if not (os.path.isdir(out_dir) and os.listdir(out_dir)) and not a.force:
            log("skipped %s: no outputs yet (did the job run? --force collects it as failed)" % d)
            continue
        recs = jobs.collect(d, be)
        sid = os.path.basename(os.path.normpath(d))
        for r in recs:
            if sid[1:4].isdigit():
                r["round"] = int(sid[1:4])
        camp.db.append(recs)
        jobs.mark_collected(d, len(recs))
        bad = sum(1 for r in recs if r["kind"] == "probe" and res_mod.probe_verdict(r)[0] != res_mod.APPLIED)
        log("collected %s: %d records, %d probes not applied" % (d, len(recs), bad))
        _log_placement(d)
    return 0


def _log_placement(sdir: str) -> None:
    """The warnings of the placement a job of sdir recorded (a team above its cpuset's CPUs or cores)."""
    for w in (jobs.read_placement(sdir) or {}).get("warnings", []):
        log("%s: %s" % (os.path.basename(os.path.normpath(sdir)), w))


def _winners(camp: Campaign) -> List[exp.Winner]:
    return exp.select_winners(camp.db.load(), camp.problems, camp.classes, camp.spaces, camp.c["min_gain"],
                              camp.c["z"])


def _next_round(camp: Campaign, phase: str) -> int:
    rounds = [int(r.get("round", 0)) for r in camp.db.load() if r.get("phase") == phase]
    return max(rounds) + 1 if rounds else 1


def cmd_confirm(a: argparse.Namespace) -> int:
    camp = Campaign(a.workdir)
    _no_pending(camp, a.ignore_pending)
    if a.parallel:
        camp.c["parallel"] = a.parallel
    if a.pods is not None:
        camp.c["pods"] = _pods(a.pods)
    cross = exp.cross_batch(camp.db.load(), camp.problems, camp.classes, camp.spaces, a.top,
                            camp.c["min_gain"], camp.c["z"])
    if cross:
        rnd = _next_round(camp, "search")
        log("round %d: the best candidates of each M at the other Ms of their class (%d candidates)" % (
            rnd, sum(len(v) for v in cross.values())))
        try:
            recs = camp.evaluator(camp.c["repeats"], a.dry_run)(rnd, "search", cross)
        except jobs.DryRun as e:
            _report_dry_run(e, camp)
            return 0
        for r in recs:
            r["round"] = rnd
        camp.db.append(recs)
    winners = _winners(camp)
    if a.fallback:
        winners = exp.fallback_winners(winners, camp.db.load(), camp.spaces, camp.c["min_gain"], camp.c["z"])
    elif a.only_new:
        recs = camp.db.load()
        winners = [w for w in winners if not exp.confirmed_before(w, recs, camp.spaces, camp.c["z"])]
    batch = exp.confirm_batch(winners, camp.spaces)
    if not batch:
        log("no winner beats the built-in plan beyond the noise; nothing to confirm")
        return 0
    rnd = _next_round(camp, "confirm")
    try:
        recs = camp.evaluator(camp.c["confirm_repeats"], a.dry_run, alone=a.alone)(rnd, "confirm", batch)
    except jobs.DryRun as e:
        _report_dry_run(e, camp)
        return 0
    for r in recs:
        r["round"] = rnd
    camp.db.append(recs)
    log("confirmation round %d: %d candidates" % (rnd, sum(len(v) for v in batch.values())))
    return 0


def _team_cores(camp: Campaign, records: List[Dict[str, Any]]) -> int:
    """The cores the campaign's team ran on: per session of records the export reads (search and confirm, and
    those of a kept calibration, whose model and values it writes), the team_cores its placement recorded, else
    its team, a core a thread (a synthetic campaign, a session that recorded no placement or no CPU topology);
    sessions of different counts give none, and the export stops."""
    team = int(camp.c["backend"]["threads"])
    placed = jobs.session_placements(camp.workdir)
    phases = ("search", "confirm") + (("calibrate",) if (camp.c.get("calibration") or {}).get("accepted") else ())
    used = sorted({r["session"] for r in records if r.get("phase") in phases and r.get("session")})
    counts = {s: (placed.get(s) or {}).get("team_cores") or team for s in used}
    seen = sorted(set(counts.values()))
    if len(seen) > 1:
        sys.exit("export: the sessions' teams ran on %s cores (a session without its placement counts a core a "
                 "thread), so the entries were measured on no one count: write the cores the file requires "
                 "(--hw-set cores=<n>-), or none (--no-cores)" % ", ".join(map(str, seen)))
    unplaced = [s for s in used if not (placed.get(s) or {}).get("team_cores")]
    if unplaced and camp.backend().runs_on_pod:
        log("%d of the sessions recorded no placement: the hardware block counts a core a thread for them (%d)"
            % (len(unplaced), team))
    return seen[0] if seen else team


def cmd_export(a: argparse.Namespace) -> int:
    camp = Campaign(a.workdir)
    if a.hw_match != "none" and not camp.c.get("schema") and camp.c["backend"]["backend"] != "synthetic":
        sys.exit("the campaign has no schema of its machine, so its hardware block would be the fixture's "
                 "example machine: re-init it with --schema, or export --hw-match none")
    recs = camp.db.load()
    winners = _winners(camp)
    exp.attach_confirmation(winners, recs, camp.spaces, camp.c["min_gain"], camp.c["z"])
    hw_keys = [k.strip() for k in a.hw_keys.split(",") if k.strip()] if a.hw_keys is not None else None
    try:
        hw_values = exp.parse_hw_set(a.hw_set or [])
        if a.hw_match != "none" and not a.no_cores and "cores" not in hw_values and "cores" not in (hw_keys or ()):
            n = _team_cores(camp, recs)
            hw_values["cores"] = {"min": n}
            if n < int(camp.c["backend"]["threads"]):
                log("the team ran on %d cores, its threads sharing them: the minimum admits it as well where it has "
                    "a core a thread (--hw-set cores=%d for %d cores alone)" % (n, n, n))
        hw = exp.hardware_block(camp.schema, a.hw_match, hw_keys, hw_values, model=bool(camp.model))
        entries, skipped = exp.build_entries(winners, camp.spaces, camp.schema, camp.uarch, a.allow_bit_changing,
                                             not a.no_confirm, hw, exp.excluded_ids(a.exclude or []))
    except ValueError as e:
        sys.exit("export: %s" % e)
    unread = sorted({k for p in camp.problems for k in exp.match_block(p, 1, None)
                     if camp.schema.match_keys and k not in camp.schema.match_keys})
    if unread:
        log("warning: the loader of the schema's build reads no match key %s: the entries leave it out and match "
            "calls of any value of it" % ", ".join(unread))
    if a.exclude:
        entries, dropped = exp.exclude_entries(entries, a.exclude)
        skipped += dropped
    rules, rules_report = None, {"skipped": "not requested"}
    if a.rules != "none":
        from native_brgemm_tuning.problems import rule_features
        from native_brgemm_tuning.rules import train_rules

        summ = res_mod.summarize(recs, phases=["search"], z=camp.c["z"])
        feats = [f for f in camp.schema.features if f in rule_features(camp.problems[0], camp.uarch, camp.schema.hw)]

        def config_of(text: str) -> Dict[str, Any]:
            return exp.config_json(cand_mod.parse_settings(text, camp.schema), camp.schema) if text else {}

        # The rules give no config the table refuses: domain_threads under a block of other L3 domains.
        def keep(text: str) -> bool:
            return "domain_threads" not in cand_mod.parse_settings(text, camp.schema)

        rules, rules_report = train_rules(camp.problems, summ, feats,
                                          lambda p: rule_features(p, camp.uarch, camp.schema.hw), config_of,
                                          kind=a.rules, max_depth=a.max_depth, min_leaf=a.min_leaf, folds=a.folds,
                                          min_gain=camp.c["min_gain"],
                                          keep=None if exp.pins_domain(hw, camp.uarch) else keep)
        if rules_report.get("left_out"):
            log("rules: left out the winners that set domain_threads (%s), measured on %s: the hardware block "
                "admits %s" % (", ".join(rules_report["left_out"]), exp.campaign_domains(camp.uarch),
                               exp.block_domains(hw)))
        if rules is not None and not a.allow_bit_changing:
            texts = [t for t in rules_report["classes"] if t]
            bad = [t for t in texts if any(not camp.schema.key(k).same_bits(d)
                                           for k in cand_mod.parse_settings(t, camp.schema) for d in prob_mod.DTYPES
                                           if cand_mod.key_applies(camp.schema.key(k), d))]
            if bad:
                rules, rules_report["skipped"] = None, "classes with bit-changing keys: %s" % bad
    cal_cfgs = {d: exp.config_json(c, camp.schema) for d, c in camp.calibration.items() if c}
    if cal_cfgs and not a.no_calibration_rule:
        rules = calib_mod.with_rules(rules, cal_cfgs, int(camp.c["backend"]["threads"]), camp.schema.features)
        rules_report["calibration"] = "the calibrated values of each weight type in the rules, from M = 2"
    meta = {"backend": camp.c["backend"]["backend"], "m_classes": camp.c["m_classes"],
            "min_gain": camp.c["min_gain"], "z": camp.c["z"], "rules_report": rules_report}
    ceil, op_rows = camp.ceilings, []
    if ceil is not None:
        op_rows = op_perf.efficiency_rows(res_mod.summarize(recs, phases=["search"], z=camp.c["z"]),
                                          camp.problems, camp.bounds, camp.c["min_gain"],
                                          res_mod.summarize(recs, phases=["confirm"], z=camp.c["z"]))
        cal = camp.c.get("calibration")
        # A rejected calibration's values are no settings of the file: its verdict alone.
        meta["op_perf"] = op_perf.meta(op_rows, ceil, camp.cold, None if cal is None else {
            k: cal[k] for k in ("accepted", "geomean_ratio", "geomean_changed", "problems", "changed",
                                "calib_min_gain", "configs") if k in cal and (k != "configs" or cal.get("accepted"))})
    try:
        # The plans the file names, which tune.py verify checks against the library's lines.
        meta["plans"] = exp.entry_plans(entries, camp.problems, camp.schema, camp.uarch, rules)
        doc = exp.build_doc(entries, rules, camp.schema, a.hw_match, meta, hw_keys, hw_values, model=camp.model)
    except ValueError as e:
        sys.exit("export: %s" % e)
    errs, warns = exp.validate_doc(doc, camp.schema)
    if errs:
        sys.exit("the exported file fails validation:\n  " + "\n  ".join(errs))
    _write_tuning_file(a.output, doc)
    report = {"entries": len(entries), "skipped": skipped, "winners": [w.to_dict() for w in winners],
              "rules": rules_report, "warnings": warns}
    if ceil is not None:
        report["op_perf"] = {"ceilings": camp.c.get("ceilings", ceil.brief()), "cold_weights": camp.cold,
                             "rows": op_rows}
    _write_json(os.path.join(camp.workdir, "export_report.json"), report)
    log("wrote %s: %d entries, rules %s; %d classes skipped (export_report.json)" % (
        a.output, len(entries), rules["kind"] if rules else "none (%s)" % rules_report.get("skipped"), len(skipped)))
    if camp.model:
        log("version %d: the campaign's machine model, for this CPU only; the file stays in the run directory"
            % exp.MODEL_VERSION)
    if "heldout" in rules_report:
        ho = rules_report["heldout"]
        if ho["measured"]:
            log("rules held out: geomean ratio %.3f (oracle %.3f) over %d measured problems, %d slower than "
                "built-in" % (ho["geomean_ratio"], ho["oracle_geomean_ratio"], ho["measured"],
                              ho["slower_than_builtin"]))
        else:
            log("rules held out: no measured problem (%d shapes in %d folds), so no held-out ratio" % (
                ho["shapes"], ho["folds"]))
    return 0


def cmd_check(a: argparse.Namespace) -> int:
    with open(a.file, encoding="utf-8") as f:
        doc = json.load(f)
    camp = Campaign(a.workdir) if a.workdir else None
    s = camp.schema if camp else schema_mod.load_schema(a.schema, a.uarch)
    errs, warns = exp.validate_doc(doc, s)
    for w in warns:
        log("warning: " + w)
    for e in errs:
        log("error: " + e)
    mism = exp.hardware_mismatch(doc.get("hardware", {}), s, exp.has_model(doc))
    if mism:
        log("hardware key %s does not hold on this machine (%s): the loader ignores the file there" % (
            mism, json.dumps(s.hw_match[mism]) if mism in s.hw_match else "not reported"))
    probs = (camp.problems if camp else []) + [_parse_problem(t, a.threads) for t in a.problem or []]
    try:
        s.check_problems(probs)
    except schema_mod.SchemaError as e:
        sys.exit(str(e))
    # The library plans a version 3 file under its model, any other under the class default; the
    # explicit items (--uarch, or the campaign's uarch) win over the file's, as the items of
    # ZENDNNL_MATMUL_NATIVE_UARCH do.
    uarch = s.uarch
    try:
        if exp.has_model(doc):
            explicit = (camp.c.get("uarch") if camp else a.uarch) or ""
            uarch = s.uarch.with_overrides(exp.file_model(doc)).with_overrides(explicit)
    except ValueError:
        probs = []
    for p in probs:
        cfg, layers = exp.resolve_config(doc, p, s, uarch)
        if cfg is None:
            log("%s: hardware mismatch" % p.label(team=True))
            continue
        conf = exp.config_from_json(cfg, s)
        r = resolve(p, conf, uarch, s)
        log("%s: %s -> %s%s" % (p.label(team=True), "+".join(layers) or "built-in",
                                cand_mod.format_settings(conf, s) or "-",
                                "" if r.applied else "  (illegal plan, merged layers dropped: %s)" % r.reason))
    return 1 if errs else 0


def cmd_verify(a: argparse.Namespace) -> int:
    """Runs a tuning file the tuner wrote against the built-in plan on a pod (or reads such a run)."""
    camp = Campaign(a.workdir)
    with open(a.file, encoding="utf-8") as f:
        doc = json.load(f)
    plans = doc.get("meta", {}).get("plans")
    if plans is None:
        sys.exit("%s names no plans (meta.plans): export it with this tool first" % a.file)
    try:
        model = exp.file_model(doc)
    except ValueError as e:
        sys.exit("%s: %s" % (a.file, e))
    sdir = os.path.abspath(a.dir or os.path.join(camp.workdir, "verify"))
    be = camp.backend()
    if not be.runs_on_pod:
        sys.exit("verify runs the file through the library on a pod: the %s backend runs nothing there (tune.py "
                 "check %s --workdir %s shows what the file gives each problem)" % (be.name, a.file, camp.workdir))
    if not os.path.exists(os.path.join(sdir, jobs.VERIFY_MANIFEST)):
        probs = [p for p in camp.problems if not a.ms or p.m in {int(m) for m in a.ms.split(",")}]
        script = jobs.write_verify(sdir, be, probs, a.file, uarch=model)
        launcher = camp.c.get("launcher")
        if a.dry_run or not launcher:
            log("verification written, not launched: <launcher> %s" % script)
            return 0
        pods = camp.c.get("pods") or [""]
        cmd = launcher.format(dir=shlex.quote(sdir), script=shlex.quote(script), pod=shlex.quote(pods[0]))
        env = dict(os.environ, TIMEOUT=str(camp.c.get("timeout_s", 7200)), THREADS=str(be.threads),
                   LOG=os.path.join(sdir, "launcher.log"))
        if pods[0]:
            env["POD"] = pods[0]
        rc = subprocess.call(shlex.split(cmd), env=env)
        log("verification run: launcher exit %d" % rc)
    report = jobs.collect_verify(sdir, plans, be)
    _write_json(os.path.join(sdir, "verify_report.json"), report)
    for r in report["rows"]:
        if not r["ok"]:
            log("  %s: %s" % (r["problem"], "; ".join(r["why"])))
    if "bits" in report:
        log("output bits %s" % report["bits"])
    _log_placement(sdir)
    log("%d problems, %d named by entries (%d of them the built-in plan), %d by rules alone, %d failed: %s" % (
        report["problems"], report["named"], report["named_builtin"], report["ruled"], report["failed"],
        os.path.join(sdir, "verify_report.json")))
    return 1 if report["failed"] else 0


def cmd_calibrate(a: argparse.Namespace) -> int:
    """Times every problem whose plan the probe's machine model (with the cm_* values of --keys)
    changes against the built-in plan under the class default, and keeps the model as the
    campaign's and the values as the base of the search when the A/B says so."""
    from op_perf_utility.matmul.calibrate import calibrate

    camp = Campaign(a.workdir)
    _no_pending(camp, a.ignore_pending)
    ceil = camp.ceilings
    if ceil is None:
        sys.exit("calibrate needs the machine's ceilings: run tune.py probe first")
    if any(r.get("phase") in ("search", "confirm") for r in camp.db.load()):
        sys.exit("the campaign has search results: the calibrated model and values become the base of every "
                 "candidate, so calibrate a campaign before its search (tune.py init a new one)")
    # --parallel and --pods are this run's, as for search and confirm: camp.save() below keeps the stored ones.
    stored = {k: camp.c[k] for k in ("parallel", "pods") if k in camp.c}
    if a.parallel:
        camp.c["parallel"] = a.parallel
    if a.pods is not None:
        camp.c["pods"] = _pods(a.pods)
    if a.keys == "none":
        keys: List[str] = []
    else:
        keys = [k.strip() for k in a.keys.split(",")] if a.keys else list(calib_mod.DEFAULT_KEYS)
    bad = [k for k in keys if k not in calib_mod.KEYS]
    if bad:
        sys.exit("--keys: %s (calibrated keys: %s, or none)" % (", ".join(bad), ", ".join(calib_mod.KEYS)))
    base = camp.schema.uarch
    cal = calibrate(ceil, threads=int(camp.c["backend"]["threads"]), domain_threads=base.plan_domain,
                    model=op_perf.library_model(camp.schema))
    model = cal.uarch_override()
    lacks = [k for k in schema_mod.MODEL_MEMORY_KEYS if k + "=" not in model]
    if lacks:
        sys.exit("the probe's model has no %s: a machine model gives both memory terms, which the probe derives "
                 "from its DRAM streams (%s)" % (" or ".join(lacks), "; ".join(cal.missing.values())
                                                 or "run tune.py probe again"))
    cfgs = calib_mod.configs(cal, [p.dtype for p in camp.problems], keys)

    def spaces(uarch: Any) -> Dict[str, cand_mod.Space]:
        return {p.key(): cand_mod.Space(p, camp.schema, uarch, [], None, camp.c["allow_bit_changing"],
                                        camp.c.get("keep_threads", False)) for p in camp.problems}

    plain = spaces(base)
    batch = calib_mod.model_batch(camp.problems, plain, spaces(base.with_overrides(model)), cfgs, model)
    log("machine model: %s" % model)
    for d, cfg in sorted(cfgs.items()):
        log("%s: %s" % (d, cand_mod.format_settings(cfg, camp.schema) or "-"))
    summ = res_mod.summarize(camp.db.load(), phases=["calibrate"], z=camp.c["z"])
    todo = {k: v for k, v in batch.items() if k not in summ or v[0].text not in summ[k].cands}
    if todo:
        rnd = _next_round(camp, "calibrate")
        log("calibration round %d: %d of %d problems change plan" % (rnd, len(batch), len(camp.problems)))
        try:
            ev = camp.evaluator(a.repeats or camp.c["confirm_repeats"], a.dry_run,
                                defaults={k: s.default for k, s in plain.items()}, uarch="")
            recs = ev(rnd, "calibrate", todo)
        except jobs.DryRun as e:
            _report_dry_run(e, camp)
            return 0
        for r in recs:
            r["round"] = rnd
        camp.db.append(recs)
        summ = res_mod.summarize(camp.db.load(), phases=["calibrate"], z=camp.c["z"])
    verdict = calib_mod.decide(camp.problems, batch, summ, camp.c["min_gain"], a.calib_min_gain)
    for row in verdict["rows"]:
        if row["changed"]:
            p = camp.by_key[row["problem"]]
            log("  %-40s %s" % (p.label(), "no result" if row["ratio"] is None else "ratio %.4f (noise %.3f)%s" % (
                row["ratio"], row["noise"], "  slower" if row["problem"] in verdict["slower"] else "")))
    camp.c["calibration"] = dict({k: v for k, v in verdict.items() if k != "rows"}, configs=cfgs,
                                 sources=cal.sources, probe=ceil.brief(), created=res_mod.utc_now())
    camp.c.pop("model", None)
    if verdict["accepted"]:
        camp.c["model"] = model
        camp.c["values"] = calib_mod.seed_values(camp.c.get("values") or [], cfgs, camp.schema)
    for k in ("parallel", "pods"):
        camp.c.pop(k, None)
    camp.c.update(stored)
    camp.save()
    log("calibration %s: geomean ratio %.4f over the %d problems it changes (%.4f over all %d)%s" % (
        "kept: the model is the campaign's and the values the search's base" if verdict["accepted"] else "not kept",
        verdict["geomean_changed"], verdict["changed"], verdict["geomean_ratio"], verdict["problems"],
        "" if verdict["accepted"] else ": " + "; ".join(verdict["why"])))
    return 0


def _probe_dir(camp: Campaign, name: str) -> str:
    base = sdir = os.path.join(camp.workdir, "probe", name)
    n = 1
    while os.path.exists(sdir):
        n += 1
        sdir = "%s_%d" % (base, n)
    return sdir


def _ceilings_spread(a: Any, b: Any, tol: float = 0.10) -> List[str]:
    """The ceilings of b more than tol away from a's: compute per type, bandwidth per level and team."""
    out = []
    for path in sorted(set(a.compute) & set(b.compute)):
        r = b.compute[path]["gflops_team"] / a.compute[path]["gflops_team"] - 1.0
        if abs(r) > tol:
            out.append("%s compute %+.0f%%" % (path, 100 * r))
    theirs = {(x["level"], x["threads"]): x["gbps"] for x in b.doc["bandwidth"]}
    for x in a.doc["bandwidth"]:
        y = theirs.get((x["level"], x["threads"]))
        if y is not None and abs(y / x["gbps"] - 1.0) > tol:
            out.append("%s bandwidth at %d threads %+.0f%%" % (x["level"], x["threads"], 100 * (y / x["gbps"] - 1.0)))
    return out


def _install_ceilings(camp: Campaign, paths: List[str], force: bool) -> bool:
    """Installs the first of paths whose ceilings describe the campaign's machine and team as
    workdir/ceilings.json, and notes how the others differ from it."""
    threads = int(camp.c["backend"]["threads"])
    good = []
    for path in paths:
        try:
            ceil = op_perf.load(path)
        except op_perf.CeilingsError as e:
            log("refused %s" % e)
            continue
        bad = op_perf.machine_mismatch(ceil, camp.schema, threads)
        if bad and not force:
            log("refused %s: not the campaign's machine and team (--force installs it):\n  %s" % (
                path, "\n  ".join(bad)))
            continue
        good.append((os.path.abspath(path), ceil, bad))
    if not good:
        return False
    path, ceil, bad = good[0]
    for other, oc, _ in good[1:]:
        spread = _ceilings_spread(ceil, oc)
        if spread:
            log("note: %s differs from %s: %s" % (other, path, "; ".join(spread)))
    dest = os.path.join(camp.workdir, op_perf.CEILINGS)
    if path != dest:
        shutil.copyfile(path, dest)
    model = op_perf.model_check(ceil, camp.schema)
    camp.c["ceilings"] = dict(ceil.brief(), source=path, mismatch=bad, model=model)
    camp.save()
    camp._ceilings, camp._bounds = False, None
    log(camp.ceilings.summary())
    log("installed the ceilings of %s%s" % (path, " despite: " + "; ".join(bad) if bad else ""))
    if model:
        log("note: the library's machine model differs from the probe: %s" % "; ".join(model))
    return True


def _collect_probes(camp: Campaign, dirs: List[str], force: bool = False) -> bool:
    paths = []
    for d in dirs:
        path, tail = jobs.collect_probe(d)
        jobs.mark_collected(d, 1 if path else 0)
        _log_placement(d)
        if path is None:
            log("probe %s wrote no ceilings%s" % (d, ": " + tail if tail else ""))
        else:
            paths.append(path)
    return bool(paths) and _install_ceilings(camp, paths, force)


def cmd_probe(a: argparse.Namespace) -> int:
    """Measures the machine's ceilings with the campaign's team where its sessions run, one
    job per pod (or on this host), or installs a ceilings file measured there."""
    camp = Campaign(a.workdir)
    if a.ceilings:
        return 0 if _install_ceilings(camp, [a.ceilings], a.force) else 1
    pend = jobs.pending_probes(camp.workdir)
    if pend and not a.ignore_pending:
        sys.exit("probes not collected yet (run them, then tune.py collect):\n  " + "\n  ".join(pend))
    probe_bin = a.probe_bin or camp.c.get("probe_bin")
    if not probe_bin:
        sys.exit("no probe binary: pass --probe-bin (built with tools/op_perf_utility/probe/build.sh)")
    camp.c["probe_bin"] = os.path.abspath(probe_bin)
    camp.save()
    be = camp.backend()
    local = a.local or not be.runs_on_pod
    pods = _pods(a.pods) if a.pods is not None else list(camp.c.get("pods") or [])
    targets = [""] if local or not pods else pods
    dirs, scripts = [], []
    for pod in targets:
        dirs.append(_probe_dir(camp, "local" if local else pod or "pod"))
        scripts.append(jobs.write_probe(dirs[-1], be, camp.c["probe_bin"], pod, a.quick, a.seconds, a.repeats))
    launcher = camp.c.get("launcher")
    if local:
        if a.dry_run:
            log("probe written, not run: bash %s" % scripts[0])
            return 0
        with open(os.path.join(dirs[0], "launch.out"), "w", encoding="utf-8") as out:
            rc = subprocess.call(["bash", scripts[0]], stdout=out, stderr=subprocess.STDOUT)
        log("probe on this host: exit %d" % rc)
    elif a.dry_run or not launcher:
        log("probe jobs written, not launched:")
        for d, s, pod in zip(dirs, scripts, targets):
            log("  " + (jobs.launch_command(d, s, launcher, pod) if launcher else "<launcher> " + s))
        log("after they ran: tune.py collect --workdir %s" % camp.workdir)
        return 0
    else:
        running = [(d, jobs.launch_job(d, s, launcher, be.threads, camp.c.get("timeout_s", 7200), pod))
                   for d, s, pod in zip(dirs, scripts, targets)]
        for d, proc in running:
            log("probe %s: launcher exit %d" % (os.path.basename(d), proc.wait()))
    return 0 if _collect_probes(camp, dirs, a.force) else 1


def cmd_merge(a: argparse.Namespace) -> int:
    s = schema_mod.load_schema(a.schema, a.uarch)
    docs = []
    for path in a.files:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        errs, _ = exp.validate_doc(doc, s)
        if errs:
            sys.exit("%s fails validation:\n  %s" % (path, "\n  ".join(errs)))
        docs.append((os.path.abspath(path), doc))
    try:
        doc = exp.merge_docs(docs)
    except ValueError as e:
        sys.exit("merge: %s" % e)
    errs, _ = exp.validate_doc(doc, s)
    if errs:
        sys.exit("the merged file fails validation:\n  " + "\n  ".join(errs))
    _write_tuning_file(a.output, doc)
    log("wrote %s: %d entries from %d files" % (a.output, len(doc.get("entries", [])), len(docs)))
    return 0


def cmd_status(a: argparse.Namespace) -> int:
    camp = Campaign(a.workdir)
    recs = camp.db.load()
    summ = res_mod.summarize(recs, phases=["search"], z=camp.c["z"])
    status = res_mod.probe_status(recs)
    bad: Dict[str, int] = {}
    for st, _ in status.values():
        if st != res_mod.APPLIED:
            bad[st] = bad.get(st, 0) + 1
    log("%d problems, %d with results; probes not applied: %s; pending sessions: %d" % (
        len(camp.problems), len(summ), bad or "none", len(jobs.pending_sessions(camp.workdir))))
    cal = camp.c.get("calibration")
    if cal:
        log("calibration %s: geomean ratio %.4f over the %d problems it changes; %s" % (
            "kept" if cal.get("accepted") else "not kept", cal.get("geomean_changed", float("nan")),
            cal.get("changed", 0), "; ".join("%s %s" % (d, cand_mod.format_settings(c, camp.schema))
                                             for d, c in sorted(cal.get("configs", {}).items()))))
    if camp.model:
        log("the campaign's machine model (every run and the export take it): %s" % camp.model)
    ceil, rows = camp.ceilings, {}
    if ceil is not None:
        op_perf.attach(summ, camp.bounds)
        conf = res_mod.summarize(recs, phases=["confirm"], z=camp.c["z"])
        rows = {r["problem"]: r for r in op_perf.efficiency_rows(summ, camp.problems, camp.bounds,
                                                                 camp.c["min_gain"], conf)}
        log("ceilings of %s (%d threads, %s weights): the built-in plans reach %s%% of their bounds, the best "
            "plans %s%% (geomeans; a search's best counts until a confirmation rejects it)" % (
                ceil.doc.get("created", "?"), ceil.threads, "cold" if camp.cold else "warm",
                op_perf.geomean_pct(rows.values(), "builtin_pct"), op_perf.geomean_pct(rows.values(), "best_pct")))
    for k, ps in sorted(summ.items(), key=lambda kv: kv[0]):
        b = ps.best(camp.c["min_gain"], significant_only=True)
        p = camp.by_key.get(k)
        r = rows.get(k)
        log("  %-40s built-in %.4f ms (noise %.3f), %3d candidates, best %s%s" % (
            p.label() if p else k[:40], ps.default_ms, ps.default_noise, len(ps.cands),
            "%s (%.3f)" % (b.text, b.ratio) if b else "-",
            "; %s-bound, built-in %.0f%%, best %.0f%% of it%s" % (
                ps.bound, r["builtin_pct"], r["best_pct"], " (%s)" % r["best_status"] if r["best_status"] else "")
            if r and r["builtin_pct"] is not None else ""))
    return 0


# ---------------------------------------------------------------- arguments

def _common_schema(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--schema", help="SchemaDump JSON or gtest log (default: fixtures/schema_dump.json, an example "
                                     "machine; a replay or benchdnn campaign's init needs its own)")
    sp.add_argument("--uarch", help="UarchParams overrides, e.g. family_l3_cores=8,l2_bytes=1048576")


def _common_problems(sp: argparse.ArgumentParser, require_threads: bool = False) -> None:
    sp.add_argument("--shapes", help="TSV with model, name, N, K, wei, calls, m_lo, m_hi")
    sp.add_argument("--problems-file", help="JSON list of problems")
    sp.add_argument("--problem", action="append", help="dtype=s8,m=1,n=4096,k=4096[,threads=T,...] (repeatable)")
    sp.add_argument("--dtypes", help="weight types to keep, e.g. s8 or bf16,s8,s4,f16")
    sp.add_argument("--s4-group", type=int, default=128,
                    help="group size along K of the s4 shapes whose TSV row names none (-1: one group over K)")
    sp.add_argument("--m-classes", default=prob_mod.DEFAULT_M_CLASSES, help="lo[-[hi]][:rep/rep],...")
    sp.add_argument("--min-calls", type=int, default=0)
    sp.add_argument("--pack-nr", type=_positive_int, default=32)
    sp.add_argument("--threads", type=_positive_int, required=require_threads,
                    help="the team: of the shapes, and of a problem that gives no threads=%s" % (
                        " (the backend's)" if require_threads else ""))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("schema", help="show, compare or extract the schema")
    _common_schema(sp)
    sp.add_argument("--compare", help="another schema to diff against")
    sp.add_argument("--extract", help="gtest log holding the SchemaDump output")
    sp.add_argument("--machine-of", help="with --extract: the machine fields (hw, uarch, hw_match) of this "
                                         "schema instead of the dump's (refresh_fixtures.sh: the fixture's)")
    sp.add_argument("-o", "--output")
    sp.set_defaults(fn=cmd_schema)

    sp = sub.add_parser("problems", help="list the problems of a shape list and M classes")
    _common_problems(sp)
    sp.add_argument("-o", "--output")
    sp.set_defaults(fn=cmd_problems)

    sp = sub.add_parser("space", help="show one problem's candidate space")
    _common_schema(sp)
    sp.add_argument("--problem", required=True, help="dtype=s8,m=8,n=4096,k=4096[,threads=T,...]")
    sp.add_argument("--threads", type=_positive_int, help="the team of a problem that gives no threads=")
    sp.add_argument("--keys")
    sp.add_argument("--values", action="append", help="key=a|b (repeatable)")
    sp.add_argument("--allow-bit-changing", action="store_true")
    sp.add_argument("--keep-threads", action="store_true", help="no plan with fewer threads than the built-in one")
    sp.add_argument("--max-keys", type=int, default=1)
    sp.add_argument("--list", type=int, default=40)
    sp.set_defaults(fn=cmd_space)

    sp = sub.add_parser("init", help="create a campaign")
    sp.add_argument("--workdir", required=True)
    sp.add_argument("--force", action="store_true")
    _common_schema(sp)
    _common_problems(sp, require_threads=True)
    sp.add_argument("--backend", choices=sorted(BACKENDS), required=True)
    sp.add_argument("--replay-bin")
    sp.add_argument("--preload", help="replay: colon-separated libraries to preload (tcmalloc, libiomp5)")
    sp.add_argument("--layers", type=int, default=4)
    sp.add_argument("--iters", type=int, default=30)
    sp.add_argument("--warmup", type=int, default=2)
    sp.add_argument("--budget-ms", type=int, default=1500)
    sp.add_argument("--scale-dt", default="bf16")
    sp.add_argument("--group-cost", type=float, default=0.0,
                    help="replay: most estimated seconds per process run of a group, at the layers it times "
                         "(0: no cap)")
    sp.add_argument("--group-gb", type=float, default=0.0,
                    help="replay: most weight GB one process allocates, every layer it times (0: no cap; "
                         "at least --cold-mb; a problem whose process alone is above it is skipped)")
    sp.add_argument("--cold-mb", type=float, default=-1.0,
                    help="replay: least MB of distinct weights a timed process cycles through, raising its layers "
                         "(default: eight times the L3 of the domains the team spans; 0: --layers as given)")
    sp.add_argument("--benchdnn")
    sp.add_argument("--whole-file", action="store_true", help="benchdnn: all lines of a run in one process")
    sp.add_argument("--iters-scale", type=float, default=1.0)
    sp.add_argument("--noise", type=float, default=0.02, help="synthetic: log-normal noise")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--keys", help="searched keys (default: every key that keeps the bits)")
    sp.add_argument("--values", action="append", help="key=a|b (repeatable)")
    sp.add_argument("--allow-bit-changing", action="store_true",
                    help="search keys that change output bits (entries then need a model-level accuracy check)")
    sp.add_argument("--keep-threads", action="store_true",
                    help="leave out plans with fewer threads than the built-in plan (a smaller team changes the "
                         "thread team of the calls around it)")
    sp.add_argument("--launcher", help="e.g. '<tools>/run_one.sh --cmd {dir} -- bash {script}'")
    sp.add_argument("--pods", help="pods of the sessions of a round, comma separated: session i runs with "
                                   "POD=<i-th pod> ({pod} in --launcher), at most one session per pod")
    sp.add_argument("--repeats", type=int, default=2)
    sp.add_argument("--confirm-repeats", type=int, default=4)
    sp.add_argument("--parallel", type=int, default=1, help="sessions (pod claims) per round")
    sp.add_argument("--timeout", type=int, default=7200, help="seconds per session")
    sp.add_argument("--min-gain", type=float, default=0.02)
    sp.add_argument("--z", type=float, default=2.0)
    sp.set_defaults(fn=cmd_init)

    sp = sub.add_parser("search", help="run search rounds")
    sp.add_argument("--workdir", required=True)
    sp.add_argument("--strategy", choices=("grid", "random", "guided", "local"), default="guided")
    sp.add_argument("--seeds", type=int, default=2,
                    help="local: best significant candidates per problem whose neighbours are proposed")
    sp.add_argument("--budget", type=int, default=32)
    sp.add_argument("--batch", type=int, default=8)
    sp.add_argument("--rounds", type=int)
    sp.add_argument("--max-keys", type=int)
    sp.add_argument("--p-change", type=float)
    sp.add_argument("--init", type=int, default=8)
    sp.add_argument("--pool", type=int, default=400)
    sp.add_argument("--explore", type=float, default=0.25)
    sp.add_argument("--kappa", type=float, default=1.0)
    sp.add_argument("--surrogate", choices=("auto", "gbt", "forest", "knn"), default="auto")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--ms", help="search only the problems at these Ms, e.g. 16,32")
    sp.add_argument("--keys", help="searched keys and their order for this search (default: the campaign's)")
    sp.add_argument("--values", action="append", help="key=a|b for this search (repeatable)")
    sp.add_argument("--parallel", type=int, help="sessions of this search (default: the campaign's)")
    sp.add_argument("--pods", help="pods of this search's sessions (default: the campaign's)")
    sp.add_argument("--prioritize", nargs="?", const="calls", choices=("calls", "relative"),
                    help="split budget x problems by headroom on the measured machine (needs tune.py probe): "
                         "calls (the default) by calls at the problem's M x time x (1 - efficiency), relative "
                         "by (1 - efficiency) alone, for shapes whose calls are flat")
    sp.add_argument("--skip-at-pct", type=float,
                    help="no candidates for a problem whose built-in plan reaches this %% of its bound")
    sp.add_argument("--stop-at-pct", type=float,
                    help="no more candidates for a problem once its best candidate reaches this %% of its bound")
    sp.add_argument("--scout", type=int, default=1,
                    help="with the three above: candidates of a problem not timed yet, in its first round")
    sp.add_argument("--dry-run", action="store_true", help="write the sessions and stop")
    sp.add_argument("--ignore-pending", action="store_true")
    sp.set_defaults(fn=cmd_search)

    sp = sub.add_parser("collect", help="read sessions run by hand into the results store")
    sp.add_argument("--workdir", required=True)
    sp.add_argument("--force", action="store_true", help="collect sessions without outputs (as failed)")
    sp.add_argument("sessions", nargs="*")
    sp.set_defaults(fn=cmd_collect)

    sp = sub.add_parser("confirm", help="re-run every class winner against the built-in plan")
    sp.add_argument("--workdir", required=True)
    sp.add_argument("--top", type=int, default=3,
                    help="best candidates of each M first measured at the other Ms of its class")
    sp.add_argument("--only-new", action="store_true",
                    help="confirm only winners without confirmation results yet")
    sp.add_argument("--fallback", action="store_true",
                    help="for winners no confirmed candidate covers: confirm their best alternative not run yet")
    sp.add_argument("--alone", action="store_true",
                    help="time each winner in a slot of its own, the other problems of its process at their "
                         "built-in plans (in a slot of every problem's winner, one plan can change another's time)")
    sp.add_argument("--parallel", type=int, help="sessions of each round (default: the campaign's)")
    sp.add_argument("--pods", help="pods of the sessions (default: the campaign's)")
    sp.add_argument("--dry-run", action="store_true")
    sp.add_argument("--ignore-pending", action="store_true")
    sp.set_defaults(fn=cmd_confirm)

    sp = sub.add_parser("export", help="write the tuning file (version %d with the campaign's machine model after a "
                                       "kept calibration, for this CPU only)" % exp.MODEL_VERSION)
    sp.add_argument("--workdir", required=True)
    sp.add_argument("-o", "--output", required=True)
    sp.add_argument("--rules", choices=("tree", "ordered", "none"), default="tree")
    sp.add_argument("--max-depth", type=int, default=4)
    sp.add_argument("--min-leaf", type=int, default=3)
    sp.add_argument("--folds", type=int, default=5)
    sp.add_argument("--hw-match", choices=("fields", "none"),
                    help="hardware block: fields (the default) or none (a file for any CPU; refused with a model)")
    sp.add_argument("--hw-keys", help="hardware keys to write (default %s; with a model %s, which include %s)" % (
        ",".join(exp.HW_DEFAULT_KEYS), ",".join(exp.MODEL_HW_DEFAULT_KEYS), ",".join(exp.MODEL_HW_KEYS)))
    sp.add_argument("--hw-set", action="append",
                    help="key=value written instead of the machine's value, e.g. model=0-15, "
                         "l3_kib=16384|32768, cores=64-, vendor=A|B, isa=avx512bf16+avx512vnni (repeatable)")
    sp.add_argument("--no-cores", action="store_true",
                    help="no cores requirement in the hardware block (default: at least the cores the campaign's "
                         "team ran on, so the entries apply only where they were measured)")
    sp.add_argument("--no-confirm", action="store_true", help="export winners without a confirmation run")
    sp.add_argument("--allow-bit-changing", action="store_true")
    sp.add_argument("--exclude", action="append",
                    help="entry ids to leave out (comma separated, or @file with one id per line; repeatable)")
    sp.add_argument("--no-calibration-rule", action="store_true",
                    help="the calibrated values in the entries only, no rule for the other calls (a file "
                         "tune.py merge takes)")
    sp.set_defaults(fn=cmd_export)

    sp = sub.add_parser("calibrate",
                        help="A/B the probe's machine model and the cost model's other inputs from the machine's "
                             "ceilings; kept, the model is the campaign's and the inputs the search's base")
    sp.add_argument("--workdir", required=True)
    sp.add_argument("--keys", help="the cm_* keys calibrated with the model, of %s, or none (default: %s)" % (
        ",".join(calib_mod.KEYS), ",".join(calib_mod.DEFAULT_KEYS)))
    sp.add_argument("--repeats", type=int, help="repeats of the A/B (default: the campaign's confirm repeats)")
    sp.add_argument("--calib-min-gain", type=float, default=0.01,
                    help="least gain of the geomean ratio of the problems whose plans change that keeps "
                         "the model and the values")
    sp.add_argument("--parallel", type=int, help="sessions of the A/B (default: the campaign's)")
    sp.add_argument("--pods", help="pods of the A/B's sessions (default: the campaign's)")
    sp.add_argument("--dry-run", action="store_true")
    sp.add_argument("--ignore-pending", action="store_true")
    sp.set_defaults(fn=cmd_calibrate)

    sp = sub.add_parser("check", help="validate a tuning file and show what it gives problems")
    sp.add_argument("file")
    sp.add_argument("--workdir")
    _common_schema(sp)
    sp.add_argument("--problem", action="append", help="dtype=s8,m=1,n=4096,k=4096[,threads=T,...] (repeatable)")
    sp.add_argument("--threads", type=_positive_int, help="the team of a problem that gives no threads=")
    sp.set_defaults(fn=cmd_check)

    sp = sub.add_parser("verify", help="run a tuning file against the built-in plan on a pod and check its plans")
    sp.add_argument("file")
    sp.add_argument("--workdir", required=True)
    sp.add_argument("--dir", help="the verification's directory (default <workdir>/verify)")
    sp.add_argument("--ms", help="verify only the problems at these Ms")
    sp.add_argument("--dry-run", action="store_true", help="write the job and stop")
    sp.set_defaults(fn=cmd_verify)

    sp = sub.add_parser("probe", help="measure the machine's ceilings where the campaign's sessions run")
    sp.add_argument("--workdir", required=True)
    sp.add_argument("--probe-bin", help="the probe (tools/op_perf_utility/probe/build.sh; kept in campaign.json)")
    sp.add_argument("--local", action="store_true", help="run the probe on this host, not through the launcher")
    sp.add_argument("--pods", help="pods to probe, comma separated (default: the campaign's)")
    sp.add_argument("--ceilings", help="install this ceilings file instead of probing")
    sp.add_argument("--quick", action="store_true", help="short measurements, for a smoke test")
    sp.add_argument("--seconds", type=float, default=0.0, help="seconds per measurement (default: the probe's)")
    sp.add_argument("--repeats", type=int, default=0, help="repeats per measurement (default: the probe's)")
    sp.add_argument("--force", action="store_true",
                    help="install ceilings of another machine or team than the campaign's")
    sp.add_argument("--dry-run", action="store_true", help="write the probe jobs and stop")
    sp.add_argument("--ignore-pending", action="store_true")
    sp.set_defaults(fn=cmd_probe)

    sp = sub.add_parser("merge", help="one tuning file of the entries of several version %d files (a file with a "
                                      "machine model stays in its run directory)" % exp.VERSION)
    sp.add_argument("files", nargs="+")
    sp.add_argument("-o", "--output", required=True)
    _common_schema(sp)
    sp.set_defaults(fn=cmd_merge)

    sp = sub.add_parser("status", help="results so far")
    sp.add_argument("--workdir", required=True)
    sp.set_defaults(fn=cmd_status)
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return a.fn(a)
    except BrokenPipeError:
        devnull = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(devnull, sys.stdout.fileno())
        finally:
            os.close(devnull)
        return 0


if __name__ == "__main__":
    sys.exit(main())
