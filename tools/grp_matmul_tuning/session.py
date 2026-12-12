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
"""Sessions: one self-contained bash script per group of problems of one dtype,
shape and team, and the records of its outputs.

Each run is its own moe_replay process (the library reads its config once per
process), pinned with OMP_NUM_THREADS, OMP_PROC_BIND=close and
OMP_PLACES=cores, with every ZENDNNL_* variable of the caller unset and
ZENDNNL_GRP_MATMUL_ALGO=4.  Slot 0 of a problem is the built-in settings,
slot j its j-th candidate (space.env: the clauses that select its calls).

Order: one probe per (problem, slot) first, at ZENDNNL_API_LOG_LEVEL=4 with
--layers 1 --iters 1 --warmup 0 --check 1, whose plan lines go to
probe/<pid>.<slot>.plan; then, per repeat and problem, the built-in run, the
candidates (reversed on odd repeats) and the built-in run again, as
native_brgemm_tuning/backends/jobs.py orders them.  With dedup, a candidate
whose probe gives the plan signature of an earlier slot of its problem is not
timed (same.txt); its result is that slot's.

The session directory gets out/<run>.txt (stdout and stderr) and
out/<run>.rc, probe/, same.txt, session.log (the script's own output) and
done; collect() reads them.
"""

from __future__ import annotations

import json
import os
import re
import shlex
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import TOOL_NAME, TOOL_VERSION
from . import config as C
from . import planlog as PL
from . import space as SP
from .campaign import COLLECTED, DONE, MANIFEST
from .problems import Problem
from .results import utc_now

SCRIPT = "run.sh"
SAME = "same.txt"
# A run's output hash (CHECK name=NAME hash=HASH): a probe without a well-formed one checked no output bits.
HASH_RE = re.compile(r"[0-9a-f]{16}")
CHECK_LINE_ERE = r"CHECK name=[^ ]+ hash=[0-9a-f]{16}"

# The plan signature of a probe's plan lines, as planlog.signature computes it (POSIX awk).
SIGNATURE_AWK = r"""{
    i = index($0, "[GRP_MATMUL.NTILE_FLAT_PARALLEL.PLAN]")
    if (!i) next
    n = split(substr($0, i), t, " ")
    split("", f)
    for (k = 2; k <= n; k++) {
        e = index(t[k], "=")
        if (e) f[substr(t[k], 1, e - 1)] = substr(t[k], e + 1)
    }
    s = s (c++ ? ";" : "") f["units"] "," f["n13"] "," f["runs"] "," f["sweep"] "," f["chunk13"] "," \
        f["chunk2"] "," f["order"] "," f["shared"] "," f["share_chunks"]
    if (f["sweep"] == "1") sw = 1
    if (f["shared"] == "1") sh = 1
}
END {
    if (c) print s "|" x (sw ? "|heavy_light=" hl : "") (sh ? "|share_min_steps=" sms : "")
}"""


def run_name(sid: str, run_id: str) -> str:
    """The --name of a run, which its CONFIG, RESULT, CHECK and ERROR lines echo."""
    return "%s.%s" % (sid, run_id)


def build_manifest(sid: str, stage: str, round_: int, problems: Sequence[Problem],
                   candidates: Dict[str, Sequence[Dict[str, Any]]], replay: Sequence[str],
                   params: Dict[str, Any]) -> Dict[str, Any]:
    """The session's slots and runs.  params: repeats, layers, iters, warmup, seed, dedup, match_threads,
    api and env (extra variables of every run)."""
    if not problems:
        raise ValueError("a session needs a problem")
    keys = {p.group_key for p in problems}
    if len(keys) > 1:
        raise ValueError("a session's problems share dtype, shape and threads: %s" % sorted(map(str, keys)))
    threads, api = bool(params.get("match_threads", True)), params.get("api")
    slots: Dict[str, List[Dict[str, Any]]] = {}
    for p in problems:
        seen = {""}
        lst = [{"slot": 0, "text": "", "config": {}, "env": "-", "extras": list(SP.extras(p, {}))}]
        for cfg in candidates.get(p.pid, []):
            t = SP.text(cfg)
            if t in seen:
                continue
            seen.add(t)
            env = SP.env(p, cfg, threads, api)
            warnings = C.parse_config(env)[1]
            if warnings:
                raise ValueError("%s: candidate %s: %s" % (p.pid, t, warnings[0]))
            lst.append({"slot": len(lst), "text": t, "config": dict(cfg), "env": env,
                        "extras": list(SP.extras(p, cfg))})
        slots[p.pid] = lst
    seed, repeats = int(params.get("seed", 1)), max(1, int(params.get("repeats", 3)))
    runs: List[Dict[str, Any]] = []

    def add(kind: str, p: Problem, j: int, rep: int) -> None:
        rid = "%s%04d" % (kind[0], 1 + sum(r["kind"] == kind for r in runs))
        if kind == "probe":
            extra = ["--layers", "1", "--iters", "1", "--warmup", "0", "--check", "1"]
        else:
            extra = ["--layers", str(params.get("layers", 4)), "--iters", str(params.get("iters", 30)),
                     "--warmup", str(params.get("warmup", 3)), "--check", "0"]
        runs.append({"id": rid, "kind": kind, "pid": p.pid, "slot": j, "repeat": rep, "pos": len(runs),
                     "level": 4 if kind == "probe" else None,
                     "argv": p.replay_args() + extra + ["--name", run_name(sid, rid), "--seed", str(seed)]})

    for p in problems:
        for j in range(len(slots[p.pid])):
            add("probe", p, j, -1)
    for rep in range(repeats):
        for p in problems:
            order = list(range(1, len(slots[p.pid])))
            if rep % 2:
                order.reverse()
            for j in [0] + order + [0]:
                add("timed", p, j, rep)
    return {
        "tool": TOOL_NAME, "version": TOOL_VERSION, "session": sid, "stage": stage, "round": round_,
        "created": utc_now(), "replay": list(replay), "threads": problems[0].threads, "repeats": repeats,
        "layers": int(params.get("layers", 4)), "iters": int(params.get("iters", 30)),
        "warmup": int(params.get("warmup", 3)), "seed": seed, "dedup": bool(params.get("dedup", True)),
        "match_threads": threads, "api": api, "env": dict(params.get("env") or {}),
        "omp": params.get("omp") or "gomp", "preload": params.get("preload") or "",
        "problems": {p.pid: p.to_dict() for p in problems}, "slots": slots, "runs": runs,
    }


def script_text(man: Dict[str, Any]) -> str:
    q = shlex.quote
    p0 = next(iter(man["problems"].values()))
    configs = sum(len(v) for v in man["slots"].values())
    lines = [
        "#!/bin/bash",
        "# %s session %s (%s, round %d): %d problem(s) of %s %s on %d threads, %d configs (built-in and"
        % (TOOL_NAME, man["session"], man["stage"], man["round"], len(man["problems"]), p0["dtype"],
           Problem.from_dict(p0).shape_arg, man["threads"], configs),
        "# candidates).  Probes first (ZENDNNL_API_LOG_LEVEL=4, one layer and iteration); then per repeat (%d)"
        % man["repeats"],
        "# and problem the built-in run, the candidates (reversed on odd repeats) and the built-in run again,",
        "# %s." % ("skipping a candidate whose probe planned as an earlier slot's" if man["dedup"]
                   else "every candidate timed"),
        "# Usage: bash run.sh   (GMT_REPLAY=\"<command line>\" replaces the moe_replay command; a run is stopped",
        "# after GMT_RUN_TIMEOUT seconds, 1800 by default, and counts as failed)",
        "set -uo pipefail",
        'S=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)',
        'if [ -n "${GMT_REPLAY:-}" ]; then',
        '    read -r -a REPLAY <<< "$GMT_REPLAY"',
        "else",
        "    REPLAY=(%s)" % " ".join(q(w) for w in man["replay"]),
        "fi",
        "THREADS=%d" % man["threads"],
        "RUN_TIMEOUT=${GMT_RUN_TIMEOUT:-1800}",
        "OMP_KIND=%s" % q(man.get("omp", "gomp")),
        "PRELOAD=%s" % q(man.get("preload", "")),
        "DEDUP=%d" % (1 if man["dedup"] else 0),
        "# The first $THREADS CPUs of this process's CPU set, comma-separated.",
        "cpu_list() {",
        "    awk -v n=\"$1\" '/^Cpus_allowed_list/ { k = split($2, p, \",\"); out = \"\"; c = 0",
        "        for (i = 1; i <= k && c < n; i++) { m = split(p[i], r, \"-\"); lo = r[1] + 0; hi = (m > 1 ? r[2] : r[1]) + 0",
        "            for (x = lo; x <= hi && c < n; x++) { out = out (c ? \",\" : \"\") x; c++ } }",
        "        print out }' /proc/self/status",
        "}",
        "PROCLIST=$(cpu_list \"$THREADS\")",
        "# The driver build, once per session (collect keeps it with the records).",
        '[ -e "$S/driver.txt" ] || sha256sum "$(command -v "${REPLAY[0]}")" 2> /dev/null | cut -c1-64 > "$S/driver.txt"',
        "TAG=%s" % q(PL.TAG),
        "declare -A SIG=() SAME=()",
        "",
        "# run ID LEVEL CONFIG ARG...: one moe_replay process; its output in out/ID.txt, its exit status in out/ID.rc.",
        "run() {",
        "    local id=$1 lvl=$2 cfg=$3 rc",
        "    shift 3",
        "    (",
        "        for v in $(compgen -e | grep '^ZENDNNL_'); do unset \"$v\"; done",
        '        export ZENDNNL_GRP_MATMUL_ALGO=4 OMP_NUM_THREADS="$THREADS"',
        "        # gomp: libgomp's binding; iomp: vLLM's (libiomp5 preloaded, pinned by KMP_AFFINITY), as",
        "        # libgomp's variables would pin every libiomp5 thread to one CPU.",
        '        if [ "$OMP_KIND" = iomp ]; then',
        "            unset OMP_PROC_BIND OMP_PLACES",
        '            export LD_PRELOAD="$PRELOAD${LD_PRELOAD:+:$LD_PRELOAD}"',
        '            export KMP_AFFINITY="granularity=fine,explicit,proclist=[$PROCLIST]" KMP_BLOCKTIME=5 KMP_TPAUSE=0',
        "        else",
        "            export OMP_PROC_BIND=close OMP_PLACES=cores",
        "        fi",
    ]
    lines += ["        export %s=%s" % (k, q(str(v))) for k, v in sorted(man["env"].items())]
    lines += [
        '        if [ "$cfg" != - ]; then export %s="$cfg"; fi' % C.ENV,
        '        if [ "$lvl" != - ]; then export ZENDNNL_API_LOG_LEVEL="$lvl"; fi',
        '        exec timeout --foreground -k 30 "$RUN_TIMEOUT" "${REPLAY[@]}" "$@"',
        '    ) > "$S/out/$id.txt" 2>&1',
        "    rc=$?",
        '    echo "$rc" > "$S/out/$id.rc"',
        "    echo \"run $id rc=$rc $(date -u '+%T')\"",
        '    return "$rc"',
        "}",
        "",
        "# signature PLAN_FILE STATIC HEAVY_LIGHT SHARE_MIN_STEPS: the plan signature, empty without plan lines.",
        "signature() {",
        "    awk -v x=\"$2\" -v hl=\"$3\" -v sms=\"$4\" '%s' \"$1\"" % SIGNATURE_AWK,
        "}",
        "",
        "# probe ID PROBLEM SLOT STATIC HEAVY_LIGHT SHARE_MIN_STEPS CONFIG ARG...: the run at log level 4, its",
        "# plan lines and signature in probe/PROBLEM.SLOT.plan and .sig; a slot whose signature an earlier slot",
        "# of its problem has, from a probe that succeeded and printed its output hash, is not timed (same.txt:",
        "# PROBLEM SLOT EARLIER_SLOT).",
        "probe() {",
        "    local id=$1 p=$2 j=$3 x=$4 hl=$5 sms=$6 cfg=$7 sig key ok=0",
        "    shift 7",
        '    run "$id" 4 "$cfg" "$@" && grep -Eq "%s" "$S/out/$id.txt" && ok=1' % CHECK_LINE_ERE,
        '    grep -F "$TAG" "$S/out/$id.txt" > "$S/probe/$p.$j.plan"',
        '    sig=$(signature "$S/probe/$p.$j.plan" "$x" "$hl" "$sms")',
        "    printf '%s\\n' \"$sig\" > \"$S/probe/$p.$j.sig\"",
        '    if [ "$DEDUP" != 1 ] || [ -z "$sig" ] || [ "$ok" != 1 ]; then return 0; fi',
        '    key="$p|$sig"',
        '    if [ -n "${SIG[$key]:-}" ]; then',
        '        SAME[$p.$j]=${SIG[$key]}',
        '        echo "$p $j ${SIG[$key]}" >> "$S/%s"' % SAME,
        '        echo "same $p slot $j as slot ${SIG[$key]}"',
        "    else",
        '        SIG[$key]=$j',
        "    fi",
        "}",
        "",
        "# timed ID PROBLEM SLOT CONFIG ARG...: a timed run, unless its slot plans as an earlier one.",
        "timed() {",
        "    local id=$1 p=$2 j=$3 cfg=$4",
        "    shift 4",
        '    if [ -n "${SAME[$p.$j]:-}" ]; then',
        '        echo "skip $id: $p slot $j plans as slot ${SAME[$p.$j]}"',
        "        return 0",
        "    fi",
        '    run "$id" - "$cfg" "$@"',
        "}",
        "",
        "main() {",
        '    if [ -e "$S/%s" ] && [ "${GMT_FORCE:-0}" != 1 ]; then' % DONE,
        '        echo "session already ran ($(cat "$S/%s")); GMT_FORCE=1 runs it again"' % DONE,
        "        return 1",
        "    fi",
        '    if [ -e "$S/%s" ]; then echo "session already collected"; return 1; fi' % COLLECTED,
        '    rm -rf "$S/out" "$S/probe" "$S/%s" "$S/%s"' % (SAME, DONE),
        '    mkdir -p "$S/out" "$S/probe"',
        '    : > "$S/%s"' % SAME,
        "    echo \"session %s host=$(hostname) cpus=$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status)"
        " nproc=$(nproc) threads=$THREADS start=$(date -u '+%%F %%T UTC')\"" % man["session"],
        '    if [ "$(nproc)" -lt "$THREADS" ]; then echo "warning: $THREADS threads on $(nproc) CPUs"; fi',
    ]
    slots = man["slots"]
    for r in man["runs"]:
        s = slots[r["pid"]][r["slot"]]
        argv = " ".join(q(a) for a in r["argv"])
        if r["kind"] == "probe":
            x, hl, sms = s["extras"]
            lines.append("    probe %s %s %d %s %s %s %s %s" % (
                r["id"], q(r["pid"]), r["slot"], q(x), q(hl), q(sms), q(s["env"]), argv))
        else:
            lines.append("    timed %s %s %d %s %s" % (r["id"], q(r["pid"]), r["slot"], q(s["env"]), argv))
    lines += [
        "    date -u '+%%F %%T UTC' > \"$S/%s\"" % DONE,
        '    echo "done $(cat "$S/%s")"' % DONE,
        "}",
        "",
        'main "$@" 2>&1 | tee -a "$S/session.log"',
        'exit "${PIPESTATUS[0]}"',
    ]
    return "\n".join(lines) + "\n"


def write_session(sdir: str, man: Dict[str, Any]) -> str:
    """Writes the session directory (refusing an existing one); returns its script."""
    if os.path.exists(os.path.join(sdir, MANIFEST)):
        raise FileExistsError("session %s exists; outputs of two sessions must not mix" % sdir)
    os.makedirs(sdir, exist_ok=True)
    script = os.path.join(sdir, SCRIPT)
    with open(script, "w", encoding="utf-8") as f:
        f.write(script_text(man))
    os.chmod(script, 0o755)
    with open(os.path.join(sdir, MANIFEST), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1, sort_keys=True)
    return script


def load_manifest(sdir: str) -> Dict[str, Any]:
    with open(os.path.join(sdir, MANIFEST), encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- outputs

_LINE = re.compile(r"\b(CONFIG|RESULT|CHECK|ERROR) name=(\S+)")
_MACHINE = PL.CONFIG_TAG + " machine: "
_HARDWARE = PL.CONFIG_TAG + " hardware: "
_FLOATS = ("median_us", "mean_us", "min_us", "p90_us", "mad_us")


def parse_output(text: str) -> Dict[str, Dict[str, Dict[str, str]]]:
    """kind (CONFIG, RESULT, CHECK, ERROR) -> name -> fields of the driver's lines (an ERROR's what= runs to
    the end of its line); the last line of a kind and name stands."""
    out: Dict[str, Dict[str, Dict[str, str]]] = {"CONFIG": {}, "RESULT": {}, "CHECK": {}, "ERROR": {}}
    for line in text.splitlines():
        m = _LINE.search(line)
        if not m:
            continue
        kind, rest = m.group(1), line[m.end(1):].strip()
        what = None
        if kind == "ERROR":
            rest, sep, what = rest.partition(" what=")
            if not sep and rest.startswith("what="):
                rest, what = "", rest[len("what="):]
        fields: Dict[str, str] = {}
        for tok in rest.split():
            k, eq, v = tok.partition("=")
            if eq:
                fields[k] = v.replace("%20", " ")
        if what is not None:
            fields["what"] = what.strip().replace("%20", " ")
        out[kind][fields.get("name", m.group(2))] = fields
    return out


def machine_line(text: str) -> Optional[str]:
    """The library's view of the machine (its config log's "machine:" line at info level), or None."""
    for line in text.splitlines():
        i = line.find(_MACHINE)
        if i >= 0:
            return line[i + len(_MACHINE):].strip()
    return None


def hardware_line(text: str) -> Optional[Dict[str, Any]]:
    """The facts a tuning file's hardware block is matched against (its config log's "hardware:" line at info
    level: l1d_kib, l2_kib, l3_kib, l3_cores, cores, isa=a+b), or None."""
    for line in text.splitlines():
        i = line.find(_HARDWARE)
        if i < 0:
            continue
        out: Dict[str, Any] = {}
        for tok in line[i + len(_HARDWARE):].split():
            k, eq, v = tok.partition("=")
            if not eq:
                continue
            if k == "isa":
                out[k] = [] if v == "-" else [x for x in v.split("+") if x]
            elif v.lstrip("-").isdigit():
                out[k] = int(v)
        return out or None
    return None


def _read(path: str) -> Optional[str]:
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def _rc(sdir: str, rid: str) -> Optional[int]:
    t = _read(os.path.join(sdir, "out", rid + ".rc"))
    t = (t or "").strip()
    return int(t) if t.lstrip("-").isdigit() else None


def read_same(sdir: str) -> Dict[Tuple[str, int], int]:
    """(pid, slot) -> the earlier slot it plans as."""
    out: Dict[Tuple[str, int], int] = {}
    for line in (_read(os.path.join(sdir, SAME)) or "").splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit():
            out[(parts[0], int(parts[1]))] = int(parts[2])
    return out


def _failure(text: Optional[str], rc: Optional[int], name: str, fields: Dict[str, Dict[str, Dict[str, str]]]) -> str:
    """Why a run left no usable output, or ""."""
    if text is None:
        return "no output (the run did not happen)"
    err = fields["ERROR"].get(name)
    if err is not None:
        return "ERROR status=%s: %s" % (err.get("status", "?"), err.get("what", ""))
    if rc is None:
        return "no exit status (the run was cut off)"
    if rc != 0:
        return "exit status %d" % rc
    return ""


def collect(sdir: str, partial: bool = False) -> List[Dict[str, Any]]:
    """The records of a session whose script has run (partial: before it is done)."""
    man = load_manifest(sdir)
    if not partial and not os.path.exists(os.path.join(sdir, DONE)):
        raise RuntimeError("session %s has not finished (no %s); --partial reads what it has" % (sdir, DONE))
    sid, slots = man["session"], man["slots"]
    problems = {k: Problem.from_dict(d) for k, d in man["problems"].items()}
    same = read_same(sdir)
    base = {"session": sid, "stage": man["stage"], "round": man["round"],
            "driver": (_read(os.path.join(sdir, "driver.txt")) or "").strip() or None}

    def head(kind: str, r: Dict[str, Any]) -> Dict[str, Any]:
        s = slots[r["pid"]][r["slot"]]
        return dict(base, kind=kind, pid=r["pid"], slot=r["slot"], text=s["text"], config=s["config"],
                    problem=problems[r["pid"]].to_dict(), run=r["id"])

    probes: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for r in man["runs"]:
        if r["kind"] != "probe":
            continue
        s = slots[r["pid"]][r["slot"]]
        name = run_name(sid, r["id"])
        text, rc = _read(os.path.join(sdir, "out", r["id"] + ".txt")), _rc(sdir, r["id"])
        fields = parse_output(text or "")
        lines = PL.plan_lines(text or "")
        sig = PL.signature(lines, *s["extras"])
        why = _failure(text, rc, name, fields)
        h = fields["CHECK"].get(name, {}).get("hash")
        if why:
            st = "failed"
        else:
            clauses = C.parse_config(s["env"] if s["env"] != "-" else "")[0]
            st, why = PL.verdict(lines, clauses, PL.dropped_clauses(text or ""))
            if st in PL.GOOD and not (h and HASH_RE.fullmatch(h)):
                st, why = "failed", "no well-formed CHECK hash (output bits not checked): %r" % h
        rec = dict(head("probe", r), status=st, reason=why, sig=sig, digest=PL.digest(sig), calls=len(lines),
                   hash=h, rc=rc,
                   api=sorted({f.get("api", "") for f in lines}), machine=machine_line(text or ""),
                   hardware=hardware_line(text or ""))
        script_sig = _read(os.path.join(sdir, "probe", "%s.%d.sig" % (r["pid"], r["slot"])))
        if script_sig is not None and script_sig.strip() != sig:
            rec["script_sig_differs"] = True
        probes[(r["pid"], r["slot"])] = rec
    for (pid, j), rec in probes.items():
        b = probes.get((pid, 0))
        if not j or b is None or rec["status"] not in PL.GOOD:
            continue
        h0, h = b.get("hash"), rec.get("hash")
        if h0 and h and h != h0:
            rec["status"], rec["reason"] = "bits_changed", "output hash %s, built-in %s" % (h, h0)
            continue
        if rec["status"] == PL.UNVERIFIED and rec["sig"] and b["sig"] and \
                PL.queue_part(rec["sig"]) != PL.queue_part(b["sig"]):
            rec["status"], rec["reason"] = PL.APPLIED, "its plan lines differ from the built-in run's"
    records: List[Dict[str, Any]] = list(probes.values())
    for r in man["runs"]:
        if r["kind"] != "timed" or (r["pid"], r["slot"]) in same:
            continue
        name = run_name(sid, r["id"])
        text, rc = _read(os.path.join(sdir, "out", r["id"] + ".txt")), _rc(sdir, r["id"])
        if text is None and partial:
            continue
        fields = parse_output(text or "")
        res = fields["RESULT"].get(name)
        why = _failure(text, rc, name, fields)
        if not why and res is None:
            others = sorted(fields["RESULT"])
            why = "no RESULT line for %s%s" % (name, " (found %s)" % ", ".join(others) if others else "")
        pr = probes.get((r["pid"], r["slot"]), {})
        rec = dict(head("timed", r), repeat=r["repeat"], pos=r["pos"], rc=rc, status="failed" if why else "ok",
                   reason=why, probe_status=pr.get("status"), sig=pr.get("digest"), hash=pr.get("hash"))
        if res is not None and not why:
            for k in _FLOATS:
                try:
                    rec[k] = float(res[k])
                except (KeyError, ValueError):
                    rec[k] = None
            rec["passes"] = int(res["passes"]) if res.get("passes", "").isdigit() else None
            if not rec.get("median_us"):
                rec["status"], rec["reason"] = "failed", "RESULT without a median_us"
        records.append(rec)
    for (pid, j), twin in sorted(same.items()):
        if pid not in slots or j >= len(slots[pid]) or twin >= len(slots[pid]):
            continue
        r = {"pid": pid, "slot": j, "id": "-"}
        pr = probes.get((pid, j), {})
        records.append(dict(head("same", r), same_as=slots[pid][twin]["text"], same_slot=twin,
                            probe_status=pr.get("status"), sig=pr.get("digest")))
    return records


def mark_collected(sdir: str, n: int, partial: bool = False) -> None:
    """Closes a session whose records are in the store: it is neither collected nor run again."""
    with open(os.path.join(sdir, COLLECTED), "w", encoding="utf-8") as f:
        json.dump({"records": n, "partial": partial, "ts": utc_now()}, f)
