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
"""A campaign's workdir:

  campaign.json   settings (threads, seed, min_gain, z, match, replay, run parameters)
  problems.jsonl  the problems (tune.py problems)
  rounds/         r<NNN>.json (search rounds) and c<NNN>.json (confirmations): candidates per problem
  sessions/<id>/  run.sh, manifest.json and, once run, out/, probe/, same.txt, session.log, done;
                  collected.json once its records are in the store
  results.jsonl   the results store
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

from .problems import Problem, read_problems, write_problems
from .results import ResultsDB, utc_now

CAMPAIGN = "campaign.json"
PROBLEMS = "problems.jsonl"
RESULTS = "results.jsonl"
MANIFEST = "manifest.json"
COLLECTED = "collected.json"
DONE = "done"

DEFAULTS: Dict[str, Any] = {
    "seed": 1, "min_gain": 0.02, "z": 2.0,
    # The match of a problem's candidates and entries: its team (threads) and the API (None: any); a class
    # timed at several token counts takes an entry per tokens range (token_ranges, space.token_ranges).
    "match_threads": True, "token_ranges": True, "api": None,
    # layers: auto sizes them from the problems' weights and the team's L3 (session.cold_layers), fixed in
    # l3_bytes (--l3-mib) at the campaign's first sessions; iters and warmup: auto, per problem, from its
    # routings and layers (session.run_passes).
    "repeats": 3, "confirm_repeats": 6, "layers": "auto", "l3_bytes": None, "iters": "auto", "warmup": "auto",
    "replay": None, "env": {},
    # The OpenMP runtime and binding of every run: gomp (libgomp's OMP_PROC_BIND/OMP_PLACES), iomp (as vLLM:
    # the preload libraries, libiomp5 among them, pinned by KMP_AFFINITY) or auto (iomp when the preload
    # libraries, else vLLM's found on the host, hold libiomp5, on the host that runs a session). preload_auto:
    # the preload libraries were found rather than given (--preload), so a session's host may complete them.
    "omp": "auto", "preload": "", "preload_auto": True,
}


class Campaign:
    def __init__(self, workdir: str):
        self.workdir = os.path.abspath(workdir)
        path = os.path.join(self.workdir, CAMPAIGN)
        if not os.path.exists(path):
            raise FileNotFoundError("%s is not a campaign (no %s): run tune.py problems -w %s first"
                                    % (self.workdir, CAMPAIGN, workdir))
        with open(path, encoding="utf-8") as f:
            self.c: Dict[str, Any] = dict(DEFAULTS, **json.load(f))
        self.problems: List[Problem] = read_problems(os.path.join(self.workdir, PROBLEMS))
        self.by_id: Dict[str, Problem] = {p.pid: p for p in self.problems}
        self.db = ResultsDB(os.path.join(self.workdir, RESULTS))

    @staticmethod
    def create(workdir: str, problems: List[Problem], settings: Dict[str, Any], force: bool = False) -> "Campaign":
        """Writes the campaign's settings and problems (the problems replace any before; results stay, and
        records() leaves out those of a problem defined otherwise). A workdir with results for a problem of
        the same id but another definition is refused unless force."""
        os.makedirs(workdir, exist_ok=True)
        res, probs_path = os.path.join(workdir, RESULTS), os.path.join(workdir, PROBLEMS)
        if not force and os.path.exists(res) and os.path.getsize(res) and os.path.exists(probs_path):
            old = {p.pid: p.to_dict() for p in read_problems(probs_path)}
            changed = sorted(p.pid for p in problems if p.pid in old and old[p.pid] != p.to_dict())
            if changed:
                raise ValueError("%s has results for %d problem(s) defined otherwise (%s%s): new definitions take a "
                                 "new workdir (--force replaces them; their old results are then left out)"
                                 % (workdir, len(changed), ", ".join(changed[:3]), ", ..." if len(changed) > 3 else ""))
        doc = Campaign.settings_in(workdir)
        doc.update({k: v for k, v in settings.items() if v is not None})
        doc.setdefault("created", utc_now())
        with open(os.path.join(workdir, CAMPAIGN), "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1, sort_keys=True)
        write_problems(os.path.join(workdir, PROBLEMS), problems)
        return Campaign(workdir)

    @staticmethod
    def settings_in(workdir: str) -> Dict[str, Any]:
        """The settings of workdir's campaign, the defaults where it has none (or there is none)."""
        path = os.path.join(workdir, CAMPAIGN)
        old: Dict[str, Any] = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                old = json.load(f)
        return dict(DEFAULTS, **old)

    def save(self) -> None:
        with open(os.path.join(self.workdir, CAMPAIGN), "w", encoding="utf-8") as f:
            json.dump(self.c, f, indent=1, sort_keys=True)

    def records(self) -> List[Dict[str, Any]]:
        """The results of the campaign's problems as they are defined now: a record made for a problem of the
        same id but another definition (team, routing, group, ...) is left out."""
        now = {p.pid: p.to_dict() for p in self.problems}
        return [r for r in self.db.load() if "problem" not in r or now.get(r.get("pid")) == r["problem"]]

    def hardware(self) -> Tuple[Optional[Dict[str, Any]], List[str]]:
        """(the hardware facts the probes' library reported, the distinct fact lines when they disagree);
        cores, the process's CPU set rather than the machine, may differ (it is then left out)."""
        facts = [r["hardware"] for r in self.records() if r.get("kind") == "probe" and r.get("hardware")]
        seen = {json.dumps({k: v for k, v in f.items() if k != "cores"}, sort_keys=True) for f in facts}
        if len(seen) != 1:
            return None, sorted(seen)
        out = json.loads(next(iter(seen)))
        cores = {f.get("cores") for f in facts}
        if len(cores) == 1 and None not in cores:
            out["cores"] = cores.pop()
        return out, []

    def path(self, *parts: str) -> str:
        return os.path.join(self.workdir, *parts)

    def session_dirs(self) -> List[str]:
        root = self.path("sessions")
        if not os.path.isdir(root):
            return []
        return [os.path.join(root, d) for d in sorted(os.listdir(root))
                if os.path.exists(os.path.join(root, d, MANIFEST))]

    def pending(self) -> List[str]:
        """Sessions written whose records are not in the store yet."""
        return [d for d in self.session_dirs() if not os.path.exists(os.path.join(d, COLLECTED))]

    def rounds(self, kind: str = "r") -> List[Dict[str, Any]]:
        root = self.path("rounds")
        if not os.path.isdir(root):
            return []
        out = []
        for name in sorted(os.listdir(root)):
            if name.startswith(kind) and name.endswith(".json"):
                with open(os.path.join(root, name), encoding="utf-8") as f:
                    out.append(json.load(f))
        return out

    def next_round(self, kind: str = "r") -> int:
        return max([int(r["round"]) for r in self.rounds(kind)] + [0]) + 1

    def write_round(self, kind: str, n: int, doc: Dict[str, Any]) -> str:
        os.makedirs(self.path("rounds"), exist_ok=True)
        path = self.path("rounds", "%s%03d.json" % (kind, n))
        if os.path.exists(path):
            raise FileExistsError("%s exists" % path)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(dict(doc, round=n, kind=kind, created=utc_now()), f, indent=1, sort_keys=True)
        return path

    def replay(self, given: Optional[str]) -> str:
        """The moe_replay command line: given (and kept for later commands), else the kept one."""
        if given:
            if self.c.get("replay") != given:
                self.c["replay"] = given
                self.save()
            return given
        if not self.c.get("replay"):
            raise ValueError("no moe_replay command: give --replay PATH")
        return self.c["replay"]
