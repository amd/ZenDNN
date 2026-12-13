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
"""Shared test fixtures: problems, plan lines, temporary workdirs, the CLI and session runners."""

from __future__ import annotations

import contextlib
import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from typing import Any, Dict, List, Optional, Tuple

from grp_matmul_tuning import tune
from grp_matmul_tuning.backends import synthetic
from grp_matmul_tuning.campaign import DONE
from grp_matmul_tuning.planlog import TAG
from grp_matmul_tuning.problems import Problem

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYNTHETIC = os.path.join(PKG, "backends", "synthetic.py")
REPLAY = "%s -S %s" % (sys.executable, SYNTHETIC)
# The variables a test run of the synthetic replay sees besides the session's.
SYNTH_ENV = {k: v for k, v in os.environ.items() if not k.startswith(("ZENDNNL_", "GMT_"))}


def problem(**kw: Any) -> Problem:
    d: Dict[str, Any] = dict(model="tiny", dtype="s8", phase="decode", batch=8, tokens=8, routing="zipf:1.0", e=64,
                             h=1536, i=512, topk=6, act="silu", threads=32, routings=8)
    d.update(kw)
    return Problem(**d)


def line(prefix: bool = True, **kw: Any) -> str:
    """A plan line as the library prints it, with fields overridden by kw."""
    f: Dict[str, Any] = dict(api="routed", fmt="s8", family="s8", act="silu", phase="decode", E=64, active=20, topk=6,
                             tokens=8, rows=48, max_rows=6, threads=32, h=1536, i=512, units=128, n13=64, runs=20,
                             sweep=0, chunk13=1024, chunk2=1536, order="own", shared=1, share_chunks=4,
                             source="builtin", cfg="-")
    f.update(kw)
    body = TAG + " " + " ".join("%s=%s" % (k, v) for k, v in f.items())
    return ("[API    ][verbose][   12.345]: " + body) if prefix else body


_SESSIONS = [0]


def fake_session(pid: str, ratios: Dict[str, float], failed: Tuple[str, ...] = (), stage: str = "search",
                 spread: float = 0.002) -> List[Dict[str, Any]]:
    """Records of one session of pid: the built-in at 100 us, each text at 100 * ratio, a little spread."""
    _SESSIONS[0] += 1
    sid = "%s%d" % (stage[0], _SESSIONS[0])
    recs: List[Dict[str, Any]] = []
    for text, r in [("", 1.0)] + sorted(ratios.items()):
        recs.append({"kind": "probe", "stage": stage, "session": sid, "pid": pid, "text": text,
                     "status": "failed" if text in failed else "applied", "sig": "sig-" + text})
        for k, t in enumerate([1.0, 1.0 + spread, 1.0 - spread] if text else [1.0, 1.0 + spread / 2,
                                                                              1.0 - spread / 2, 1.0]):
            recs.append({"kind": "timed", "stage": stage, "session": sid, "pid": pid, "text": text,
                         "status": "failed" if text in failed else "ok", "median_us": 100.0 * r * t, "repeat": k})
    return recs


def read(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


def tune_cli(*argv: str) -> Tuple[int, str]:
    """tune.py's exit status and output."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = tune.main(list(argv))
    return rc, out.getvalue()


def pending_dirs(workdir: str) -> List[str]:
    root = os.path.join(workdir, "sessions")
    return [os.path.join(root, d) for d in sorted(os.listdir(root)) if not os.path.exists(os.path.join(root, d, DONE))]


def run_inprocess(workdir: str, env: Optional[Dict[str, str]] = None) -> int:
    dirs = pending_dirs(workdir)
    for d in dirs:
        synthetic.run_session(d, dict(SYNTH_ENV, **(env or {})))
    return len(dirs)


def run_bash(sdir: str, env: Optional[Dict[str, str]] = None) -> subprocess.CompletedProcess:
    """Runs a session's script on the synthetic driver, which runs anywhere: the host's NUMA nodes and taskset
    do not stop it (GMT_ALLOW_NUMA_SPAN=1 unless env says otherwise)."""
    run_env = dict(SYNTH_ENV, GMT_ALLOW_NUMA_SPAN="1")
    run_env.update(env or {})
    return subprocess.run(["bash", os.path.join(sdir, "run.sh")], env=run_env,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, timeout=600)


class TempDirCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="gmt_test_")
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def path(self, *parts: str) -> str:
        return os.path.join(self.tmp, *parts)
