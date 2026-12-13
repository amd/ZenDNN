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
"""The problem corpus: CI's MoE models, their routings and the problems of a campaign.

A problem is one moe_replay process: a model's MoE layer shape, a dtype, a
phase, a batch size, its tokens and a routing.  Decode problems take
tokens = batch; prompt problems take the profiled prompt files' tokens, or,
for a model without them, ZIPF_PROMPT_TOKENS.  Routing is a benchdnn profiled
file where one exists (bf16 and int8 folders hold the same routings), else
zipf.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, replace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from . import settings as S
from .config import Call

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INPUTS = os.path.join(REPO, "benchdnn", "input", "grp_matmul", "moe_fused")
HF_CACHE = os.environ.get("HF_HUB_CACHE") or (
    os.path.join(os.environ["HF_HOME"], "hub") if os.environ.get("HF_HOME")
    else os.path.expanduser("~/.cache/huggingface/hub"))
ZIPF_PROMPT_TOKENS = {8: 512, 16: 1024, 32: 2048}
DEFAULT_GROUP = 128


@dataclass(frozen=True)
class Model:
    key: str
    name: str
    hf: str
    e: int
    topk: int
    h: int
    i: int
    act: str
    layers: int
    # The folder of its benchdnn profiled routings, or None.
    profiled: Optional[str] = None


MODELS: Tuple[Model, ...] = (
    Model("qwen3_6", "Qwen3.6-35B-A3B", "RedHatAI/Qwen3.6-35B-A3B", 256, 8, 2048, 512, "silu", 40, "qwen3_6"),
    Model("qwen3_30b", "Qwen3-30B-A3B", "Qwen/Qwen3-30B-A3B-Instruct-2507", 128, 8, 2048, 768, "silu", 48,
          "qwen3_30b"),
    Model("mixtral", "Mixtral-8x7B", "RedHatAI/Mixtral-8x7B-Instruct-v0.1", 8, 2, 4096, 14336, "silu", 32, "mixtral"),
    Model("gpt_oss", "gpt-oss-20b", "unsloth/gpt-oss-20b-BF16", 32, 4, 2880, 2880, "swiglu_oai", 24, "gpt_oss"),
    Model("gemma4", "gemma-4-26B-A4B", "RedHatAI/gemma-4-26B-A4B-it", 128, 8, 2816, 704, "gelu", 30, "gemma4"),
    Model("granite_h_small", "granite-4.0-h-small", "ibm-granite/granite-4.0-h-small", 72, 10, 4096, 768, "silu", 40),
    Model("granite_h_tiny", "granite-4.0-h-tiny", "ibm-granite/granite-4.0-h-tiny", 64, 6, 1536, 512, "silu", 40),
    # 40 layers, the first 2 dense.
    Model("lfm2_5", "LFM2.5-24B-A2B", "LiquidAI/LFM2.5-24B-A2B", 64, 4, 2048, 1536, "silu", 38),
)
MODEL_BY_KEY = {m.key: m for m in MODELS}


@dataclass(frozen=True)
class Problem:
    model: str
    dtype: str
    phase: str
    batch: int
    tokens: int
    routing: str
    e: int
    h: int
    i: int
    topk: int
    act: str
    threads: int
    group: int = 0
    weight: float = 1.0
    # moe_replay --routings: synthetic routing draws per pass (uniform and zipf; 0: the driver's default).
    routings: int = 0

    @property
    def pid(self) -> str:
        return "%s.%s.%s.bs%d" % (self.model, self.dtype, self.phase, self.batch)

    @property
    def shape_arg(self) -> str:
        return "E=%d,H=%d,I=%d,topk=%d,act=%s" % (self.e, self.h, self.i, self.topk, self.act)

    @property
    def shape(self) -> Tuple[int, int, int, int, str]:
        return (self.e, self.h, self.i, self.topk, self.act)

    @property
    def group_key(self) -> Tuple[Any, ...]:
        """Problems of one session: one dtype, shape and team."""
        return (self.dtype,) + self.shape + (self.threads, self.group)

    @property
    def class_key(self) -> Tuple[Any, ...]:
        """Problems of one tuning entry: (dtype, phase, shape class) and team."""
        return (self.dtype, self.phase) + self.shape + (self.threads,)

    def label(self) -> str:
        return "%s (%s %s, %s tokens=%d, %s)" % (self.pid, self.dtype, self.phase, self.shape_arg, self.tokens,
                                                 self.routing.split(":")[0])

    def call(self) -> Call:
        """The layer's fields of a call of this problem (active and max_rows vary by call: 0)."""
        return Call(phase=self.phase, dtype=self.dtype, api="routed", act=self.act, e=self.e, topk=self.topk,
                    h=self.h, i=self.i, tokens=self.tokens, threads=self.threads)

    def replay_args(self) -> List[str]:
        args = ["--shape", self.shape_arg, "--dtype", self.dtype]
        if self.dtype == "s4":
            args += ["--group", str(self.group or DEFAULT_GROUP)]
        args += ["--tokens", str(self.tokens), "--routing", self.routing]
        if self.routings > 0 and not self.routing.startswith("profiled:"):
            args += ["--routings", str(self.routings)]
        return args + ["--threads", str(self.threads)]

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["id"] = self.pid
        return d

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Problem":
        fields = {k: d[k] for k in Problem.__dataclass_fields__ if k in d}
        return Problem(**fields)


def profiled_file(inputs: str, profiled: str, dtype: str, phase: str, batch: int) -> str:
    folder = "int8" if dtype in ("s8", "s4") else "bf16"
    return os.path.join(inputs, profiled, folder, "%s_moe_%s_bs%d_fused_profiled.txt" % (profiled, phase, batch))


_TOKENS = re.compile(r"^#\s*(DECODE|PROMPT)\b.*?\btokens=(\d+)")


def profiled_tokens(path: str) -> Optional[int]:
    """The tokens of a profiled file's pass, from its "# DECODE ...: tokens=8" header."""
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = _TOKENS.match(line)
            if m:
                return int(m.group(2))
    return None


_FREQ_LINE = re.compile(r"^\s*#[#\s]*freq=(\d+)")


def medoid(line: str, freq: int = 1) -> Optional[Tuple[Tuple[int, ...], int]]:
    """A profiled file's line as a medoid: (rows of each active expert, its freq, else `freq`), None for any
    other line; an M list shorter than num_ops is padded with its last value, as benchdnn and the replay
    read it."""
    body, _, comment = line.partition("#")
    fields = [t.strip() for t in body.split(",")]
    if len(fields) < 2 or not fields[0].isdigit():
        return None
    rows = tuple(int(r) for r in fields[1].split(":") if r.strip())
    if not rows:
        return None
    rows += (rows[-1],) * max(0, int(fields[0]) - len(rows))
    m = re.search(r"freq=(\d+)", comment)
    return rows, int(m.group(1)) if m else freq


def read_profiled(path: str) -> List[Tuple[Tuple[int, ...], int]]:
    """The file's medoids (medoid), a "# freq=N" comment line weighting the next one, as the replay reads it."""
    out = []
    pending = 1
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = _FREQ_LINE.match(line)
            if m:
                pending = int(m.group(1))
                continue
            med = medoid(line, pending)
            if med is not None:
                out.append(med)
                pending = 1
    return out


def range_routings(problems: Sequence[Problem], ranges: Dict[str, Tuple[int, int]],
                   folder: str) -> Tuple[List[Problem], List[str]]:
    """(problems, notes): each profiled problem whose entry takes a tokens range (space.token_ranges) reads
    only its medoids of that range's tokens (a medoid's rows over topk), from a copy of its file in folder,
    as its calls of other token counts take another range's entry (a file with none in the range is kept).
    A medoid left out takes its "# freq=N" line along; a copy is named by its content, so that a problem
    whose medoids change is defined anew."""
    out: List[Problem] = []
    notes: List[str] = []
    for p in problems:
        rng = ranges.get(p.pid)
        if not rng or not p.routing.startswith("profiled:"):
            out.append(p)
            continue
        src = p.routing.split(":", 1)[1]
        kept: List[str] = []
        freq_lines: List[str] = []
        n = left = 0
        with open(src, encoding="utf-8", errors="replace") as f:
            for line in f:
                if _FREQ_LINE.match(line):
                    freq_lines.append(line)
                    continue
                m = medoid(line)
                if m is None:
                    kept.append(line)
                    continue
                n += 1
                if rng[0] <= sum(m[0]) // p.topk <= rng[1]:
                    kept += freq_lines + [line]
                else:
                    left += 1
                freq_lines = []
        if left == n and n:
            notes.append("%s: no medoid of %s has tokens %d-%d: all kept" % (p.pid, os.path.basename(src), *rng))
        if not left or left == n:
            out.append(p)
            continue
        text = "".join(kept + freq_lines)
        os.makedirs(folder, exist_ok=True)
        dst = os.path.abspath(os.path.join(folder, "%s.%s.txt" % (
            p.pid, hashlib.sha256(text.encode("utf-8")).hexdigest()[:12])))
        with open(dst, "w", encoding="utf-8") as f:
            f.write(text)
        notes.append("%s: %d of %d medoids outside tokens %d-%d left out (%s)" % (p.pid, left, n, *rng, dst))
        out.append(replace(p, routing="profiled:" + dst))
    return out, notes


def build_problems(models: Sequence[Model], dtypes: Sequence[str], phases: Sequence[str], batches: Sequence[int],
                   threads: int, inputs: str = INPUTS, zipf: str = "1.0", group: int = DEFAULT_GROUP,
                   routings: int = 8) -> Tuple[List[Problem], List[str]]:
    """(problems, notes on what was skipped or fell back)."""
    out: List[Problem] = []
    notes: List[str] = []
    for m in models:
        for dtype in dtypes:
            if dtype not in S.DTYPES:
                raise ValueError("unknown dtype %r" % dtype)
            if dtype == "s4" and (m.h % group or m.i % group):
                notes.append("%s s4: hidden %d or intermediate %d is not a multiple of group %d; skipped"
                             % (m.key, m.h, m.i, group))
                continue
            for phase in phases:
                for batch in batches:
                    path = profiled_file(inputs, m.profiled, dtype, phase, batch) if m.profiled else ""
                    if path and os.path.exists(path):
                        routing = "profiled:" + os.path.abspath(path)
                        tokens = profiled_tokens(path) or batch
                    else:
                        if m.profiled:
                            notes.append("%s %s bs%d: no profiled file (%s); zipf:%s" % (m.key, phase, batch, path,
                                                                                         zipf))
                        routing = "zipf:%s" % zipf
                        tokens = batch if phase == S.DECODE else ZIPF_PROMPT_TOKENS.get(batch, 64 * batch)
                    out.append(Problem(model=m.key, dtype=dtype, phase=phase, batch=batch, tokens=tokens,
                                       routing=routing, e=m.e, h=m.h, i=m.i, topk=m.topk, act=m.act,
                                       threads=threads, group=group if dtype == "s4" else 0,
                                       routings=0 if routing.startswith("profiled:") else routings))
    seen = set()
    for p in out:
        if p.pid in seen:
            raise ValueError("problem %s twice" % p.pid)
        seen.add(p.pid)
    return out, notes


def write_problems(path: str, problems: Iterable[Problem]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for p in problems:
            f.write(json.dumps(p.to_dict(), sort_keys=True) + "\n")


def read_problems(path: str) -> List[Problem]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(Problem.from_dict(json.loads(line)))
    return out


def hf_shape(cache: str, hf: str) -> Optional[Dict[str, Any]]:
    """The MoE shape a model's config.json in an HF cache gives (its text_config when nested), or None."""
    paths = sorted(glob.glob(os.path.join(cache, "models--" + hf.replace("/", "--"), "snapshots", "*",
                                          "config.json")))
    if not paths:
        return None
    with open(paths[-1], encoding="utf-8") as f:
        doc = json.load(f)
    cfg = doc.get("text_config") or doc

    def first(*keys: str) -> Any:
        return next((cfg[k] for k in keys if k in cfg), None)

    act = first("hidden_act", "hidden_activation") or "silu"
    act = "gelu" if str(act).startswith("gelu") else str(act)
    if cfg.get("model_type", doc.get("model_type")) == "gpt_oss":
        act = "swiglu_oai"
    return {"e": first("num_experts", "num_local_experts", "n_routed_experts"),
            "topk": first("num_experts_per_tok", "top_k", "top_k_experts", "moe_topk"),
            "h": first("hidden_size"), "i": first("moe_intermediate_size", "intermediate_size"), "act": act}


def verify_models(models: Sequence[Model], cache: str = HF_CACHE) -> List[str]:
    """Differences between the table and the HF cache's configs (a model absent from the cache is named)."""
    out = []
    for m in models:
        got = hf_shape(cache, m.hf)
        if got is None:
            out.append("%s: %s not in %s" % (m.key, m.hf, cache))
            continue
        for k in ("e", "topk", "h", "i", "act"):
            if got[k] != getattr(m, k):
                out.append("%s: %s=%r in config.json, %r in the table" % (m.key, k, got[k], getattr(m, k)))
    return out
