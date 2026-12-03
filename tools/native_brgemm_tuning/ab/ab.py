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
"""A/B gate of the native BRGEMM: two builds against each other.

ab_corpus (ab_corpus.cpp, one binary per build from build.sh) runs a fixed corpus on the library it
holds.  This script runs the binaries of two builds and compares them:

  run   the calls (the bytes of dst after each call and of the weight buffer, the
        [MATMUL.NATIVE_BRGEMM] plan lines and the other log lines of each case), the layouts (packed
        and unpacked bytes) and the layout rule's verdicts; exit status 1 when anything differs, 2
        when a mode compares nothing (no mode, or an A run without a case or record).
  size  the library's code: the text of the static archive and of its matmul_native objects, and
        the kernel functions (the names only in A and only in B); exit status 1 when the archive
        text moves by more than --budget percent, or with --same-kernels when the kernel functions
        differ, 2 when a build tree lacks an object of its archive or its kernel objects define no
        function.
  pack  the prepack time of the layouts and the unpack time of the bf16 and f16 layouts, the two
        binaries in turn: per case the median over the rounds and the B / A ratio, and the geomean
        of the packs and of the unpacks; exit status 2 when a round of A or B times other cases
        than the first round of A, or none.
  objects
        the archive's objects under matmul_native and group_matmul, by their bytes; of an object
        that differs, its functions by symbol (demangled where printed) and their loops (the
        ranges of backward branches), each the same, the same up to register names or not, with
        what each relocation reaches (a symbol and offset; data by its bytes and what the
        relocations in them reach, a string by its text) and the section each function is in; the
        instruction counts, whether the functions keep their order, and the non-code sections that
        differ (bytes, or what their relocations reach) with their data symbols that differ.
        Register names: a name without a digit (the stack and instruction pointers among them) is
        never renamed, the views of a numbered register are renamed together, and code that
        transfers control to other code or returns is compared as it is.
        Exit status 1 when an object differs, or is in one build only, that --list does not
        name, 2 when a build tree lacks an object of its archive, or --parts names no directory
        or one of no archive object in either build.

Usage:
  ab.py run <binary-a> <binary-b> [--out DIR] [--modes calls,layout,rules] [--threads N]
            [--filter TEXT] [--show N]
  ab.py size <build-a> <build-b> [--budget PCT] [--same-kernels]
  ab.py pack <binary-a> <binary-b> [--rounds N] [--reps N] [--threads N] [--filter TEXT]
  ab.py objects <build-a> <build-b> [--list PATH[,PATH...]] [--parts matmul_native,group_matmul]
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import math
import os
import re
import struct
import subprocess
import sys
from collections import Counter
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

MODES = ("calls", "layout", "rules")
# A log line's [module][level], then its [time].
LOG_PREFIX_RE = re.compile(r"^(\[[^\]]*\]\[[^\]]*\])\[[^\]]*\]:")
POINTER_RE = re.compile(r"0x[0-9a-fA-F]+")
PLAN_TAG = "[MATMUL.NATIVE_BRGEMM] "
RECORD_KINDS = {"layout": ("LAYOUT", "UNPACK"), "rules": ("RULE",)}
NATIVE_DIR = os.sep + "matmul_native" + os.sep
KERNEL_DIR = os.sep + os.path.join("matmul_native", "brgemm", "kernel") + os.sep
OBJECT_PARTS = ("matmul_native", "group_matmul")


def corpus_env(binary: str, threads: int) -> Dict[str, str]:
    """The environment of a corpus run: the caller's without its ZENDNNL_* settings, the native BRGEMM
    selected for the process (weight cache mode 2 then rewrites weights in place), verbose log lines
    and a fixed thread count."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("ZENDNNL_")}
    algo_file = binary + ".native_algo_id"
    algo = "3"
    if os.path.isfile(algo_file):
        with open(algo_file, encoding="utf-8") as f:
            candidate = f.read().strip()
        if candidate in {"3", "10"}:
            algo = candidate
    env.update({"ZENDNNL_MATMUL_ALGO": algo, "ZENDNNL_API_LOG_LEVEL": "4", "OMP_NUM_THREADS": str(threads)})
    return env


def corpus_links_aocl_dlp(binary: str) -> Optional[bool]:
    """Whether the build of a corpus binary links AOCL-DLP (build.sh's <binary>.aocl_dlp); None for a binary
    built without that record."""
    path = binary + ".aocl_dlp"
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return f.read().strip() == "1"


def run_corpus(binary: str, mode: str, threads: int, extra: Sequence[str] = ()) -> str:
    """The output of one corpus run; raises when the run fails or stops early."""
    proc = subprocess.run([binary, mode, *extra], env=corpus_env(binary, threads), stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, universal_newlines=True)
    if proc.returncode != 0 or (mode in MODES and f"SUMMARY {mode} " not in proc.stdout):
        tail = "\n".join(proc.stdout.splitlines()[-5:])
        raise RuntimeError(f"{binary} {mode}: exit status {proc.returncode}\n{tail}")
    return proc.stdout


def log_body(line: str) -> Tuple[str, str]:
    """A log line as its [module][level] and its text, the time dropped and the pointers masked."""
    m = LOG_PREFIX_RE.match(line)
    head, text = (m.group(1), line[m.end():]) if m else ("", line)
    return head, POINTER_RE.sub("0x?", text)


def parse_calls(text: str) -> Dict[str, Dict[str, object]]:
    """The cases of a calls run, in order: per case its CASE fields (st, out, again, wei), its plan lines
    and its other log lines (each with its module and level)."""
    cases: Dict[str, Dict[str, object]] = {}
    plan: List[str] = []
    log: List[str] = []
    open_case = False
    for line in text.splitlines():
        if line.startswith("BEGIN "):
            plan, log, open_case = [], [], True
        elif line.startswith("CASE "):
            parts = line.split()
            fields = dict(p.split("=", 1) for p in parts[2:])
            cases[parts[1]] = {"fields": fields, "plan": plan, "log": log}
            plan, log, open_case = [], [], False
        elif open_case:
            head, body = log_body(line)
            (plan if body.startswith(PLAN_TAG) else log).append(head + body)
    return cases


def parse_records(text: str, kinds: Sequence[str]) -> Dict[Tuple[str, str], str]:
    """The records of a layout or rules run, in order: per (kind, case) the rest of its line."""
    records: Dict[Tuple[str, str], str] = {}
    for line in text.splitlines():
        kind, _, rest = line.partition(" ")
        if kind in kinds:
            name, _, fields = rest.partition(" ")
            records[(kind, name)] = fields
    return records


def token_diff(x: str, y: str) -> str:
    """Two lines of the same fields as their differing fields, else whole."""
    tx, ty = x.split(" "), y.split(" ")
    if len(tx) != len(ty):
        return f"{x} -> {y}"
    return ", ".join(f"{p} -> {q}" for p, q in zip(tx, ty) if p != q)


def line_diff(what: str, a: Sequence[str], b: Sequence[str]) -> List[str]:
    """The first difference between two lists of log lines."""
    if list(a) == list(b):
        return []
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return [f"{what} line {i + 1}: {token_diff(x, y)}"]
    return [f"{what} lines {len(a)} -> {len(b)}"]


def keys_in_order(a: Dict, b: Dict) -> List:
    return list(a) + [k for k in b if k not in a]


def diff_calls(a: Dict[str, Dict[str, object]], b: Dict[str, Dict[str, object]]) -> List[str]:
    """One line per case whose fields, plan lines or log lines differ, or that one run lacks."""
    out = []
    for name in keys_in_order(a, b):
        if name not in b or name not in a:
            out.append(f"{name}: only in {'A' if name in a else 'B'}")
            continue
        ca, cb = a[name], b[name]
        fa, fb = ca["fields"], cb["fields"]
        notes = [f"{k} {fa.get(k)} -> {fb.get(k)}" for k in keys_in_order(fa, fb) if fa.get(k) != fb.get(k)]
        notes += line_diff("plan", ca["plan"], cb["plan"])
        notes += line_diff("log", ca["log"], cb["log"])
        if notes:
            out.append(f"{name}: " + "; ".join(notes))
    return out


def diff_records(a: Dict[Tuple[str, str], str], b: Dict[Tuple[str, str], str]) -> List[str]:
    """One line per record that differs or that one run lacks."""
    out = []
    for key in keys_in_order(a, b):
        kind, name = key
        if key not in b or key not in a:
            out.append(f"{kind} {name}: only in {'A' if key in a else 'B'}")
        elif a[key] != b[key]:
            out.append(f"{kind} {name}: {a[key]} -> {b[key]}")
    return out


def summarize_calls(cases: Dict[str, Dict[str, object]]) -> str:
    served = sum(1 for c in cases.values() if c["fields"].get("st") == "1")
    plans = sum(len(c["plan"]) for c in cases.values())
    return f"{len(cases)} cases, {served} served, {plans} plan lines"


def summarize_records(records: Dict[Tuple[str, str], str]) -> str:
    counts: Dict[str, int] = {}
    for kind, _ in records:
        counts[kind] = counts.get(kind, 0) + 1
    served = sum(1 for (kind, _), f in records.items() if kind == "RULE" and " st=1 " in f" {f} ")
    text = ", ".join(f"{n} {kind.lower()}" for kind, n in counts.items())
    return text + (f" ({served} served)" if "RULE" in counts else "")


def compare_mode(mode: str, text_a: str, text_b: str) -> Tuple[str, List[str], int]:
    """What the A run of a mode holds (a summary and the number of its cases or records), and the
    differences of the B run from it."""
    if mode == "calls":
        a, b = parse_calls(text_a), parse_calls(text_b)
        return summarize_calls(a), diff_calls(a, b), len(a)
    ra, rb = parse_records(text_a, RECORD_KINDS[mode]), parse_records(text_b, RECORD_KINDS[mode])
    return summarize_records(ra), diff_records(ra, rb), len(ra)


def cmd_run(args: argparse.Namespace) -> int:
    modes = [m for m in args.modes.split(",") if m]
    unknown = [m for m in modes if m not in MODES]
    if unknown or not modes:
        what = f"unknown mode {unknown[0]}" if unknown else "no mode"
        print(f"{what} (modes: {', '.join(MODES)})", file=sys.stderr)
        return 2
    extra = ["--filter", args.filter] if args.filter else []
    failed = empty = False
    for mode in modes:
        texts = []
        for label, binary in (("a", args.binary_a), ("b", args.binary_b)):
            text = run_corpus(binary, mode, args.threads, extra)
            if args.out:
                os.makedirs(args.out, exist_ok=True)
                with open(os.path.join(args.out, f"{label}.{mode}.txt"), "w") as f:
                    f.write(text)
            texts.append(text)
        summary, diffs, held = compare_mode(mode, texts[0], texts[1])
        if not held:
            print(f"{mode}: the A run holds no case{' for this filter' if args.filter else ''}: "
                  "nothing compared")
            empty = True
            continue
        verdict = "identical" if not diffs else f"{len(diffs)} differ"
        print(f"{mode}: {summary}: {verdict}")
        for d in diffs[:args.show]:
            print(f"  {d}")
        if len(diffs) > args.show:
            print(f"  ... {len(diffs) - args.show} more")
        failed = failed or bool(diffs)
    return 2 if empty else 1 if failed else 0


def parse_size_totals(text: str) -> Tuple[int, int, int]:
    """text, data and bss of the (TOTALS) line of size -t output (Berkeley format)."""
    for line in text.splitlines():
        if line.rstrip().endswith("(TOTALS)"):
            text_bytes, data, bss = (int(v) for v in line.split()[:3])
            return text_bytes, data, bss
    raise RuntimeError("no (TOTALS) line in the output of size")


def size_totals(paths: Sequence[str]) -> Tuple[int, int, int]:
    """text, data and bss of the objects or archives at paths."""
    totals = [0, 0, 0]
    for i in range(0, len(paths), 256):
        out = subprocess.run(["size", "-t", *paths[i:i + 256]], stdout=subprocess.PIPE, check=True,
                             universal_newlines=True).stdout
        for j, v in enumerate(parse_size_totals(out)):
            totals[j] += v
    return totals[0], totals[1], totals[2]


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def archive_members(archive: str) -> Counter:
    """The members of a static archive (GNU ar format) as (name, size, digest of the bytes) with their
    counts."""
    members: Counter = Counter()
    with open(archive, "rb") as f:
        if f.read(8) != b"!<arch>\n":
            raise RuntimeError(f"{archive} is not an ar archive")
        long_names = b""
        while True:
            header = f.read(60)
            if not header:
                break
            if len(header) != 60 or header[58:] != b"`\n":
                raise RuntimeError(f"{archive}: bad member header at byte {f.tell() - len(header)}")
            name, size = header[:16].decode().rstrip(), int(header[48:58])
            data = f.read(size + size % 2)[:size]
            if name in ("/", "/SYM64/"):
                continue
            if name == "//":
                long_names = data
                continue
            if name.startswith("/"):
                start = int(name[1:])
                name = long_names[start:long_names.index(b"/\n", start)].decode()
            members[(name.rstrip("/"), size, digest(data))] += 1
    return members


def objects_under(build: str, part: str) -> List[str]:
    """The objects of the zendnnl archive in a build tree whose path holds part: those of the archive
    target that the archive holds, by name, size and bytes (not the shared library's copies of a
    --shared build, nor the objects of sources removed or moved since).  Raises when the tree lacks
    an object of the archive, or when copies of one in and out of part leave its place open."""
    src = os.path.join(build, "zendnnl", "src")
    archive = os.path.join(src, "libzendnnl_archive.a")
    members = archive_members(archive)
    sizes = {(name, size) for name, size, _ in members}
    root = os.path.join(src, "CMakeFiles", "zendnnl_archive.dir")
    paths: Dict[Tuple[str, int, str], List[str]] = {}
    for dirpath, dirnames, files in os.walk(root):
        dirnames.sort()
        for f in sorted(files):
            path = os.path.join(dirpath, f)
            size = os.path.getsize(path)
            if not f.endswith(".o") or (f, size) not in sizes:
                continue
            with open(path, "rb") as obj:
                paths.setdefault((f, size, digest(obj.read())), []).append(path)
    found = []
    for key, count in members.items():
        held = paths.get(key, [])
        if len(held) < count:
            raise RuntimeError(f"{archive} holds {key[0]} ({key[1]} bytes), which no object under {root} "
                               "matches: rebuild the tree")
        inside = [p for p in held if part in os.sep + os.path.relpath(p, root)]
        if len(held) > count and 0 < len(inside) < len(held):
            raise RuntimeError(f"{key[0]} of {archive}: objects in and out of {part} hold its bytes "
                               f"({', '.join(held)}): remove the stale ones")
        found += inside[:count]
    return sorted(found)


def text_symbols(objects: Sequence[str]) -> Set[str]:
    """The distinct functions the objects define (nm: text symbols, weak ones included)."""
    names = set()
    for i in range(0, len(objects), 256):
        out = subprocess.run(["nm", "--defined-only", *objects[i:i + 256]], stdout=subprocess.PIPE,
                             check=True, universal_newlines=True).stdout
        for line in out.splitlines():
            parts = line.split()
            if len(parts) == 3 and parts[1] in ("T", "t", "W", "w"):
                names.add(parts[2])
    return names


def size_report(build: str) -> Dict[str, object]:
    """The text of the archive and of its matmul_native objects, and the kernel functions; raises when
    the kernel objects define none."""
    archive = os.path.join(build, "zendnnl", "src", "libzendnnl_archive.a")
    if not os.path.isfile(archive):
        raise RuntimeError(f"no {archive}: build zendnnl first")
    kernels = text_symbols(objects_under(build, KERNEL_DIR))
    if not kernels:
        raise RuntimeError(f"no kernel function in the objects of {archive} under {KERNEL_DIR}")
    return {"library text": size_totals([archive])[0],
            "matmul_native text": size_totals(objects_under(build, NATIVE_DIR))[0],
            "kernel symbols": kernels}


def percent(a: int, b: int) -> float:
    return 100.0 * (b - a) / a if a else 0.0


def cmd_size(args: argparse.Namespace) -> int:
    a, b = size_report(args.build_a), size_report(args.build_b)
    print(f"{'size':20} {'A':>12} {'B':>12} {'delta':>10}")
    for key in ("library text", "matmul_native text"):
        delta = b[key] - a[key]
        print(f"{key:20} {a[key]:12d} {b[key]:12d} {delta:+10d} ({percent(a[key], b[key]):+.3f}%)")
    ka, kb = a["kernel symbols"], b["kernel symbols"]
    print(f"{'kernel symbols':20} {len(ka):12d} {len(kb):12d} {len(kb) - len(ka):+10d}")
    for label, names in (("only in A", ka - kb), ("only in B", kb - ka)):
        for name in sorted(names):
            print(f"  {label}: {name}")
    status = 0
    moved = abs(percent(a["library text"], b["library text"]))
    if args.budget is not None and moved > args.budget:
        print(f"library text moved {moved:.3f}%, above the budget of {args.budget}%")
        status = 1
    if args.same_kernels and ka != kb:
        print(f"kernel symbols differ: {len(ka - kb)} only in A, {len(kb - ka)} only in B")
        status = 1
    return status


PACK_RE = re.compile(r"^(?P<kind>PACK|UNPACK) (?P<name>\S+) median_ms=(?P<median>[\d.eE+-]+) "
                     r"min_ms=(?P<min>[\d.eE+-]+)")


def parse_pack(text: str) -> Dict[str, float]:
    """Per pack and unpack of a layout case in a pack run ("pack <case>", "unpack <case>"), its median
    time in ms."""
    return {f"{m['kind'].lower()} {m['name']}": float(m["median"])
            for m in map(PACK_RE.match, text.splitlines()) if m}


def median(values: Sequence[float]) -> float:
    v = sorted(values)
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def cmd_pack(args: argparse.Namespace) -> int:
    if args.rounds < 1:
        print("--rounds must be at least 1", file=sys.stderr)
        return 2
    extra = ["--reps", str(args.reps)] + (["--filter", args.filter] if args.filter else [])
    runs: Dict[str, List[Dict[str, float]]] = {"a": [], "b": []}
    for _ in range(args.rounds):
        for label, binary in (("a", args.binary_a), ("b", args.binary_b)):
            runs[label].append(parse_pack(run_corpus(binary, "pack", args.threads, extra)))
    cases = set(runs["a"][0])
    if not cases:
        print(f"pack: the A run holds no case{' for this filter' if args.filter else ''}: nothing timed")
        return 2
    for label, rounds in runs.items():
        for i, times in enumerate(rounds):
            if set(times) != cases:
                odd = sorted(cases ^ set(times))
                print(f"pack: round {i + 1} of {label.upper()} times other cases than round 1 of A "
                      f"({len(times)} against {len(cases)}, {odd[0]} in one of them only)")
                return 2
    print(f"{'case':40} {'A ms':>10} {'B ms':>10} {'B/A':>7}")
    ratios: Dict[str, List[float]] = {}
    for name in runs["a"][0]:
        ta = median([r[name] for r in runs["a"]])
        tb = median([r[name] for r in runs["b"]])
        ratios.setdefault(name.split()[0], []).append(tb / ta)
        print(f"{name:40} {ta:10.3f} {tb:10.3f} {tb / ta:7.3f}")
    for kind, r in ratios.items():
        print(f"{kind}: geomean B/A {math.exp(sum(map(math.log, r)) / len(r)):.3f} over {len(r)} cases")
    return 0


Insn = Tuple[int, str, Optional[int]]
# objdump -d -r of a relocatable object: a section's header, a function's first line, an instruction, a
# relocation (its offset, type and target), a branch target and an operand that names a register.
SECTION_RE = re.compile(r"^Disassembly of section (\S+):$")
FUNC_RE = re.compile(r"^([0-9a-f]+) <(.*)>:$")
INSN_RE = re.compile(r"^\s+([0-9a-f]+):\s+(.*)$")
RELOC_RE = re.compile(r"^\s+([0-9a-f]+): (R_\S+)\s+(.*)$")
TARGET_RE = re.compile(r"\b([0-9a-f]+) <([^>]*)>$")
REGISTER_RE = re.compile(r"%(\w+)")
ADDEND_RE = re.compile(r"^(.*?)([+-]0x[0-9a-f]+)?$")
# An operand that transfers control through a register or memory (an indirect branch or call).
INDIRECT_RE = re.compile(r"(^|[\s,])\*")
# The characters of an operand: an instruction with none has implicit operands only (a return among them).
OPERAND_CHARS = set("%$(<*0123456789")
ELF_SECTION_FLAG_EXEC = 0x4
ELF_SECTION_FLAG_STRINGS = 0x20
ELF_SKIPPED_TYPES = {0, 2, 3, 4, 9, 17}  # null, symbols, strings, relocations of both kinds, groups


class ElfObject:
    """The sections, symbols and relocations of a relocatable ELF object (64-bit, little endian), to resolve what
    a relocation reaches and to compare the non-code sections."""

    def __init__(self, path: str):
        with open(path, "rb") as f:
            data = f.read()
        if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
            raise RuntimeError(f"{path} is no 64-bit little-endian ELF object")
        shoff, = struct.unpack_from("<Q", data, 0x28)
        shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
        heads = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize) for i in range(shnum)]
        names = data[heads[shstrndx][4]:heads[shstrndx][4] + heads[shstrndx][5]]
        self.sections = []
        for name, kind, flags, _, offset, size, link, info, _, entsize in heads:
            self.sections.append({"name": names[name:names.index(b"\0", name)].decode(), "type": kind,
                                  "flags": flags, "size": size, "link": link, "info": info, "entsize": entsize,
                                  "data": b"" if kind == 8 else data[offset:offset + size]})
        self.symbols = []
        for sec in self.sections:
            if sec["type"] != 2:
                continue
            strings = self.sections[sec["link"]]["data"]
            for i in range(0, len(sec["data"]), 24):
                name, info, _, shndx, value, size = struct.unpack_from("<IBBHQQ", sec["data"], i)
                self.symbols.append({"name": strings[name:strings.index(b"\0", name)].decode(),
                                     "type": info & 0xF, "shndx": shndx, "value": value, "size": size})
        self.relocs: Dict[int, List[Tuple[int, int, int]]] = {}
        for sec in self.sections:
            if sec["type"] == 4:
                self.relocs[sec["info"]] = sorted(struct.unpack_from("<QQq", sec["data"], i)
                                                  for i in range(0, len(sec["data"]), 24))
        self.named: Dict[str, List[dict]] = {}
        self.defined: Dict[int, List[dict]] = {}
        for sym in self.symbols:
            if sym["name"] and sym["type"] != 3 and 0 < sym["shndx"] < len(self.sections):
                self.named.setdefault(sym["name"], []).append(sym)
                self.defined.setdefault(sym["shndx"], []).append(sym)
        self.section_ids: Dict[str, List[int]] = {}
        for i, sec in enumerate(self.sections):
            self.section_ids.setdefault(sec["name"], []).append(i)
        self.digests: Dict[int, str] = {}

    def symbol_name(self, index: int) -> str:
        sym = self.symbols[index] if index < len(self.symbols) else None
        if sym is None:
            return "?"
        if sym["type"] == 3 and sym["shndx"] < len(self.sections):
            return self.sections[sym["shndx"]]["name"]
        return sym["name"]

    def entry(self, sym: dict) -> bytes:
        """The bytes a symbol marks: its size, or for a label of none up to the next symbol of its section (to
        the end of the string for a string section)."""
        sec = self.sections[sym["shndx"]]
        start = sym["value"]
        if sym["size"]:
            end = start + sym["size"]
        elif sec["flags"] & ELF_SECTION_FLAG_STRINGS:
            end = sec["data"].find(b"\0", start) + 1 or sec["size"]
        else:
            later = [s["value"] for s in self.symbols if s["shndx"] == sym["shndx"] and s["value"] > start]
            end = min(later, default=sec["size"])
        return sec["data"][start:end] if sec["type"] != 8 else b"\0" * (end - start)

    def resolve(self, target: str, span: int) -> str:
        """What a relocation's target (symbol and addend, as objdump writes it) reaches, the same text for the same
        reach in another build: a defined symbol with its offset and the digest of what it holds (bytes_of: data
        only, the functions compare code); a local label by the digest of what it marks (its number dropped); a
        section symbol of strings by the texts at the addend plus each length up to span (the bytes from the
        relocation to the end of its instruction, which a reach relative to the instruction adds), another section
        symbol by the defined symbol whose bytes hold the addend plus span, or failing that the addend plus less of
        it, else by the digest of what the whole section holds; an undefined symbol by its name and offset."""
        name, addend = ADDEND_RE.match(target.strip()).groups()
        addend = addend or ""
        value = int(addend, 16) if addend else 0
        syms = self.named.get(name)
        if syms and len(syms) == 1:
            sym = syms[0]
            label = re.sub(r"\.L(C)?\d+$", r".L\1", name) if name.startswith(".L") else name
            return f"{label}{addend}{self.bytes_of(sym)}"
        if name in self.section_ids and len(self.section_ids[name]) == 1:
            shndx = self.section_ids[name][0]
            texts = [self.string_at(shndx, value + d) for d in range(span, -1, -1)]
            if all(texts):
                return ",".join(texts)
            for d in range(span, -1, -1):
                sym = self.covering(shndx, value + d)
                if sym is not None:
                    label = re.sub(r"\.L(C)?\d+$", r".L\1", sym["name"])
                    off = value - sym["value"]
                    return f"{name}:{label}{off:+#x}{self.bytes_of(sym)}"
            sec = self.sections[shndx]
            whole = "" if sec["flags"] & ELF_SECTION_FLAG_EXEC else "=" + self.held(shndx, 0, sec["data"])[:16]
            return f"{name}{addend}{whole}"
        return f"{name}{addend}"

    def bytes_of(self, sym: dict) -> str:
        """The digest of what a symbol of data holds (held), as resolve appends it; none for code, which the
        functions compare."""
        if self.sections[sym["shndx"]]["flags"] & ELF_SECTION_FLAG_EXEC:
            return ""
        if id(sym) not in self.digests:
            self.digests[id(sym)] = self.held(sym["shndx"], sym["value"], self.entry(sym))
        return "=" + self.digests[id(sym)][:16]

    def held(self, shndx: int, start: int, data: bytes) -> str:
        """The digest of the bytes data at offset start of section shndx and of the relocations in them, each by
        its offset from start, its type and what it reaches (reach): a table of pointers holds no other bytes."""
        relocs = self.relocs.get(shndx, [])
        first, end = bisect.bisect_left(relocs, (start,)), bisect.bisect_left(relocs, (start + len(data),))
        held = [digest(data)] + [f"{off - start:x} {info & 0xFFFFFFFF} {self.reach(info >> 32, a)}"
                                 for off, info, a in relocs[first:end]]
        return digest("\n".join(held).encode())

    def reach(self, index: int, addend: int) -> str:
        """What a relocation in data reaches, without what further data holds: a string by its text, a function
        or other symbol by its name and offset (a section symbol by the defined symbol whose bytes hold the
        addend, else by the section's name and the addend)."""
        if index >= len(self.symbols):
            return "?"
        sym = self.symbols[index]
        shndx = sym["shndx"]
        if 0 < shndx < len(self.sections):
            text = self.string_at(shndx, sym["value"] + addend)
            if text:
                return text
            if sym["type"] == 3:
                hold = self.covering(shndx, addend)
                if hold is None:
                    return f"{self.sections[shndx]['name']}{addend:+#x}"
                sym, addend = hold, addend - hold["value"]
        label = re.sub(r"\.L(C)?\d+$", r".L\1", sym["name"])
        return f"{label}{addend:+#x}"

    def covering(self, shndx: int, at: int) -> Optional[dict]:
        """The first defined symbol of section shndx whose bytes hold offset at, or None."""
        for sym in self.defined.get(shndx, ()):
            if sym["value"] <= at < sym["value"] + (sym["size"] or len(self.entry(sym))):
                return sym
        return None

    def string_at(self, shndx: int, at: int) -> str:
        """The text at offset at of a section of strings, up to its terminator, by the section's name and the
        digest of the text; "" in another section or outside it."""
        sec = self.sections[shndx]
        data = sec["data"]
        if not sec["flags"] & ELF_SECTION_FLAG_STRINGS or not 0 <= at < len(data):
            return ""
        unit = b"\0" * max(sec["entsize"], 1)
        end = data.find(unit, at)
        while end >= 0 and (end - at) % len(unit):
            end = data.find(unit, end + 1)
        return f'{sec["name"]}:"{digest(data[at:] if end < 0 else data[at:end + len(unit)])[:16]}"'

    def data_sections(self) -> Dict[Tuple[str, int], Tuple[str, Tuple[str, ...], Dict[str, str]]]:
        """The sections that hold no code, by name and occurrence: the digest of their bytes (their size for
        those without), their relocations, each its offset, type and the target it reaches, and their data
        symbols other than local labels, each by name with the digest of what it holds (bytes_of)."""
        out: Dict[Tuple[str, int], Tuple[str, Tuple[str, ...], Dict[str, str]]] = {}
        seen: Counter = Counter()
        for i, sec in enumerate(self.sections):
            if sec["type"] in ELF_SKIPPED_TYPES or sec["flags"] & ELF_SECTION_FLAG_EXEC:
                continue
            key = (sec["name"], seen[sec["name"]])
            seen[sec["name"]] += 1
            relocs = tuple(f"{off:x} {info & 0xFFFFFFFF} "
                           f"{self.resolve(self.symbol_name(info >> 32) + (f'{a:+#x}' if a else ''), 0)}"
                           for off, info, a in self.relocs.get(i, ()))
            body = digest(sec["data"]) if sec["type"] != 8 else f"{sec['size']} bytes"
            symbols: Dict[str, str] = {}
            names: Counter = Counter()
            for sym in self.defined.get(i, ()):
                if not sym["name"].startswith(".L"):
                    names[sym["name"]] += 1
                    n = names[sym["name"]]
                    symbols[sym["name"] + (f" #{n}" if n > 1 else "")] = self.bytes_of(sym)
            out[key] = (body, relocs, symbols)
        return out


def object_map(build: str, part: str) -> Dict[str, str]:
    """The archive's objects under the directory part (objects_under), by their path under the
    archive target."""
    root = os.path.join(build, "zendnnl", "src", "CMakeFiles", "zendnnl_archive.dir")
    return {os.path.relpath(p, root): p for p in objects_under(build, os.sep + part + os.sep)}


Function = Tuple[str, str, List[Insn]]


def parse_disassembly(text: str, resolve: Optional[Callable[[str, int], str]] = None) -> List[Function]:
    """The functions of objdump -d -r output, in its order: each its name (as the symbol table holds it), its
    section and its instructions, an instruction as (offset from the function start, its text without address,
    the offset its branch goes to inside the function or None).  A relocation folds its type and what it
    reaches (resolve(target, bytes from it to the end of its instruction); by default the target with the
    numbers of local labels dropped) into the instruction it is in; a branch through a relocation, or to
    another function, names it as <@target> (a branch to another function by the symbol and offset objdump
    gives, its address dropped); the numbers of local labels are dropped: the text of the same code at other
    addresses is the same."""
    funcs: List[Function] = []
    name, start, section = None, 0, ""
    lines = text.splitlines()
    for at, line in enumerate(lines):
        m = SECTION_RE.match(line)
        if m:
            section = m.group(1)
            name = None
            continue
        m = FUNC_RE.match(line)
        if m:
            name, start = m.group(2), int(m.group(1), 16)
            funcs.append((name, section, []))
            continue
        if name is None:
            continue
        insns = funcs[-1][2]
        r = RELOC_RE.match(line)
        if r:
            if insns:
                off, ins, tgt = insns[-1]
                nxt = next((INSN_RE.match(x) for x in lines[at + 1:] if INSN_RE.match(x) or FUNC_RE.match(x)
                            or SECTION_RE.match(x)), None)
                end = int(nxt.group(1), 16) - start if nxt else int(r.group(1), 16) - start + 4
                span = max(0, end - (int(r.group(1), 16) - start))
                reach = resolve(r.group(3), span) if resolve else re.sub(r"\.L(C)?\d+", r".L\1", r.group(3).strip())
                if ins.endswith(">"):
                    ins, tgt = re.sub(r"<[^<>]*>$", "<@%s>" % reach, ins), None
                insns[-1] = (off, ins + " ->" + r.group(2) + ":" + reach, tgt)
            continue
        i = INSN_RE.match(line)
        if not i:
            continue
        off = int(i.group(1), 16) - start
        ins = re.sub(r"\s+#.*$", "", i.group(2).strip())
        tgt = None
        t = TARGET_RE.search(ins)
        if t:
            label = t.group(2)
            if label == name or label.startswith(name + "+0x"):
                tgt = int(t.group(1), 16) - start
                ins = ins[:t.start()] + "<+0x%x>" % tgt
            else:
                ins = ins[:t.start()] + "<@%s>" % label
        insns.append((off, re.sub(r"\s+", " ", re.sub(r"\.L(C)?\d+", r".L\1", ins)), tgt))
    return funcs


def function_sizes(obj: str) -> Dict[str, int]:
    """The size of each function of obj (nm -S), by its symbol name."""
    out = subprocess.run(["nm", "-S", "--defined-only", obj], stdout=subprocess.PIPE, check=True,
                         universal_newlines=True).stdout
    sizes = {}
    for line in out.splitlines():
        parts = line.split(maxsplit=3)
        if len(parts) == 4 and parts[2] in ("T", "t", "W", "w"):
            sizes[parts[3]] = int(parts[1], 16)
    return sizes


def disassemble(obj: str) -> List[Function]:
    """The functions of obj (parse_disassembly, relocations resolved against obj), each without the padding
    after its end."""
    out = subprocess.run(["objdump", "-d", "-r", "--no-show-raw-insn", obj], stdout=subprocess.PIPE,
                         check=True, universal_newlines=True).stdout
    sizes = function_sizes(obj)
    elf = ElfObject(obj)
    return [(name, sec, [x for x in insns if name not in sizes or x[0] < sizes[name]])
            for name, sec, insns in parse_disassembly(out, elf.resolve)]


def demangled(names: Sequence[str]) -> List[str]:
    """names as c++filt writes them (as they are where it is missing)."""
    try:
        out = subprocess.run(["c++filt"], input="\n".join(names), stdout=subprocess.PIPE, check=True,
                             universal_newlines=True).stdout.splitlines()
    except (OSError, subprocess.CalledProcessError):
        return list(names)
    return out if len(out) == len(names) else list(names)


def renamed(lines: Sequence[str]) -> Optional[List[str]]:
    """lines with their register operands renamed, the same text for code that is the same up to the registers
    it takes; None when no renaming keeps the meaning.  A register named without a digit (a stack or instruction
    pointer among them) keeps its name; the views of one numbered register share its number, so the numbers
    are renamed by their first use and the rest of a name kept; none is renamed in code that transfers control
    to other code (a branch or call through a relocation, to another function or through an operand) or holds
    an instruction of implicit operands only (a return among them), which take or leave values in registers
    fixed by the calling convention."""
    for x in lines:
        if "<@" in x or INDIRECT_RE.search(x) or not OPERAND_CHARS & set(x.split(" ->")[0].partition(" ")[2] or ""):
            return None
    numbers: Dict[str, str] = {}

    def sub(m: re.Match) -> str:
        reg = re.match(r"([A-Za-z_]*)(\d+)(\w*)$", m.group(1))
        if not reg:
            return m.group(0)
        return "%%%s#%s%s" % (reg.group(1), numbers.setdefault(reg.group(2), str(len(numbers))), reg.group(3))
    return [REGISTER_RE.sub(sub, x) for x in lines]


def loops(insns: Sequence[Insn]) -> List[List[str]]:
    """The loops of a function: for each backward branch, the instructions from its target to it,
    branch targets taken from the loop's start."""
    at = {off: k for k, (off, _, _) in enumerate(insns)}
    out = []
    for k, (off, _, tgt) in enumerate(insns):
        if tgt is not None and tgt <= off and tgt in at:
            base = insns[at[tgt]][0]
            out.append([re.sub(r"<\+0x([0-9a-f]+)>", lambda m: "<L+0x%x>" % (int(m.group(1), 16) - base), ins)
                        for _, ins, _ in insns[at[tgt]:k + 1]])
    return out


def same(a: Sequence[str], b: Sequence[str]) -> str:
    """'same', 'renamed' (the same up to register names, renamed) or 'differs'."""
    if list(a) == list(b):
        return "same"
    ra, rb = renamed(a), renamed(b)
    return "renamed" if ra is not None and ra == rb else "differs"


def keyed(funcs: List[Function]) -> Dict[Tuple[str, int], Tuple[str, List[Insn]]]:
    """funcs by name and occurrence of the name."""
    seen: Counter = Counter()
    out = {}
    for name, sec, insns in funcs:
        out[(name, seen[name])] = (sec, insns)
        seen[name] += 1
    return out


def compare_functions(fa: List[Function], fb: List[Function]) -> Dict[str, object]:
    """The functions of two objects by name: how many are the same, the same up to register names,
    differ (their code, or the section they are in), or are in one object only; their loops the same way;
    the instruction counts; whether the shared functions come in the same order."""
    a, b = keyed(fa), keyed(fb)
    count: Counter = Counter()
    loop_count: Counter = Counter()
    differ = []
    for key, (sec, insns) in a.items():
        if key not in b:
            count["only in A"] += 1
            continue
        sec_b, insns_b = b[key]
        verdict = same([x for _, x, _ in insns], [x for _, x, _ in insns_b])
        if sec != sec_b:
            verdict = "differs"
        count[verdict] += 1
        if verdict == "differs":
            differ.append(key[0] + ("" if sec == sec_b else f" (section {sec} -> {sec_b})"))
        la, lb = loops(insns), loops(insns_b)
        if len(la) != len(lb):
            loop_count["differs"] += max(len(la), len(lb))
        else:
            for x, y in zip(la, lb):
                loop_count[same(x, y)] += 1
    count["only in B"] = sum(1 for key in b if key not in a)
    shared = [k for k in a if k in b]
    return {"functions": len(a), "count": count, "loops": loop_count, "differ": differ,
            "instructions": (sum(len(v[1]) for v in a.values()), sum(len(v[1]) for v in b.values())),
            "order": shared == [k for k in b if k in a]}


def compare_data(da: Dict, db: Dict) -> List[str]:
    """The non-code sections of two objects (ElfObject.data_sections) that differ: in one object only, in their
    bytes or in what their relocations reach, each with its data symbols that differ (in what they hold, or in
    one object only)."""
    out = []
    for key in list(da) + [k for k in db if k not in da]:
        name = key[0] + (f" #{key[1] + 1}" if key[1] else "")
        if key not in db or key not in da:
            out.append(f"{name} (only in {'A' if key in da else 'B'})")
            continue
        what = [w for w, i in (("bytes", 0), ("relocations", 1)) if da[key][i] != db[key][i]]
        if what:
            sa, sb = da[key][2], db[key][2]
            differ = [s for s in list(sa) + [s for s in sb if s not in sa] if sa.get(s) != sb.get(s)]
            out.append(f"{name} ({' and '.join(what)}{': ' + ', '.join(demangled(differ)) if differ else ''})")
    return out


def describe(rel: str, cmp: Dict[str, object]) -> str:
    c, lc = cmp["count"], cmp["loops"]
    ia, ib = cmp["instructions"]
    text = (f"{rel}: {c['same']} of {cmp['functions']} functions the same, {c['renamed']} up to register "
            f"names, {c['differs']} differ")
    if c["only in A"] or c["only in B"]:
        text += f", {c['only in A']} only in A, {c['only in B']} only in B"
    text += (f"; loops {lc['same']} the same, {lc['renamed']} up to register names, {lc['differs']} differ; "
             f"instructions {ia} -> {ib}; function order {'kept' if cmp['order'] else 'changed'}")
    data = cmp.get("data")
    if data is not None:
        text += f"; data sections {'the same' if not data else 'differ: ' + ', '.join(data)}"
    return text


def listed(rel: str, entries: Sequence[str]) -> bool:
    """Whether --list names the object at rel: an entry equal to it or to a tail of its path."""
    path = rel.replace(os.sep, "/")
    return any(path == e or path.endswith("/" + e) for e in entries)


def compare_objects(path_a: str, path_b: str) -> Dict[str, object]:
    """compare_functions of two objects with their non-code sections (compare_data)."""
    cmp = compare_functions(disassemble(path_a), disassemble(path_b))
    cmp["data"] = compare_data(ElfObject(path_a).data_sections(), ElfObject(path_b).data_sections())
    return cmp


def cmd_objects(args: argparse.Namespace) -> int:
    entries = [e.strip().replace(os.sep, "/") for e in (args.list or "").split(",") if e.strip()]
    parts = [p.strip() for p in args.parts.split(",") if p.strip()]
    if not parts:
        print("--parts names no directory", file=sys.stderr)
        return 2
    maps = {p: (object_map(args.build_a, p), object_map(args.build_b, p)) for p in parts}
    empty = [p for p, (a, b) in maps.items() if not a and not b]
    if empty:
        print(f"--parts names a directory of no archive object in either build: {', '.join(empty)}", file=sys.stderr)
        return 2
    status = 0
    seen: Set[str] = set()
    same: Set[str] = set()
    for part in parts:
        a, b = maps[part]
        names = sorted(set(a) | set(b))
        seen.update(names)
        identical = 0
        lines = []
        for rel in names:
            is_listed = listed(rel, entries)
            tag = "listed" if is_listed else "NOT LISTED"
            if rel not in a or rel not in b:
                lines.append(f"  ({tag}) {rel}: only in {'B' if rel not in a else 'A'}")
                status = status if is_listed else 1
                continue
            with open(a[rel], "rb") as fa, open(b[rel], "rb") as fb:
                if fa.read() == fb.read():
                    identical += 1
                    same.add(rel)
                    continue
            status = status if is_listed else 1
            cmp = compare_objects(a[rel], b[rel])
            lines.append(f"  ({tag}) {describe(rel, cmp)}")
            shown = [n.split(" (section")[0] for n in cmp["differ"][:args.show]]
            for name, full, pretty in zip(shown, cmp["differ"], demangled(shown)):
                lines.append(f"      differs: {pretty}{full[len(name):]}")
        print(f"{part}: {len(names)} objects, {identical} identical")
        for line in lines:
            print(line)
    for e in entries:
        named = [rel for rel in seen if listed(rel, [e])]
        if not named:
            print(f"--list names no object: {e}")
        elif all(rel in same for rel in named):
            print(f"--list names an identical object: {e}")
    return status


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="compare the corpus of two builds")
    run.add_argument("binary_a")
    run.add_argument("binary_b")
    run.add_argument("--out", help="directory for the outputs of the runs (a.<mode>.txt, b.<mode>.txt)")
    run.add_argument("--modes", default=",".join(MODES))
    run.add_argument("--threads", type=int, default=16)
    run.add_argument("--filter", help="cases whose name holds this text only")
    run.add_argument("--show", type=int, default=20, help="differences listed per mode")
    size = sub.add_parser("size", help="compare the code size of two builds")
    size.add_argument("build_a")
    size.add_argument("build_b")
    size.add_argument("--budget", type=float, help="largest change of the library text, percent")
    size.add_argument("--same-kernels", action="store_true",
                      help="exit status 1 when the kernel symbols of the two builds differ")
    pack = sub.add_parser("pack", help="compare the pack and unpack time of two builds")
    pack.add_argument("binary_a")
    pack.add_argument("binary_b")
    pack.add_argument("--rounds", type=int, default=3)
    pack.add_argument("--reps", type=int, default=15)
    pack.add_argument("--threads", type=int, default=len(os.sched_getaffinity(0)),
                      help="threads of the packs (default: the CPUs this process may run on)")
    pack.add_argument("--filter", help="cases whose name holds this text only")
    objects = sub.add_parser("objects", help="compare the objects of two builds")
    objects.add_argument("build_a")
    objects.add_argument("build_b")
    objects.add_argument("--list", help="objects expected to differ: paths under the archive target, or "
                         "tails of them, comma separated")
    objects.add_argument("--parts", default=",".join(OBJECT_PARTS),
                         help="directories whose objects are compared, comma separated")
    objects.add_argument("--show", type=int, default=20, help="functions that differ listed per object")
    args = ap.parse_args(argv)
    try:
        return {"run": cmd_run, "size": cmd_size, "pack": cmd_pack, "objects": cmd_objects}[args.cmd](args)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as e:
        print(e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
