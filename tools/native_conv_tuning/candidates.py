# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ******************************************************************************
"""Candidate plans of a problem: ZENDNNL_CONV_NATIVE_CONFIG clause strings.

A candidate sets some of the schema's config keys and the planner's heuristic the rest. The keys:
tile shape (nr columns, mr rows: 32 by up to 12, or for INT8 64 by up to 6), the threads across
output channels (oc_threads, divisors of the threads up to the channel blocks), blocks outer or
inner (tiles_outer), runs per output row (row_chunks), rows per item on a padded, unstaged
problem (row_group), and the modes: rows, rows over a staged input and flat (a padded problem),
gemm (a 1x1 convolution of stride 1 and no padding).

sample() takes first the candidates that change one key of the heuristic's plan, then
combinations of keys.
"""
import itertools
import random
import zlib

# (nr, mr) tile shapes.
TILES_INT8 = ((64, 6), (64, 5), (64, 4), (32, 12), (32, 8))
TILES_BF16 = ((32, 12), (32, 8), (32, 6), (64, 6))
ROW_CHUNKS = (1, 2, 4)
ROW_GROUPS = (1, 3, 6)


def format_config(fields):
    return ":".join(f"{k}={v}" for k, v in fields.items())


def parse_config(text):
    out = {}
    for clause in text.replace(",", ":").split(":"):
        if "=" in clause:
            k, v = clause.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _values(problem, threads):
    """Each key's values the problem allows."""
    blocks = (problem.oc + 31) // 32
    padded = problem.ph > 0 or problem.pw > 0
    pointwise = problem.kh == 1 and problem.kw == 1 and not padded
    int8 = not problem.dt.startswith("bf16")
    tiles = [t for t in (TILES_INT8 if int8 else TILES_BF16) if t[0] == 32 or blocks >= 2]
    modes = []
    if pointwise and problem.sh == 1 and problem.sw == 1:
        modes += [("gemm", 0), ("rows", 0)]
    else:
        modes.append(("rows", 0))
        if padded:
            modes.append(("rows", 1))
            if problem.sh == 1 and problem.sw == 1:
                modes.append(("flat", 1))
    return {
        "mode": modes,
        "tile": tiles,
        "oc_threads": [t for t in (1, 2, 4, 8, 16)
                       if t <= min(threads, blocks) and threads % t == 0],
        "tiles_outer": [0, 1],
        "row_chunks": list(ROW_CHUNKS),
        "row_group": list(ROW_GROUPS) if padded else [],
    }


def _fields(choice):
    """The config fields of a choice of key values (mode and tile expand to two keys each)."""
    f = {}
    for k, v in choice.items():
        if k == "mode":
            f["mode"], f["staged"] = v
        elif k == "tile":
            f["nr"], f["mr"] = v
        else:
            f[k] = v
    # Row chunks and groups split rows mode's items only; groups need an unstaged input.
    if f.get("mode", "rows") != "rows":
        f.pop("row_chunks", None)
        f.pop("row_group", None)
    if f.get("staged") == 1:
        f.pop("row_group", None)
    return f


def _keep(fields, keys):
    return {k: v for k, v in fields.items() if k in keys}


def space(problem, threads, schema):
    """Every combination of the problem's key values, as field dicts."""
    keys = set(schema["config_keys"])
    vals = {k: v for k, v in _values(problem, threads).items() if v}
    names = list(vals)
    out, seen = [], set()
    for combo in itertools.product(*(vals[k] for k in names)):
        f = _keep(_fields(dict(zip(names, combo))), keys)
        text = format_config(f)
        if text not in seen:
            seen.add(text)
            out.append(f)
    return out


def singles(problem, threads, schema):
    """The candidates that set one key (mode and tile: their two fields)."""
    keys = set(schema["config_keys"])
    out = []
    for k, vs in _values(problem, threads).items():
        for v in vs:
            f = _keep(_fields({k: v}), keys)
            if f:
                out.append(f)
    return out


def sample(problem, threads, schema, budget, seed=0):
    """At most budget candidates of problem: its singles, then combinations, deterministically."""
    rng = random.Random(zlib.crc32(repr(problem.key()).encode()) ^ seed)
    first = singles(problem, threads, schema)
    rng.shuffle(first)
    rest = space(problem, threads, schema)
    rng.shuffle(rest)
    seen, out = set(), []
    for c in first + rest:
        if len(out) >= budget:
            break
        text = format_config(c)
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return out
