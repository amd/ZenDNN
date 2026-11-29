# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ******************************************************************************
"""The tuning file (ZENDNNL_CONV_NATIVE_TUNING_FILE) of the search's winners, and its check."""
import datetime
import json
import re

FORMAT = "zendnnl-native-conv-tuning"
VERSION = 1


def document(winners, threads, schema, meta=None, hardware=None):
    """The tuning file of winners [(problem, config, heuristic_ms, tuned_ms)], with the machine's
    caches of hardware (the schema's when not given)."""
    entries = []
    for p, config, h, t in winners:
        entries.append({"match": p.match(threads), "config": config,
                        "gain": round(1.0 - t / h, 4), "heuristic_ms": round(h, 5),
                        "tuned_ms": round(t, 5)})
    if hardware is None:
        hardware = schema.get("hardware", {})
    return {"format": FORMAT, "version": VERSION, "hardware": hardware,
            "meta": dict(meta or {}, tool="native_conv_tuning",
                         created=datetime.datetime.now(datetime.timezone.utc).strftime(
                             "%Y-%m-%dT%H:%M:%SZ")),
            "entries": entries}


def config_errors(config, schema, threads=None):
    """The clauses of config the planner would ignore: as ZENDNNL_CONV_NATIVE_CONFIG parses them
    (key=value joined by ':' or ','), each key's type, values and bounds from the schema."""
    errors, values = [], {}
    keys = schema["config_keys"]
    for clause in config.replace(",", ":").split(":"):
        if not clause:
            continue
        key, eq, val = clause.partition("=")
        spec = keys.get(key)
        if spec is None:
            errors.append(f"unknown config key in {clause}")
            continue
        if spec["type"] == "enum":
            if val not in [str(v) for v in spec["values"]]:
                errors.append(f"{clause}: {key} is one of {spec['values']}")
                continue
        else:
            if not eq or not re.fullmatch(r"[+-]?[0-9]+", val):
                errors.append(f"{clause}: {key} takes an integer")
                continue
            num = int(val)
            low, high = (0, 1) if spec["type"] == "flag" else (spec.get("min"), spec.get("max"))
            if (low is not None and num < low) or (high is not None and num > high):
                errors.append(f"{clause}: {key} is out of range")
                continue
        values[key] = val
    mr_spec = keys.get("mr", {})
    if (values.get("nr") == "64" and "mr" in values and "max_at_nr64" in mr_spec
            and int(values["mr"]) > mr_spec["max_at_nr64"]):
        errors.append(f"mr={values['mr']}: at most {mr_spec['max_at_nr64']} at nr=64")
    if ("oc_threads" in values and threads
            and keys["oc_threads"].get("divides") == "threads"
            and threads % int(values["oc_threads"]) != 0):
        errors.append(f"oc_threads={values['oc_threads']}: does not divide {threads} threads")
    return errors


def check(doc, schema):
    """The problems of a tuning file's document; [] when it holds."""
    errors = []
    if doc.get("format") != FORMAT or doc.get("version") != VERSION:
        errors.append(f"format/version is not {FORMAT} {VERSION}")
    match = set(schema["match_keys"])
    names = {"family", "src", "dst"}
    for i, e in enumerate(doc.get("entries", [])):
        for k, v in e.get("match", {}).items():
            if k not in match:
                errors.append(f"entry {i}: unknown match key {k}")
            elif k in names and not isinstance(v, str):
                errors.append(f"entry {i}: match {k} is a name")
            elif k not in names and (not isinstance(v, int) or isinstance(v, bool)):
                errors.append(f"entry {i}: match {k} is an integer")
        threads = e.get("match", {}).get("threads")
        if not isinstance(threads, int) or isinstance(threads, bool):
            threads = None
        for err in config_errors(e.get("config", ""), schema, threads):
            errors.append(f"entry {i}: {err}")
    return errors


def merge(docs):
    """One document of several tuning files' entries: the first's header, the problems of every
    file, and a hardware block only when the files agree on it."""
    out = dict(docs[0])
    out["entries"] = [e for d in docs for e in d.get("entries", [])]
    problems = []
    for d in docs:
        for p in d.get("meta", {}).get("problems", []):
            if p not in problems:
                problems.append(p)
    out["meta"] = dict(docs[0].get("meta", {}), problems=problems)
    hardware = [d.get("hardware", {}) for d in docs]
    out["hardware"] = hardware[0] if all(h == hardware[0] for h in hardware) else {}
    return out


def write(path, doc):
    with open(path, "w") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")
