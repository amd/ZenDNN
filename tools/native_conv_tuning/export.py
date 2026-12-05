# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ******************************************************************************
"""The tuning file (ZENDNNL_CONV_NATIVE_TUNING_FILE) of the search's winners, and its check.

The file is version 2: it applies where its hardware block holds, the native BRGEMM's rule (each
key a field of the CPU: vendor a string or a list of them, isa the features the CPU must all have,
the numbers a value, a list of values or {"min", "max"}; no block applies everywhere). A version 1
file, whose hardware block is not checked, is still read and checked here.
"""
import datetime
import json
import os
import re
import stat

FORMAT = "zendnnl-native-conv-tuning"
VERSION = 2
UNCHECKED_VERSION = 1
# The hardware keys and ISA features of a version 2 block (the schema's, from the native BRGEMM's
# tables; these when a dump lacks them), and the keys written by default: the core and the caches
# of its L3 domain, which decide how a plan runs.
HW_KEYS = ("vendor", "family", "model", "stepping", "isa", "l1d_kib", "l2_kib", "l3_kib",
           "l3_cores", "smt", "l3_threads", "cores", "logical_cpus")
ISA_NAMES = ("avx512f", "avx512bf16", "avx512vnni", "avx512fp16")
HW_DEFAULT_KEYS = ("vendor", "family", "model", "isa", "l1d_kib", "l2_kib", "l3_kib", "l3_cores")
# The keys of an entry, what the planner reads (its id names it in the planner's warnings): no
# measured number, a time or a gain, which `run` prints.
ENTRY_KEYS = ("id", "match", "config")
# The names a call has of each named match key (the planner's name_of), from the schema's family
# and route tables (these when a dump lacks them).
MATCH_NAMES = {"family": ("int8", "bf16"), "src": ("u8", "s8", "bf16"),
               "dst": ("u8", "s8", "bf16", "f32")}
INT64 = (-(1 << 63), (1 << 63) - 1)
# The loader's limits (the native BRGEMM's, native_tuning_text, and the conv planner's entries).
MAX_FILE_BYTES = 64 << 20
MAX_NESTING = 128
MAX_VALUES = 1 << 21
MAX_ENTRIES = 65536


def json_shape(text):
    """(the deepest nesting of arrays and objects, an upper bound of the values: opening brackets
    and commas plus one) of JSON text, outside strings, as the loader counts them."""
    depth = deepest = 0
    values = 1
    in_string = escaped = False
    for c in text:
        if in_string:
            if escaped:
                escaped = False
            elif c == "\\":
                escaped = True
            elif c == '"':
                in_string = False
        elif c == '"':
            in_string = True
        elif c in "[{":
            depth += 1
            deepest = max(deepest, depth)
            values += 1
        elif c in "]}":
            depth -= 1
        elif c == ",":
            values += 1
    return deepest, values


def read_file(path):
    """The document of the tuning file at path, read within the loader's limits; ValueError naming
    why the loader ignores the file: not a regular file (opening a FIFO would block), larger than
    MAX_FILE_BYTES, nested past MAX_NESTING or of more than MAX_VALUES values, or not JSON."""
    st = os.stat(path)
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("it is not a regular file")
    if st.st_size > MAX_FILE_BYTES:
        raise ValueError(f"it is larger than {MAX_FILE_BYTES >> 20} MiB")
    with open(path, encoding="utf-8") as f:
        text = f.read(MAX_FILE_BYTES + 1)
    if len(text.encode("utf-8")) > MAX_FILE_BYTES:
        raise ValueError(f"it is larger than {MAX_FILE_BYTES >> 20} MiB")
    deepest, values = json_shape(text)
    if deepest > MAX_NESTING:
        raise ValueError(f"it nests arrays and objects deeper than {MAX_NESTING} levels")
    if values > MAX_VALUES:
        raise ValueError(f"it has more than {MAX_VALUES} values")
    return json.loads(text)


def _strtoll(val):
    """The integer the planner's strtoll reads of all of val (blanks before a sign and digits, of
    int64); None for none."""
    if not re.fullmatch(r"[ \t\n\v\f\r]*[+-]?[0-9]+", val):
        return None
    num = int(val)
    return num if INT64[0] <= num <= INT64[1] else None


def hardware_block(schema, keys=None):
    """The hardware block of a file for the machine of the schema (its hw_match, the values the
    machine reports): keys of them (HW_DEFAULT_KEYS when None), those the machine does not report
    left out.  ValueError for an unknown key, or a schema without hw_match."""
    keys = list(HW_DEFAULT_KEYS if keys is None else keys)
    known = schema.get("hardware_keys", HW_KEYS)
    unknown = [k for k in keys if k not in known]
    if unknown:
        raise ValueError(f"unknown hardware keys {', '.join(unknown)} ({', '.join(known)})")
    hw = schema.get("hw_match")
    if hw is None:
        raise ValueError("the schema gives no hw_match: dump it on the machine the file is for "
                         "(tune.py schema --gtests BIN)")
    return {k: hw[k] for k in keys if k in hw}


def document(winners, threads, schema, meta=None, hardware=None):
    """The tuning file of winners [(problem, config, heuristic_ms, tuned_ms)] whose hardware block
    is hardware (hardware_block(schema) when None; {} applies everywhere). An entry records its
    match and config, no time or gain: nothing measured is committed."""
    entries = []
    for p, config, _, _ in winners:
        entries.append({"id": p.name, "match": p.match(threads), "config": config})
    if hardware is None:
        hardware = hardware_block(schema)
    return {"format": FORMAT, "version": VERSION, "hardware": hardware,
            "meta": dict(meta or {}, tool="native_conv_tuning",
                         created=datetime.datetime.now(datetime.timezone.utc).strftime(
                             "%Y-%m-%dT%H:%M:%SZ")),
            "entries": entries}


def config_errors(config, schema, threads=None):
    """The clauses of config the planner would ignore: as ZENDNNL_CONV_NATIVE_CONFIG parses them
    (key=value joined by ':' or ','; a number as strtoll reads it), each key's type, values and
    bounds from the schema, and an oc_threads that does not divide threads (the entry's match
    value: an integer, or a list of them each one); and a config that sets no key, whose entry
    the loader skips."""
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
        if spec["type"] == "enum" and not all(_is_int(v) for v in spec["values"]):
            if val not in spec["values"]:
                errors.append(f"{clause}: {key} is one of {spec['values']}")
                continue
            values[key] = val
            continue
        num = _strtoll(val) if eq else None
        if num is None:
            errors.append(f"{clause}: {key} takes an integer")
            continue
        if spec["type"] == "enum":
            if num not in spec["values"]:
                errors.append(f"{clause}: {key} is one of {spec['values']}")
                continue
        else:
            low, high = (0, 1) if spec["type"] == "flag" else (spec.get("min"), spec.get("max"))
            if (low is not None and num < low) or (high is not None and num > high):
                errors.append(f"{clause}: {key} is out of range")
                continue
        values[key] = num
    if not values and not errors:
        errors.append("the config sets no key (the loader skips the entry)")
    mr_spec = keys.get("mr", {})
    if (values.get("nr") == 64 and "mr" in values and "max_at_nr64" in mr_spec
            and values["mr"] > mr_spec["max_at_nr64"]):
        errors.append(f"mr={values['mr']}: at most {mr_spec['max_at_nr64']} at nr=64")
    counts = [threads] if _is_int(threads) else (
        [t for t in threads if _is_int(t)] if isinstance(threads, list) else [])
    if "oc_threads" in values and keys["oc_threads"].get("divides") == "threads":
        for t in counts:
            if t and t % values["oc_threads"] != 0:
                errors.append(f"oc_threads={values['oc_threads']}: does not divide {t} threads")
    return errors


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _strings(v, allow_empty=False):
    return isinstance(v, str) or (isinstance(v, list) and (allow_empty or v)
                                  and all(isinstance(s, str) for s in v))


def _int64(v):
    return _is_int(v) and INT64[0] <= v <= INT64[1]


def _numbers(v):
    """A value, a non-empty list of values, or {"min", "max"} (either or both, min <= max), of
    int64."""
    if _int64(v):
        return True
    if isinstance(v, list):
        return bool(v) and all(_int64(x) for x in v)
    if isinstance(v, dict):
        return (bool(v) and set(v) <= {"min", "max"} and all(_int64(x) for x in v.values())
                and v.get("min", v.get("max")) <= v.get("max", v.get("min")))
    return False


def hardware_errors(hw, schema):
    """What makes a version 2 hardware block one the loader ignores the file for."""
    if not isinstance(hw, dict):
        return ["hardware is not an object"]
    keys = schema.get("hardware_keys", HW_KEYS)
    isa_names = schema.get("isa_names", ISA_NAMES)
    errors = []
    for k, v in hw.items():
        if k not in keys:
            errors.append(f"hardware.{k} is not a hardware key ({', '.join(keys)})")
        elif k == "vendor" and not _strings(v):
            errors.append("hardware.vendor is not a string or a non-empty list of strings")
        elif k == "isa":
            if not _strings(v, allow_empty=True):
                errors.append("hardware.isa is not a string or a list of strings")
            else:
                for f in [v] if isinstance(v, str) else v:
                    if f not in isa_names:
                        errors.append(f"hardware.isa names {f}, which the planner does not know")
        elif k not in ("vendor", "isa") and not _numbers(v):
            errors.append(f"hardware.{k} is not a number, a list of numbers or a min-max object")
    return errors


def match_names(schema):
    """The names a call has of each named match key: the families' names and inputs and the
    routes' outputs of the schema, or MATCH_NAMES for a dump without the tables."""
    if "families" not in schema or "routes" not in schema:
        return MATCH_NAMES

    def unique(names):
        return tuple(dict.fromkeys(names))
    return {"family": unique(f["name"] for f in schema["families"]),
            "src": unique(s for f in schema["families"] for s in f["src"]),
            "dst": unique(d for r in schema["routes"] for d in r["dst"])}


def check(doc, schema):
    """The problems of a tuning file's document, as the planner's loader reads it (a file it
    ignores, an entry it skips or that never applies); [] when it holds."""
    if not isinstance(doc, dict):
        return ["the file is not a JSON object: the loader ignores it"]
    errors = []
    version = doc.get("version")
    if (doc.get("format") != FORMAT or not _is_int(version)
            or version not in (VERSION, UNCHECKED_VERSION)):
        errors.append(f"format/version is not {FORMAT} {VERSION} (or {UNCHECKED_VERSION}): the "
                      "loader ignores the file")
    entries = doc.get("entries")
    if not isinstance(entries, list):
        errors.append("entries is not a list: the loader ignores the file")
        entries = []
    if len(entries) > MAX_ENTRIES:
        errors.append(f"{len(entries)} entries: the loader reads the first {MAX_ENTRIES} only")
    if _is_int(version) and version == VERSION and "hardware" in doc:
        errors += hardware_errors(doc["hardware"], schema)
    match = set(schema["match_keys"])
    names = match_names(schema)
    for i, e in enumerate(entries):
        if not isinstance(e, dict):
            errors.append(f"entry {i}: not an object (the loader skips it)")
            continue
        extra = sorted(set(e) - set(ENTRY_KEYS))
        if extra:
            errors.append(f"entry {i}: keys of no tuning entry {', '.join(extra)} (measured "
                          "numbers, a time or a gain, stay out of tuning files)")
        m = e.get("match", {})
        if not isinstance(m, dict):
            errors.append(f"entry {i}: match is not an object (the loader skips the entry)")
            m = {}
        for k, v in m.items():
            if k not in match:
                errors.append(f"entry {i}: unknown match key {k}")
            elif k in names and not isinstance(v, str):
                errors.append(f"entry {i}: match {k} is a name")
            elif k in names and v not in names[k]:
                errors.append(f"entry {i}: match {k} {v} is no call's "
                              f"({', '.join(names[k])}): the entry never applies")
            elif k not in names and not _numbers(v):
                errors.append(f"entry {i}: match {k} is an integer, a list of them or a "
                              "min-max object")
        named = {k: v for k, v in m.items() if k in names}
        if (all(isinstance(v, str) and v in names[k] for k, v in named.items())
                and match_families(schema, m) == set()):
            errors.append(f"entry {i}: match {', '.join(f'{k} {v}' for k, v in named.items())} "
                          "names no one family's calls: the entry never applies")
        if "id" in e and not isinstance(e["id"], str):
            errors.append(f"entry {i}: id is a string")
        config = e.get("config")
        if not isinstance(config, str):
            errors.append(f"entry {i}: no config string (the loader skips it)")
            continue
        for err in config_errors(config, schema, m.get("threads")):
            errors.append(f"entry {i}: {err}")
        for err in family_key_errors(config, schema, m):
            errors.append(f"entry {i}: {err}")
    return errors


def match_families(schema, match):
    """The families of the calls match can match: those its family, src (the families' inputs) and
    dst (their routes' outputs) names allow; for a dump without the tables, its family or None."""
    if "families" not in schema or "routes" not in schema:
        family = match.get("family")
        return {family} if isinstance(family, str) else None
    dsts = {}
    for r in schema["routes"]:
        dsts.setdefault(r["family"], set()).update(r["dst"])
    out = set()
    for f in schema["families"]:
        allowed = {"family": {f["name"]}, "src": set(f["src"]), "dst": dsts.get(f["name"], set())}
        if all(not isinstance(match.get(k), str) or match[k] in v for k, v in allowed.items()):
            out.add(f["name"])
    return out


def family_key_errors(config, schema, match):
    """The keys of config the planner drops for every call match matches: a key of the schema's
    config_keys whose families, when it lists them, leave out each family match allows."""
    allowed = match_families(schema, match)
    if not allowed:
        return []
    keys = schema.get("config_keys", {})
    errors = []
    for clause in config.replace(",", ":").split(":"):
        k = clause.partition("=")[0]
        families = keys.get(k, {}).get("families")
        if families is not None and not allowed & set(families):
            errors.append(f"{k} concerns the families {', '.join(families)}: the planner drops it "
                          f"for every call the entry matches (of {', '.join(sorted(allowed))})")
    return errors


def merge(docs):
    """One document of several tuning files' entries: the first's header, the problems of every
    file, and their hardware block.  ValueError for files of different versions, or version 2
    files of different hardware blocks (a block the merge dropped would apply everywhere); version
    1 files of different blocks, which are not checked, merge without one."""
    versions = {d.get("version") for d in docs}
    if len(versions) > 1:
        raise ValueError(f"the files are of versions {sorted(versions, key=str)}: merge files of "
                         "one version")
    if docs[0].get("version") == VERSION and any(d.get("hardware", {}) != docs[0].get(
            "hardware", {}) for d in docs):
        raise ValueError("the files have different hardware blocks: merge files of one machine")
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
