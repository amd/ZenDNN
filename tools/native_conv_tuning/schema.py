# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ******************************************************************************
"""The planner's tuning schema (conv_native_tuning_schema).

The ConvNativeTuning.SchemaDump gtest prints it between BEGIN NATIVE CONV TUNING SCHEMA and END
NATIVE CONV TUNING SCHEMA; load() reads that output (raw or inside a gtest log), or the fixture.
"""
import json
import os
import subprocess

BEGIN = "BEGIN NATIVE CONV TUNING SCHEMA"
END = "END NATIVE CONV TUNING SCHEMA"
FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "schema_dump.json")
# The blocks of a dump that describe the machine it was made on.
MACHINE_BLOCKS = ("hardware", "hw_match", "uarch")
# The vendor of the fixture's example machine.
EXAMPLE_VENDOR = "ExampleVendor"


def parse(text):
    """The schema in text: between the markers when they are there, else the whole text."""
    if BEGIN in text:
        text = text.split(BEGIN, 1)[1].split(END, 1)[0]
    doc = json.loads(text)
    if doc.get("format") != "zendnnl-native-conv-schema":
        raise ValueError("not a zendnnl-native-conv-schema document")
    return doc


def load(path=None, gtests=None):
    """The schema from a file (a dump or a gtest log), from running the gtests binary, or the
    fixture."""
    if gtests:
        out = subprocess.run([gtests, "--gtest_filter=ConvNativeTuning.SchemaDump"],
                             capture_output=True, text=True, check=False).stdout
        return parse(out)
    with open(path or FIXTURE) as f:
        return parse(f.read())


def _kept(old, new, at, taken):
    """new's keys with old's values where old holds them (objects key by key), then the keys only
    old holds; the path of each key whose value is new's goes to taken."""
    if not (isinstance(old, dict) and isinstance(new, dict)):
        return old
    out = {}
    for k, v in new.items():
        if k in old:
            out[k] = _kept(old[k], v, f"{at}.{k}", taken)
        else:
            out[k] = v
            taken.append(f"{at}.{k}")
    for k, v in old.items():
        out.setdefault(k, v)
    return out


def with_machine_of(schema, path, taken=None):
    """schema with the machine blocks of the schema at path, key by key: a refreshed fixture keeps
    its example machine's values (vendor ExampleVendor, as the native BRGEMM tuner's), as nothing
    measured on a lab machine is committed, and takes a key schema adds to a block with schema's
    value, whose path goes to taken."""
    other = load(path)
    taken = [] if taken is None else taken
    out = dict(schema)
    for key in MACHINE_BLOCKS:
        if key in other:
            out[key] = _kept(other[key], schema[key], key, taken) if key in schema else other[key]
        elif key in schema:
            taken.append(key)
    return out


def is_example(schema):
    """Whether schema describes the fixture's example machine, which no file is made for."""
    return schema.get("hw_match", {}).get("vendor") == EXAMPLE_VENDOR


def config_keys(schema):
    return list(schema["config_keys"])


def match_keys(schema):
    return list(schema["match_keys"])
