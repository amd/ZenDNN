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


def config_keys(schema):
    return list(schema["config_keys"])


def match_keys(schema):
    return list(schema["match_keys"])
