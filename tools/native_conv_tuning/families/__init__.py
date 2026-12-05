# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ******************************************************************************
"""The tuner's family modules, one per family of the planner (conv_native/families/<type>/ of the
library): each holds its family's name, the benchdnn types whose calls it runs and the tiles the
search tries for it. The core (problems.py, candidates.py) takes a family's facts from its module
only, so that a further family is a module here and a row of MODULES."""
from . import bf16, int8

# Every family's module, by its name (the planner's kConvFamilies names).
MODULES = {m.FAMILY: m for m in (bf16, int8)}


def dtypes():
    """Every benchdnn type of a family: dt -> (family, src, dst), as the planner names them."""
    out = {}
    for m in MODULES.values():
        for dt, (src, dst) in m.DTYPES.items():
            out[dt] = (m.FAMILY, src, dst)
    return out


def of_dtype(dt):
    """The module whose family runs benchdnn type dt; KeyError for a type of no family."""
    for m in MODULES.values():
        if dt in m.DTYPES:
            return m
    raise KeyError(dt)
