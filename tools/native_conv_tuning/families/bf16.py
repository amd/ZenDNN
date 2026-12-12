# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ******************************************************************************
"""The BF16 family: a bf16 input over a bf16 filter (conv_native/families/bf16/)."""
FAMILY = "bf16"
# benchdnn type: (src, dst), as the planner's match names them.
DTYPES = {"bf16": ("bf16", "bf16"), "bf16f32": ("bf16", "f32")}
# (nr, mr) tiles the search tries: 32 columns, and 64 over two blocks (the heuristic's).
TILES = ((32, 12), (32, 8), (32, 6), (64, 6))
