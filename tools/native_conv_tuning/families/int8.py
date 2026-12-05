# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ******************************************************************************
"""The INT8 family: a u8 or s8 input over an s8 filter (conv_native/families/int8/)."""
FAMILY = "int8"
# benchdnn type: (src, dst), as the planner's match names them.
DTYPES = {
    "u8s8u8": ("u8", "u8"), "u8s8s8": ("u8", "s8"), "u8s8f32": ("u8", "f32"),
    "u8s8bf16": ("u8", "bf16"), "s8s8s8": ("s8", "s8"), "s8s8u8": ("s8", "u8"),
}
# (nr, mr) tiles the search tries: 64 columns over two blocks (up to their kernels' 6 rows), 32
# columns of up to 12.
TILES = ((64, 6), (64, 5), (64, 4), (32, 12), (32, 8))
