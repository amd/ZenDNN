(Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.)

# Convolution Operator

## Overview

Benchmarks 2D convolution through the LOWOHA `conv_direct` API
(`zendnnl::lowoha::conv::conv_direct`), NHWC input and output, on the
algorithm a line names: the native direct convolution, oneDNN or the
reference. For each line of input the driver:

1. Allocates the input, filter, f32 bias and output (and, for a residual
   post-op, the residual), and fills them with random values: u8 in
   [0, 255], s8 in [-127, 127], bf16 and f32 in [-1, 1].
2. Builds the `conv_params`: shape, strides, pads, dilation, groups, types,
   the filter layout, the post-ops and, for a u8 or s8 input, the
   quantization (input scale 0.0125 and zero point 117 for u8, per-channel
   filter scales in [0.002, 0.01], output scale 0.05 and zero point 3 for a
   u8 output).
3. Runs `warmup_iters` untimed calls, then `iters` timed calls (with
   `--cache_mode=cold`, the caches are flushed before each).
4. Prints a results table and writes it to the output CSV file.

> **Note:** Only the LOWOHA path is supported, from an input file:
> `--lowoha=false` and command-line shapes are rejected.

## Input format

One convolution per line, comma-separated; `#` comments and blank lines are
ignored:

```
name, n, ic, ih, iw, oc, kh, kw, sh, sw, ph, pw [, dt, post, algo, layout, threads, iters, warmup_iters] [, key=value ...]
```

| Field | Meaning |
|---|---|
| `name` | The label of the row. The tuner (`tools/native_conv_tuning`) reads a suffix `_x<count>` as the layer's count in its network. |
| `n, ic, ih, iw` | Batch, input channels, input height and width. |
| `oc, kh, kw` | Output channels, filter height and width. |
| `sh, sw` | Strides. |
| `ph` | Padding of the top and bottom: `P` for both, or `T:B`. |
| `pw` | Padding of the left and right: `P` for both, or `L:R`. |
| `dt` | Input, filter and output types (below); default `u8s8u8`. |
| `post` | Post-ops (below); default `relu`. |
| `algo` | `native` (or `native_direct`), `onednn`, `reference`; empty for `ZENDNNL_CONV_ALGO`'s, which is `native` when it is unset. |
| `layout` | The filter's layout: `oihw` (default), `ohwi`, `hwio`. |
| `threads` | Threads of the call; default `--num_threads`; 0 for OpenMP's. |
| `iters`, `warmup_iters` | Timed (at least 1) and untimed calls; default `--iters` and `--warmup_iters` (else `iters / 5`). |

The optional positional fields may be left empty (`, ,`) to keep their
defaults. The `key=value` fields go anywhere after the twelfth field, in any
order:

| Field | Meaning |
|---|---|
| `dil=D` or `dil=DH:DW` | Dilation; 1 (the default) is a dense filter. |
| `groups=G` | A grouped convolution: G groups of `ic / G` input and `oc / G` output channels; G divides `ic` and `oc`. The filter is `[G][KH][KW][IC / G][OC / G]` (`hwio`), `[OC][IC / G][KH][KW]` (`oihw`) or `[OC][KH][KW][IC / G]` (`ohwi`). |
| `depthwise=1` | A depthwise convolution: one group per input channel, of `oc / ic` outputs (`oc` a multiple of `ic`). The filter is `[KH][KW][IC][OC / IC]` (`hwio`), or `[OC][KH][KW]` (`oihw` and `ohwi`). |
| `wcache=W` | The calls' `conv_params::weight_cache_type`, 0, 1 or 2, capped by `ZENDNNL_CONV_WEIGHT_CACHE`; unset, conv_params' default (2). The row's `layout` reads `+wcacheW`. |
| `inplace=1` | The filter in a buffer that holds its native packed layout (`conv_native_packed_bytes`), which the calls state in `conv_params::wei_buffer_capacity_bytes`: at weight cache mode 2 the native convolution's first call (a warm-up one) rewrites it in place, and the timed calls read it there. The row's `layout` reads `+inplace`. |

A grouped or depthwise filter is `hwio` unless the line names its layout.
The output is `oh = (ih + T + B - (kh - 1) * DH - 1) / sh + 1`
rows by `ow = (iw + L + R - (kw - 1) * DW - 1) / sw + 1` columns. A line
that is no convolution this driver runs is reported and skipped: a name that
is empty or holds a blank, a field that is not an integer where one is due, a
size below 1 or past `INT32_MAX`, a negative pad, groups that do not divide
the channels, a filter larger than the padded input, tensors whose bytes do
not fit 64 bits, an unknown `algo`, `layout` or `key=value` field, a field
given twice, more than seven fields after `pw`, `threads` or `warmup_iters`
below 0 or `iters` below 1.

### Data types (`dt`)

| `dt` | Input | Filter | Output |
|---|---|---|---|
| `u8s8u8` | u8 | s8 | u8 |
| `u8s8s8` | u8 | s8 | s8 |
| `u8s8f32` | u8 | s8 | f32 |
| `u8s8bf16` | u8 | s8 | bf16 |
| `s8s8s8` | s8 | s8 | s8 |
| `s8s8u8` | s8 | s8 | u8 |
| `bf16` | bf16 | bf16 | bf16 |
| `bf16f32` | bf16 | bf16 | f32 |
| `f32` | f32 | f32 | f32 |

### Post-ops (`post`)

| `post` | Post-ops |
|---|---|
| `none` | None. |
| `relu` | ReLU. |
| `add`, `add_relu` | A residual of the output's type added (a u8 or s8 residual with its own scale 0.03 and zero point, 9 for u8), then ReLU for `add_relu`. |
| `sum`, `sum_relu` | The output as the call finds it added (the same scale and zero point): the residual before the first call, then each call's output, as an in-place residual layer run again. |
| `relu6` | `clip` of 0 and 6. |
| `silu` | `swish` (alpha 1). |
| `gelu_erf`, `gelu_tanh` | GELU, erf or tanh. |
| `sigmoid` | Sigmoid. |
| `hardswish`, `hardsigmoid` | Of alpha 1 / 6 and beta 1 / 2, as PyTorch's. |

### What each algorithm runs

| | native | onednn | reference |
|---|---|---|---|
| Dense, u8 / s8 input | yes | yes | yes |
| Dense, bf16 input | yes | yes | yes |
| Dense, f32 input | no (runs the reference) | yes | yes |
| Dilation | yes, but not a width dilation of a filter of few input channels (the stem's, whose rows fold into the reduction) | yes | yes |
| Grouped (`groups=G`) | no (runs the reference) | no (runs the reference) | yes |
| Depthwise, bf16 / f32 input | no (runs the reference) | `hwio` (others run the reference) | yes |
| Grouped or depthwise, u8 / s8 input | no (runs the reference) | no (runs the reference) | yes |

The native convolution also declines an INT8 reduction (`kh * kw * ic`,
padded to its kernel's blocks) past 65793 terms, whose int32 sums could
wrap, and a CPU without AVX-512 F / BW / VL / DQ and FMA, or without
AVX512-VNNI (u8 / s8) or AVX512-BF16 (bf16). A call it declines runs on
the reference; its row's `algo` gets `(declined)` appended
(`native(declined)`, or `env(declined)` for an empty `algo`), and
stderr says why once the warm-up has run. A timed native line logs its plan
(`ZENDNNL_COMMON_LOG_LEVEL=3`).

## Output

| Column | Meaning |
|---|---|
| `name` ... `pw` | The line's shape; `oh` and `ow` the output's; `ph`, `pw` as `P` or `T:B`, `L:R`. |
| `dil` | `D`, or `DH:DW`. |
| `groups` | G, or `depthwise`. |
| `dt`, `post`, `layout`, `threads`, `iters` | As run. |
| `algo` | As given (`env` for `ZENDNNL_CONV_ALGO`'s), `(declined)` appended when the native convolution declined the call. |
| `avg_ms`, `min_ms` | Average and best milliseconds per call; `fail` when a call failed. |
| `gflops` | `2 * n * oh * ow * oc * (ic / G) * kh * kw` per average call. |

## Environment

| Variable | Effect |
|---|---|
| `ZENDNNL_CONV_ALGO` | The algorithm of a line whose `algo` is empty. |
| `ZENDNNL_CONV_NATIVE_CONFIG`, `ZENDNNL_CONV_NATIVE_TUNING_FILE`, `ZENDNNL_CONV_NATIVE_UARCH` | The native convolution's plan overrides, tuning file and cost model's machine terms ([runtime_env](../../docs/runtime_env.md)). |
| `CONV_BENCH_PLAN_ONLY=1` | Untimed: each line prints `name: [CONV.NATIVE] ...`, the plan the native convolution makes of the call whatever the line's `algo`, or `name: [CONV.NATIVE] declined: <why>`. |
| `CONV_BENCH_OFFSET_IN`, `CONV_BENCH_OFFSET_WEI`, `CONV_BENCH_OFFSET_OUT` | Byte offsets (multiples of 64) of the input, filter and output from a page boundary: placement experiments. |

## Examples

The ResNet50 inputs leave `algo` empty: `ZENDNNL_CONV_ALGO` picks it.

```sh
ZENDNNL_CONV_ALGO=native ./install/benchdnn/bin/benchdnn --op=conv \
    --lowoha=true --input_file=../benchdnn/input/conv/resnet50_int8.txt
```

```
# name, n, ic, ih, iw, oc, kh, kw, sh, sw, ph, pw, dt, post, algo
r50_02_x3, 1, 64, 56, 56, 64, 3, 3, 1, 1, 1, 1, u8s8u8, relu, native
same_pad, 1, 64, 56, 56, 64, 3, 3, 2, 2, 0:1, 0:1, u8s8u8, relu, native
dilated, 1, 256, 28, 28, 256, 3, 3, 1, 1, 2, 2, bf16, none, native, , , , , dil=2
grouped, 1, 128, 56, 56, 128, 3, 3, 1, 1, 1, 1, bf16, relu, reference, , , , , groups=32
dw, 1, 96, 112, 112, 96, 3, 3, 1, 1, 1, 1, bf16, relu, onednn, , , , , depthwise=1
```

`input/conv/` holds ResNet50's convolutions, as PT2E fuses them, for
`u8s8u8` and `bf16`.
