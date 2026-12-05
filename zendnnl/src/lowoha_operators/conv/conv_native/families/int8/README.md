# `families/int8/`

The INT8 family of the native convolution: a u8 or s8 input (or an f32 input
the call quantizes to one) over an s8 filter, int32 sums, outputs of u8, s8,
f32 or bf16. Its facts are its rows of the core's tables
(`common/conv_native_families.hpp`: `kConvFamilies`, `kConvFamilyEngines`,
`kConvRoutes` and its rows; the s8 format of `common/conv_native_format.hpp`;
its entries of `kernel/conv_native_registry.hpp`); its steps are here.

| File | The steps of the core it gives |
|---|---|
| `int8_exec.hpp` | The looper's (`conv_int8_exec_t`): the staging of the input, its zero point in the padding (an f32 input quantized as it is staged); the per-channel factors, the weight scales and the finish's scales; the batch-reduce call of the convolution's INT8 kernels, with the column sums of the call's taps and the zero point plus 128 for an s8 input; the per-tap call of the native BRGEMM's INT8 micro-kernel. |
| `int8_call.hpp` | The call's (`conv_int8_call()`): the quantization of the execution's arguments (the input's scale and zero point, the weight scales, per tensor or per channel), and an f32 bias where a call reaches the native convolution without a bias type (`conv_direct` gives one first, f32 for INT8). |
| `int8_plan.hpp` | The planner's (`conv_int8_family_plan()`): tiles of 64 columns over two blocks or more. |

The looper runs the family on `execute<conv_int8_exec_t>`, the call and the
planner take its rows from their tables of the modules, each checked at
compile time to hold a row per family in the families' order. The kernels'
calls are inlined into the looper's instantiation and take the values of each
call in place; the staging is out of line.

Tests: `Sweep/ConvNativeInt8`, `Chains/ConvNativeChain`, `ConvQuantizeInput`
and the INT8 cases of `ConvNative` and `ConvNativeFamilies`. The tuner's
module is `tools/native_conv_tuning/families/int8.py` (its benchdnn types and
the tiles the search tries).
