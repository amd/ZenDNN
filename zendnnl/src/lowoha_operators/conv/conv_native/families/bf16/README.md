# `families/bf16/`

The BF16 family of the native convolution: a bf16 input over a bf16 filter,
f32 sums, outputs of bf16 or f32. Its facts are its rows of the core's tables
(`common/conv_native_families.hpp`: `kConvFamilies`, `kConvFamilyEngines`,
`kConvRoutes` and its rows; the bf16 format of `common/conv_native_format.hpp`;
its entries of `kernel/conv_native_registry.hpp`); its steps are here.

| File | The steps of the core it gives |
|---|---|
| `bf16_exec.hpp` | The looper's (`conv_bf16_exec_t`): the staging of the input, zeros in the padding; the batch-reduce call of the convolution's BF16 kernels; the per-tap call of the native BRGEMM's BF16 kernel. It has no column sums and no weight scales. |
| `bf16_call.hpp` | The call's (`conv_bf16_call()`): no quantization, and a bias of the input's type where a call reaches the native convolution without a bias type (`conv_direct` gives one first, the input's). |
| `bf16_plan.hpp` | The planner's (`conv_bf16_family_plan()`): tiles of 64 columns over two blocks or more, its family's wide tile. |

The looper runs the family on `execute<conv_bf16_exec_t>`, the call and the
planner take its rows from their tables of the modules. The kernels' calls
are inlined into the looper's instantiation and take the values of each call
in place; the staging is out of line.

Tests: `Sweep/ConvNativeBf16`, `Chains/ConvNativeChain` and the BF16 cases of
`ConvNative` and `ConvNativeFamilies`. The tuner's module is
`tools/native_conv_tuning/families/bf16.py`.
