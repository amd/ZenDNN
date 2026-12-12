/*******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 ******************************************************************************/

#ifndef LOWOHA_CONV_NATIVE_PLANNER_HPP
#define LOWOHA_CONV_NATIVE_PLANNER_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include "common/data_types.hpp"
#include "lowoha_operators/conv/conv_native/common/conv_native_format.hpp"
#include "lowoha_operators/conv/conv_native/kernel/conv_native_registry.hpp"

namespace zendnnl {
namespace lowoha {
namespace conv {
namespace native {

using zendnnl::common::data_type_t;

/// A native convolution, as the plan sees it.
struct conv_problem_t {
    conv_family_t family = conv_family_t::bf16;
    bool src_signed = false; ///< An s8 input (int8)
    data_type_t dst_dt = data_type_t::f32;
    int64_t n = 0, ih = 0, iw = 0, ic = 0;
    int64_t oh = 0, ow = 0, oc = 0;
    int64_t kh = 0, kw = 0;
    int64_t sh = 1, sw = 1, dh = 1, dw = 1;
    int64_t pt = 0, pl = 0, pb = 0, pr = 0;
    /// The packed filter's: one segment per filter row (conv_pack_geom_t).
    bool fold_kw = false;
    int64_t ic_pad = 0;
    int threads = 1;
    /// Bytes of an input element as the call reads it (an f32 input the call
    /// quantizes: 4), and of an element of the other operands of the
    /// output's shape it reads (binary_add, binary_mul; a sum reads the
    /// output itself; 0 for none).
    int64_t src_bytes = 1;
    int64_t operand_bytes = 0;
    /// The kernels fuse the call's post-ops (conv_fuse_epilogue: a residual
    /// add or sum, then relu), whose rows the plan may stream.
    bool fuses = false;
};

/// How a plan runs through the output pixels.
enum class conv_mode_t : uint8_t {
    /// Tiles inside one output row; unstaged, a tile's pixels share their
    /// taps (the border pixels of a row take tiles of their own).
    rows,
    /// Staged at stride 1: the pixels of an image run across rows of the
    /// staged width, kw - 1 columns per row computed and not stored.
    flat,
    /// A 1x1 convolution of stride 1 and no padding: the pixels of every
    /// image run as one matrix.
    gemm,
};

inline const char *conv_mode_name(conv_mode_t m) {
    return m == conv_mode_t::rows    ? "rows"
            : m == conv_mode_t::flat ? "flat"
                                     : "gemm";
}

/// How the convolution runs. The output pixels split into items: one of
/// row_chunks runs of the columns of row_group rows (rows), or chunk_pixels
/// pixels (gemm; flat: of one image). In rows, the rows of an item run row
/// by row, but a border column narrower than the group (its pixels' taps
/// along the width cut by the padding) runs down the group's rows of one
/// class at once, so its pixels fill whole tiles. The threads form a grid of oc_threads by T / oc_threads:
/// thread t takes the (t % oc_threads)-th share of the blocks of 32 output
/// channels and the (t / oc_threads)-th contiguous share of the items, so
/// that neighbouring threads (one L3 domain) cover one region of the output
/// and read the input the previous layer's same region wrote. A thread runs
/// its blocks oc_blocks at a time (a chunk its L2 keeps), each over all its
/// items; inside an item, tiles of up to mr pixels run inside each block, or
/// with tiles_outer every block of the chunk inside each tile.
struct conv_plan_t {
    conv_kernel_kind_t kernel = conv_kernel_kind_t::brgemm;
    conv_mode_t mode = conv_mode_t::rows;
    /// The input is first copied with its padding and ic_pad channels, so
    /// every tile takes every tap: always for fold_kw and IC not a multiple
    /// of v, and where the copy costs less than the border tiles.
    bool staged = false;
    bool tiles_outer = false;
    /// Columns per tile: 32 (one block) or 64 (two; kernel brgemm only).
    int nr = 32;
    int mr = 12;
    /// The engine of the plan's kernels and, on the accel engine, their grid
    /// of accumulators per call (conv_kernel_caps_t): in the bytes the
    /// alignment leaves after mr, so that the fields the looper reads keep
    /// their offsets.
    matmul::native::native_plan_engine_t engine {};
    int64_t oc_threads = 1;
    int64_t oc_blocks = 1;
    int64_t row_group = 1;
    int64_t row_chunks = 1;
    int64_t chunk_pixels = 0;
    int64_t items = 0;
    int threads = 1;
    /// The whole 64-byte aligned rows of a bf16 output the fused epilogue
    /// writes are streaming stores, which bypass the caches: on the
    /// batch-reduce kernels, for a chain they fuse (conv_problem_t::fuses),
    /// where the call's input, output and operands exceed the L3 of its
    /// threads (conv_native_team_l3_bytes).
    bool stream = false;
    const char *source = "heuristic";
};
static_assert(
        offsetof(conv_plan_t, engine) == offsetof(conv_plan_t, mr) + sizeof(int)
                && offsetof(conv_plan_t, oc_threads)
                        == (offsetof(conv_plan_t, mr) + sizeof(int)
                                   + alignof(int64_t) - 1)
                                / alignof(int64_t) * alignof(int64_t),
        "the plan's engine lies in the bytes after mr, the other fields at "
        "their offsets");

/// Rows and columns of p's staged input, and the pixels of one image a flat
/// plan runs: (OH - 1) * staged columns + OW.
int64_t conv_staged_rows(const conv_problem_t &p);
int64_t conv_staged_cols(const conv_problem_t &p);
int64_t conv_flat_pixels(const conv_problem_t &p);

/// The tuning file's format and version (ZENDNNL_CONV_NATIVE_TUNING_FILE): a
/// version 2 file applies where its hardware block holds, by the native
/// BRGEMM's rule; a version 1 file, whose block is not checked, is still
/// read.
inline constexpr const char *kConvTuningFormat = "zendnnl-native-conv-tuning";
inline constexpr int64_t kConvTuningVersion = 2;
inline constexpr int64_t kConvTuningUncheckedVersion = 1;

/// The plan of p, from the plan cache, or on a miss the heuristic's with the
/// fields of the first entry of the tuning file p matches, under those
/// ZENDNNL_CONV_NATIVE_CONFIG sets (the plan's source: heuristic, tuned,
/// override or tuned+override); created, when given, says whether it was a
/// miss.
///
/// ZENDNNL_CONV_NATIVE_TUNING_FILE is a regular JSON file within the native
/// BRGEMM's limits (matmul::native::native_tuning_text: at most 64 MiB, 128
/// levels of nesting and 2^21 values), of format
/// "zendnnl-native-conv-tuning", version 2 (it applies where its "hardware"
/// block holds, the native BRGEMM's rule) or 1 (its block is not checked),
/// whose "entries" array holds objects of a "match" object (match keys of
/// conv_native_tuning_schema to their values: the names a call has for
/// family, src and dst; for the others an integer, a list of them or an
/// object of "min" and "max", of int64_t; a key it lacks takes any value), a
/// "config" string of ZENDNNL_CONV_NATIVE_CONFIG clauses, and an optional
/// "id" the warnings name. Another file is ignored with a warning, and so is
/// an entry of another match, without a config string or whose config sets
/// no key; the first 65536 entries are read, and the first 16 warnings of
/// its entries logged.
///
/// ZENDNNL_CONV_NATIVE_CONFIG is key=value clauses joined by ':' or ',':
/// kernel (per_tap or brgemm), mode (rows, flat or gemm, where the problem
/// allows it: flat needs stride 1 along both axes, gemm a 1x1 filter of
/// stride 1 and no padding, unstaged), staged (0 or 1; 0 only where the
/// problem need not stage), tiles_outer (0 or 1), stream (0 or 1; 1 only
/// for a bf16 output on the brgemm kernels, of post-ops they fuse), nr (32
/// or 64), mr (1 .. 12;
/// at most 6 at nr 64), oc_threads (a divisor of the threads), and
/// oc_blocks, row_group, row_chunks and chunk_pixels (at least 1; each at
/// most what the problem holds); and the heuristic's constants:
/// units_per_thread (items a thread aims for, 1 .. 2^20), stage_max_ow (the
/// widest padded output a small one stages, 0 .. 2^20), tiles_outer_kib (a
/// group's filter that runs tiles outer, 1 .. 2^20), grid_gain_pct (0 ..
/// 100, the gain of the cost model that takes another grid) and
/// chunk_src_kib (a gemm chunk's source, 1 .. 2^20). A clause of another key,
/// or of a value out of range, and an oc_threads that does not divide the
/// threads, are ignored with a warning, and a mode the problem does not allow
/// (gemm under a staged=1 of either source too) is ignored: the matching
/// tuning entry's value of the key then stands.
conv_plan_t conv_native_plan(const conv_problem_t &p, bool *created = nullptr);

/// Reads ZENDNNL_CONV_NATIVE_CONFIG, ZENDNNL_CONV_NATIVE_UARCH and
/// ZENDNNL_CONV_NATIVE_TUNING_FILE again (each is read once, by the first
/// plan) and drops the cached plans.  ZENDNNL_MATMUL_NATIVE_UARCH, under
/// them, is read once a process.
void conv_native_reload_config();

/// The modeled microseconds of plan over p: the busiest thread's tiles (dot
/// products at the slower of the dot and load ports, the filter from L2
/// when a thread's chunk outgrows L1, a fixed cost per tile), plus the
/// parallel region and the staging copy. It ranks candidate plans. Its
/// machine terms are ZENDNNL_CONV_NATIVE_UARCH's items (comma separated
/// name=value: ghz, int8_ipc, bf16_ipc, loads_per_cycle, l2_bytes_per_cycle,
/// copy_bytes_per_cycle, src_bytes_per_cycle, tile_cycles, fork_us,
/// barrier_us, stage_remote, chunk_l1_kib, filter_l1_kib), over the dot
/// products a cycle of ZENDNNL_MATMUL_NATIVE_UARCH's int8 and bf16 paths,
/// over defaults of Zen 4 and Zen 5 class cores; it is calibrated to no
/// machine by default.  Its accel_* items set the accel engine's terms over
/// ZENDNNL_MATMUL_NATIVE_UARCH's (the schema's uarch_accel_keys), which no
/// plan of today reads.
double conv_native_plan_cost(const conv_problem_t &p, const conv_plan_t &plan);

/// The planner's tuning schema as JSON: the config keys and their values,
/// the cost model's terms (their bounds, defaults and values here), the
/// match keys, the fields of the [CONV.NATIVE] line and this machine's cache
/// sizes, which tools/native_conv_tuning reads.
std::string conv_native_tuning_schema();

/// One log line of the plan of p.
std::string conv_native_plan_line(
        const conv_problem_t &p, const conv_plan_t &plan);

/// The L3 a team of threads threads spans, against which the plan weighs a
/// call's bytes for its stream: one domain per domain's cores of the cores
/// the team runs on, as the native BRGEMM plans a team (native_team_uarch,
/// the process's CPU set where it is read); 0 where the CPU reports no L3.
int64_t conv_native_team_l3_bytes(int threads);

} // namespace native
} // namespace conv
} // namespace lowoha
} // namespace zendnnl

#endif // LOWOHA_CONV_NATIVE_PLANNER_HPP
