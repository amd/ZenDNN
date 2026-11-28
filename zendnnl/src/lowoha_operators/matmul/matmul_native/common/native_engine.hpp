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

#ifndef MATMUL_NATIVE_COMMON_NATIVE_ENGINE_HPP
#define MATMUL_NATIVE_COMMON_NATIVE_ENGINE_HPP

#include <cstdint>
#include <iterator>

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

// The engines the kernels of a family run on, and what a machine gives of
// each.  Every name table is indexed by its enum.

/// vec multiplies into vector registers; accel into the accumulators of a
/// matrix unit outside them.
enum class native_engine_t : uint8_t { vec, accel };

inline constexpr const char *kNativeEngineNames[] = {"vec", "accel"};

/// Where the kernels of a family hold their sums during the K loop.
enum class native_acc_home_t : uint8_t { regs, tiles };

inline constexpr const char *kNativeAccHomeNames[] = {"regs", "tiles"};

/// The rows a kernel call leaves for its finish, ld elements apart: f32
/// sums, which the epilogue finishes (apply_epilogue_tile), or exact int32
/// sums, which the per-channel INT8 kernel finishes when called with no K
/// quads (finish_int8_channel_tile).  The int32 sums are those of the
/// per-channel INT8 kernels: over K of u(a) * w, with u(a) = a + 128 for an
/// s8 source and a for a u8 one, whose offset the finish takes off with the
/// zero-point term over the weight's column sums.  The f32 sums of a group
/// route are, in a per-group call, the sum over the groups of each group's
/// exact sum times its source and weight scales, in the order
/// native_int8_call_t::scheme states, which the epilogue finishes; in a
/// call whose weight scales apply after the groups
/// (native_int8_call_t::scales_after_groups), the sum of the groups taken
/// with unit weight scales and, over an s4 weight, unit source scales,
/// which finish_int8_tile_after_groups finishes before the epilogue.  The
/// kernels of every engine of a route leave the same rows with the same
/// values, so the finish, and with it the result bits, is the route's
/// whatever engine computed the sums.
enum class native_rows_t : uint8_t { f32, i32 };

inline constexpr const char *kNativeRowsNames[] = {"f32", "i32"};

/// The operand types an accel engine multiplies; a set of them is a mask of
/// native_accel_op_bit.  scaled: the products of block-scaled operands.
enum class native_accel_op_t : uint8_t {
    int8,
    bf16,
    f16,
    f32,
    int4,
    fp8,
    fp4,
    scaled
};

inline constexpr const char *kNativeAccelOpNames[]
        = {"int8", "bf16", "f16", "f32", "int4", "fp8", "fp4", "scaled"};

inline constexpr int kNativeAccelOps = 8;

constexpr uint32_t native_accel_op_bit(native_accel_op_t op) {
    return 1u << static_cast<unsigned>(op);
}

/// What the CPU and the OS give of the accel engine, from detection at run
/// time only: no field is ever a constant of a machine.  version 0: no such
/// engine.
struct native_accel_caps_t {
    uint8_t version = 0;
    uint32_t ops = 0; ///< a mask of native_accel_op_bit
    uint8_t tiles = 0; ///< accumulators of one thread
    uint8_t tile_rows = 0; ///< rows of one accumulator
    uint16_t row_bytes = 0; ///< bytes of one accumulator row
    uint8_t scale_groups = 0; ///< groups per side of the block-scale state
    bool os_ready = false; ///< the process may use the state
    /// K values of a row that one step of op sums into each accumulator
    /// element, by native_accel_op_t; 0 for an op the engine lacks.
    uint8_t op_k[kNativeAccelOps] = {};

    /// The engine exists and the process may run its kernels.
    constexpr bool present() const { return version != 0 && os_ready; }
};

/// The cost model's terms of the accel engine: a part of the model a plan
/// prices with, beside its UarchParams (native_plan_accel and
/// native_model_accel next to native_plan_uarch and native_model_uarch).
/// Zero unless a machine's own probe sets them, as items of the machine
/// model (apply_native_uarch): ZENDNNL_MATMUL_NATIVE_UARCH, or a version 3
/// tuning file's model.  While any is 0 the engine is not priced, and the
/// built-in planner takes none of its plans.
struct native_accel_terms_t {
    /// Accumulator updates a cycle, per op (native_accel_op_t).
    double rate[kNativeAccelOps] = {};
    /// Cycles from one update of an accumulator to the next that reads it.
    int latency = 0;
    /// Cycles to move one accumulator row into the rows of the finish.
    int drain = 0;
    /// Cycles per KiB of the source the panel preparation writes.
    int panel = 0;
    /// Cycles of one thread's session of a call (configure and release).
    int session = 0;
    /// Percent of a core's rate each of two threads of the core keeps.
    int smt_pct = 0;

    constexpr bool priced() const {
        return latency > 0 && drain > 0 && panel > 0 && session > 0
                && smt_pct > 0;
    }
};

/// The engine a plan runs on and, on the accel engine, its grid of
/// accumulators per kernel call (native_plan_t::engine).
struct native_plan_engine_t {
    native_engine_t id; ///< the family's (native_family_engine)
    uint8_t tile_mt; ///< accumulators down a call's rows; 0 for vec
    uint8_t tile_nt; ///< accumulators across its columns; 0 for vec
};
static_assert(native_engine_t {} == native_engine_t::vec,
        "a zero plan engine is the vector engine");

static_assert(std::size(kNativeEngineNames) == 2
                && std::size(kNativeAccHomeNames) == 2
                && std::size(kNativeRowsNames) == 2
                && std::size(kNativeAccelOpNames) == kNativeAccelOps,
        "a name per value");

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_COMMON_NATIVE_ENGINE_HPP
