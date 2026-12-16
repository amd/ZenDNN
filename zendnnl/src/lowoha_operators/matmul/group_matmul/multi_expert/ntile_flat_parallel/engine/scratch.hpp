/*******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *******************************************************************************/

/// The engine's scratch, one per calling thread: a call's row blocks, runs and
/// units, and its source, intermediate and staging rows.

#ifndef ZENDNNL_GROUP_MATMUL_NTILE_FLAT_PARALLEL_ENGINE_SCRATCH_HPP
#define ZENDNNL_GROUP_MATMUL_NTILE_FLAT_PARALLEL_ENGINE_SCRATCH_HPP

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>
#include <type_traits>

#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/engine/source.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/ntile_flat_parallel.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/pack/nr32_pack.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace ntile_flat_parallel {
namespace detail {

/// Rows [row, row + rows) of expert `e`, at most kDecodeMaxM.
struct row_block_t {
    int e;
    int row;
    int rows;
};

/// Blocks [block, block + blocks) of one expert, `rows` rows in all, cut
/// into row runs [run, run + runs): a decode call's group is one block.
struct block_group_t {
    int block;
    int blocks;
    int rows;
    int run = 0;
    int runs = 0;
};

/// Blocks [block, block + blocks) of one group: the rows a unit covers and
/// that a W2 unit waits for.
struct row_run_t {
    int block;
    int blocks;
};

/// Columns [col, col + width) of row runs [run, run + runs) of one group.
struct unit_t {
    int run; // index into the call's row runs
    int runs;
    int col;
    int width;
};

/// A shared unit's progress, on a cache line of its own: the threads that
/// share the unit write it once a chunk, and no other unit's threads.
struct alignas(64) unit_progress_t {
    /// The column, from the unit's first, of the next chunk a thread takes.
    std::atomic<int> col_next {0};
    /// The chunks not yet done.
    std::atomic<int> chunks_left {0};
};

/// The calling thread's buffers, grown to its largest call.
struct scratch_t {
    std::vector<int> offset, fill, row_token, row_of;
    std::vector<row_block_t> blocks;
    std::vector<block_group_t> groups;
    std::vector<row_run_t> runs;
    std::vector<const void *> row_ptrs;
    /// Source rows: a routed call's tokens' s8 rows, each projection's rows
    /// by row of the call (gathered, quantized or copied), and W2's,
    /// quantized from Op1's.
    source_rows tok, src13, src2;
    /// Op1's rows a call keeps (a routed call's, and a grouped call's that
    /// writes no `dst`), a routed call's staging rows, and a row of zeros for
    /// its slots whose expert is not resident: bytes of the call's output
    /// type.
    std::vector<uint8_t> inter, stage, zero_row;
    std::vector<unit_t> queue, planned;
    std::vector<std::atomic<int>> left, ready, gather_next, gather_done;
    std::vector<std::atomic<uint8_t>> claimed;
    /// A shared queue's units' progress.
    std::vector<unit_progress_t> progress;
    /// A grouped call's packs, by operation.
    std::vector<const nr32::packed_expert *> packs13, packs2;
    /// Each projection's biases under its destination scale and zero point,
    /// f32 rows (`affine_bias_row`): a grouped call's by operation, a routed
    /// call's by expert with rows (`bias_experts`, each expert's index there
    /// in `bias_row`), or one row for all of them without a bias.
    std::vector<float> bias13, bias2;
    std::vector<int> bias_experts, bias_row;
    /// A grouped call's operations' destination scales and zero points.
    std::vector<dst_affine> dst13;

    /// Bytes every vector above keeps.
    size_t bytes() const {
        const auto kept = [](const auto &v) {
            return v.capacity()
                    * sizeof(typename std::decay_t<decltype(v)>::value_type);
        };
        return kept(offset) + kept(fill) + kept(row_token) + kept(row_of)
                + kept(blocks) + kept(groups) + kept(runs) + kept(row_ptrs)
                + tok.bytes() + src13.bytes() + src2.bytes() + kept(inter)
                + kept(stage) + kept(zero_row) + kept(queue) + kept(planned)
                + kept(left) + kept(ready) + kept(gather_next)
                + kept(gather_done) + kept(claimed) + kept(progress)
                + kept(packs13) + kept(packs2) + kept(bias13) + kept(bias2)
                + kept(bias_experts) + kept(bias_row) + kept(dst13);
    }
};

scratch_t &scratch();

/// Grow-only sizing: every live element is written before it is read.
template <typename T>
void grow(std::vector<T> &v, const size_t n) {
    if (v.size() < n) { v.resize(n); }
}

} // namespace detail
} // namespace ntile_flat_parallel
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // ZENDNNL_GROUP_MATMUL_NTILE_FLAT_PARALLEL_ENGINE_SCRATCH_HPP
