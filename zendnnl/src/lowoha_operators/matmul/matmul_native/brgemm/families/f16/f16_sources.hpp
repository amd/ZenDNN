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

#ifndef MATMUL_NATIVE_BRGEMM_FAMILIES_F16_F16_SOURCES_HPP
#define MATMUL_NATIVE_BRGEMM_FAMILIES_F16_F16_SOURCES_HPP

#include <cstddef>
#include <cstdint>

// The F16 module's widening of a source and its pool of widened sources
// (families/f16/f16_exec.cpp), without per-call code: the release of the
// weight caches and the tests read them too.

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// Block b of the widening of an f16 source of M rows into f32 rows ld
/// apart in dst: element (m, k), src[m * lda + k] or with trans
/// src[k * lda + m], for every k below K (side at a time with trans) and
/// the block's rows m, from b * rows to that plus what is left, at most
/// rows (b below ceil_div(M, rows)).  No row index passes M, at any M an
/// int holds.  Needs the vector instructions of the F16 kernels.
void native_widen_f16_block(const uint16_t *src, int lda, bool trans, int M,
        int K, float *dst, int ld, int rows, int side, int b);

/// Buffers of widened F16 sources the process keeps for later calls at
/// most.
constexpr int kNativeF16KeptSourceSlots = 32;

/// The buffer of a call's widened F16 source, 64-byte aligned, of at least
/// the bytes take asks for: the smallest kept buffer large enough, else a
/// new one (nullptr when none can be allocated).  At scope exit it goes
/// back to the kept buffers, the smallest dropped first beyond 512 MiB, or
/// is freed: when it is larger than that, after a release, or when every
/// slot holds a buffer at least as large.  Giving it back allocates
/// nothing.
class native_f16_source_lease_t {
public:
    native_f16_source_lease_t() = default;
    native_f16_source_lease_t(const native_f16_source_lease_t &) = delete;
    native_f16_source_lease_t &operator=(const native_f16_source_lease_t &)
            = delete;
    ~native_f16_source_lease_t();

    /// The buffer, taken once per lease.
    float *take(size_t bytes);

private:
    float *buf_ = nullptr;
    size_t bytes_ = 0;
    uint64_t generation_ = 0;
};

/// Frees the buffers of widened F16 sources kept for later calls, and those
/// that calls running now hold once they return.
void release_native_f16_sources();

/// Bytes of the buffers of widened F16 sources kept for later calls.
size_t native_f16_kept_source_bytes();

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_FAMILIES_F16_F16_SOURCES_HPP
