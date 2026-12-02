/*******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 ******************************************************************************/

#ifndef MATMUL_NATIVE_COMMON_NATIVE_BMM_PACK_ARENA_HPP
#define MATMUL_NATIVE_COMMON_NATIVE_BMM_PACK_ARENA_HPP

#include <cstddef>
#include <cstdint>

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// Total idle native-BMM pack storage retained process-wide.
inline constexpr size_t kNativeBmmPackArenaRetainedBytes = size_t {256} << 20;

/// A call's exclusive lease of a reusable aligned pack arena.
class native_bmm_pack_arena_t final {
public:
    native_bmm_pack_arena_t() = default;
    ~native_bmm_pack_arena_t();
    native_bmm_pack_arena_t(native_bmm_pack_arena_t &&other) noexcept;
    native_bmm_pack_arena_t &operator=(
            native_bmm_pack_arena_t &&other) noexcept;
    native_bmm_pack_arena_t(const native_bmm_pack_arena_t &) = delete;
    native_bmm_pack_arena_t &operator=(const native_bmm_pack_arena_t &)
            = delete;

    void *data() const noexcept { return data_; }
    size_t capacity() const noexcept { return capacity_; }
    explicit operator bool() const noexcept { return data_ != nullptr; }

private:
    friend native_bmm_pack_arena_t acquire_native_bmm_pack_arena(size_t);
    native_bmm_pack_arena_t(
            void *data, size_t capacity, uint64_t generation) noexcept;
    void release() noexcept;

    void *data_ = nullptr;
    size_t capacity_ = 0;
    uint64_t generation_ = 0;
};

/// At least bytes reusable bytes, or an empty lease on overflow/allocation
/// failure. Leases above the idle-retention bound remain call-local.
native_bmm_pack_arena_t acquire_native_bmm_pack_arena(size_t bytes);

/// Frees every idle arena and advances the generation. Active leases remain
/// valid and free themselves instead of returning after this call.
void release_native_bmm_pack_arenas();

struct native_bmm_pack_arena_stats_t {
    size_t idle_bytes = 0;
    size_t idle_arenas = 0;
    uint64_t allocations = 0;
    uint64_t generation = 0;
};

/// Test/diagnostic snapshot; no state is changed.
native_bmm_pack_arena_stats_t native_bmm_pack_arena_stats();

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif
