/*******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 ******************************************************************************/

#include "lowoha_operators/matmul/matmul_native/common/native_bmm_pack_arena.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <mutex>
#include <utility>

#include "common/zendnnl_global.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

namespace {

constexpr size_t kAlignment = 64;
constexpr size_t kMaxIdleArenas = 32;

struct idle_arena_t {
    void *data = nullptr;
    size_t capacity = 0;
};

struct arena_pool_t {
    std::mutex mutex;
    std::array<idle_arena_t, kMaxIdleArenas> idle {};
    size_t idle_count = 0;
    size_t idle_bytes = 0;
    uint64_t allocations = 0;
    uint64_t generation = 1;
};

arena_pool_t &pool() {
    // Calls and exit hooks may run after static destruction starts.
    static auto *state = new arena_pool_t;
    return *state;
}

size_t aligned_bytes(size_t bytes) {
    if (bytes == 0 || bytes > std::numeric_limits<size_t>::max() - 63) return 0;
    return (bytes + 63) & ~size_t {63};
}

void free_arena(void *data) {
    if (data != nullptr) zendnnl_aligned_free(data);
}

} // namespace

native_bmm_pack_arena_t::native_bmm_pack_arena_t(
        void *data, size_t capacity, uint64_t generation) noexcept
    : data_(data), capacity_(capacity), generation_(generation) {}

native_bmm_pack_arena_t::~native_bmm_pack_arena_t() {
    release();
}

native_bmm_pack_arena_t::native_bmm_pack_arena_t(
        native_bmm_pack_arena_t &&other) noexcept
    : data_(std::exchange(other.data_, nullptr))
    , capacity_(std::exchange(other.capacity_, 0))
    , generation_(std::exchange(other.generation_, 0)) {}

native_bmm_pack_arena_t &native_bmm_pack_arena_t::operator=(
        native_bmm_pack_arena_t &&other) noexcept {
    if (this == &other) return *this;
    release();
    data_ = std::exchange(other.data_, nullptr);
    capacity_ = std::exchange(other.capacity_, 0);
    generation_ = std::exchange(other.generation_, 0);
    return *this;
}

void native_bmm_pack_arena_t::release() noexcept {
    if (data_ == nullptr) return;
    arena_pool_t &state = pool();
    bool keep = false;
    std::array<void *, kMaxIdleArenas> evicted {};
    size_t evicted_count = 0;
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        keep = generation_ == state.generation
                && capacity_ <= kNativeBmmPackArenaRetainedBytes;
        while (keep
                && (state.idle_count >= kMaxIdleArenas
                        || state.idle_bytes > kNativeBmmPackArenaRetainedBytes
                                        - capacity_)) {
            size_t smallest = 0;
            for (size_t i = 1; i < state.idle_count; ++i)
                if (state.idle[i].capacity < state.idle[smallest].capacity)
                    smallest = i;
            if (state.idle_count == 0
                    || capacity_ <= state.idle[smallest].capacity) {
                keep = false;
                break;
            }
            evicted[evicted_count++] = state.idle[smallest].data;
            state.idle_bytes -= state.idle[smallest].capacity;
            state.idle[smallest] = state.idle[--state.idle_count];
        }
        if (keep) {
            state.idle[state.idle_count++] = {data_, capacity_};
            state.idle_bytes += capacity_;
        }
    }
    for (size_t i = 0; i < evicted_count; ++i)
        free_arena(evicted[i]);
    if (!keep) free_arena(data_);
    data_ = nullptr;
    capacity_ = 0;
    generation_ = 0;
}

native_bmm_pack_arena_t acquire_native_bmm_pack_arena(size_t bytes) {
    bytes = aligned_bytes(bytes);
    if (bytes == 0) return {};
    arena_pool_t &state = pool();
    uint64_t generation;
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        generation = state.generation;
        size_t best = state.idle_count;
        for (size_t i = 0; i < state.idle_count; ++i)
            if (state.idle[i].capacity >= bytes
                    && (best == state.idle_count
                            || state.idle[i].capacity
                                    < state.idle[best].capacity))
                best = i;
        if (best != state.idle_count) {
            native_bmm_pack_arena_t lease(state.idle[best].data,
                    state.idle[best].capacity, generation);
            state.idle_bytes -= state.idle[best].capacity;
            state.idle[best] = state.idle[--state.idle_count];
            return lease;
        }
    }
    void *data = zendnnl_aligned_alloc(kAlignment, bytes);
    if (data == nullptr) return {};
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        ++state.allocations;
        generation = state.generation;
    }
    return native_bmm_pack_arena_t(data, bytes, generation);
}

void release_native_bmm_pack_arenas() {
    arena_pool_t &state = pool();
    std::array<idle_arena_t, kMaxIdleArenas> idle {};
    size_t count = 0;
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        ++state.generation;
        state.idle_bytes = 0;
        count = state.idle_count;
        std::copy_n(state.idle.begin(), count, idle.begin());
        state.idle_count = 0;
    }
    for (size_t i = 0; i < count; ++i)
        free_arena(idle[i].data);
}

native_bmm_pack_arena_stats_t native_bmm_pack_arena_stats() {
    arena_pool_t &state = pool();
    std::lock_guard<std::mutex> lock(state.mutex);
    return {state.idle_bytes, state.idle_count, state.allocations,
            state.generation};
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
