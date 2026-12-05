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

#ifndef LOWOHA_CONV_NATIVE_REGISTRY_HPP
#define LOWOHA_CONV_NATIVE_REGISTRY_HPP

#include <cstddef>
#include <cstdint>
#include <iterator>

#include "lowoha_operators/conv/conv_native/common/conv_native_families.hpp"

namespace zendnnl {
namespace lowoha {
namespace conv {
namespace native {

// The kernels of the native convolution, as the native BRGEMM's registry
// describes its own (matmul_native/brgemm/kernel/native_kernel_registry.hpp):
// what the kernels of a family and kind offer at each tile width, which
// bounds the plans' tiles.  The kernels of a further family or engine add
// their entries, which conv_kernels_agree checks against the family tables
// and a test against the kernels' selection.

/// Pixels of the largest tile of the batch-reduce kernels: of 32 channels,
/// and of 64 (two blocks).
inline constexpr int kConvMaxMr = 12;
inline constexpr int kConvMaxMrWide = 6;

/// How a tile sums its filter taps.
enum class conv_kernel_kind_t : uint8_t {
    /// One call of the native matmul kernel per tap, the sums carried through
    /// memory between them.
    per_tap,
    /// One batch-reduce call over every tap, the sums in registers.
    brgemm,
};

inline constexpr const char *kConvKernelKindNames[] = {"per_tap", "brgemm"};

inline const char *conv_kernel_name(conv_kernel_kind_t k) {
    return kConvKernelKindNames[static_cast<size_t>(k)];
}

/// What the kernels of one family and kind offer at one tile width: their
/// engine, the tile's columns, the row counts 1 .. max_mr each of which has
/// a kernel, and on the accel engine the grid of accumulators of one call,
/// rows by columns (0 for vec).  An accel entry's columns and rows are 0:
/// its tile is its grid's on the machine (conv_plan_misfit).
struct conv_kernel_caps_t {
    conv_family_t family;
    conv_kernel_kind_t kind;
    matmul::native::native_engine_t engine;
    uint8_t tile_mt;
    uint8_t tile_nt;
    int nr;
    int max_mr;
};

/// per_tap: the native BRGEMM's micro-kernels of 32 columns
/// (select_native_int8_ukernel, select_bf16_brgemm_tall_kernel); brgemm: the
/// convolution's own (select_conv_int8_kernel, select_conv_bf16_kernel), of
/// 32 columns and of 64 over two blocks.
inline constexpr conv_kernel_caps_t kConvKernels[] = {
        {conv_family_t::bf16, conv_kernel_kind_t::per_tap,
                matmul::native::native_engine_t::vec, 0, 0, 32, kConvMaxMr},
        {conv_family_t::bf16, conv_kernel_kind_t::brgemm,
                matmul::native::native_engine_t::vec, 0, 0, 32, kConvMaxMr},
        {conv_family_t::bf16, conv_kernel_kind_t::brgemm,
                matmul::native::native_engine_t::vec, 0, 0, 64, kConvMaxMrWide},
        {conv_family_t::int8, conv_kernel_kind_t::per_tap,
                matmul::native::native_engine_t::vec, 0, 0, 32, kConvMaxMr},
        {conv_family_t::int8, conv_kernel_kind_t::brgemm,
                matmul::native::native_engine_t::vec, 0, 0, 32, kConvMaxMr},
        {conv_family_t::int8, conv_kernel_kind_t::brgemm,
                matmul::native::native_engine_t::vec, 0, 0, 64, kConvMaxMrWide},
};

/// The kernels of family f and kind k at nr columns among the n kernel
/// entries at entries; nullptr when none.
constexpr const conv_kernel_caps_t *conv_kernel_caps_in(
        const conv_kernel_caps_t *entries, size_t n, conv_family_t f,
        conv_kernel_kind_t k, int nr) {
    for (size_t i = 0; i < n; ++i)
        if (entries[i].family == f && entries[i].kind == k
                && entries[i].nr == nr)
            return &entries[i];
    return nullptr;
}

/// The kernels of family f and kind k at nr columns; nullptr when none.
constexpr const conv_kernel_caps_t *conv_kernel_caps(
        conv_family_t f, conv_kernel_kind_t k, int nr) {
    return conv_kernel_caps_in(kConvKernels, std::size(kConvKernels), f, k, nr);
}

/// The most rows of a kernel at nr columns, over every family and kind; 0
/// when none has nr columns.
constexpr int conv_kernels_max_mr(int nr) {
    int mr = 0;
    for (const conv_kernel_caps_t &c : kConvKernels)
        if (c.nr == nr && c.max_mr > mr) mr = c.max_mr;
    return mr;
}

/// Every entry of a family of the tables and of its engine: a vec entry of
/// no grid, of whole blocks up to two and of a row at least; an accel entry
/// of a grid, its columns and rows 0; one per family, kind, width and grid.
/// Every vec family has kernels of each kind at one block, and batch-reduce
/// kernels at its wide tile.
constexpr bool conv_kernels_agree() {
    if (std::size(kConvKernelKindNames) != 2) return false;
    for (size_t i = 0; i < std::size(kConvKernels); ++i) {
        const conv_kernel_caps_t &c = kConvKernels[i];
        const bool vec = c.engine == matmul::native::native_engine_t::vec;
        if (static_cast<size_t>(c.family) >= kConvFamilyCount
                || static_cast<size_t>(c.kind)
                        >= std::size(kConvKernelKindNames)
                || c.engine != conv_family_engine(c.family).engine
                || (vec ? c.tile_mt != 0 || c.tile_nt != 0
                        : c.tile_mt < 1 || c.tile_nt < 1))
            return false;
        if (vec ? (c.nr != kConvBlockN && c.nr != 2 * kConvBlockN)
                                || c.max_mr < 1
                : c.nr != 0 || c.max_mr != 0)
            return false;
        for (size_t j = 0; j < i; ++j)
            if (kConvKernels[j].family == c.family
                    && kConvKernels[j].kind == c.kind
                    && kConvKernels[j].nr == c.nr
                    && kConvKernels[j].tile_mt == c.tile_mt
                    && kConvKernels[j].tile_nt == c.tile_nt)
                return false;
    }
    for (size_t i = 0; i < kConvFamilyCount; ++i) {
        const conv_family_desc_t &f = kConvFamilies[i];
        if (kConvFamilyEngines[i].engine
                != matmul::native::native_engine_t::vec)
            continue;
        if (conv_kernel_caps(f.id, conv_kernel_kind_t::per_tap, 32) == nullptr
                || conv_kernel_caps(f.id, conv_kernel_kind_t::brgemm, 32)
                        == nullptr
                || conv_kernel_caps(f.id, conv_kernel_kind_t::brgemm, f.wide_nr)
                        == nullptr)
            return false;
    }
    return true;
}
static_assert(conv_kernels_agree(),
        "the native convolution's kernel caps disagree with its families");

/// The kernels of family f and kind k on the grid of mt x nt accumulators
/// among the n kernel entries at entries; nullptr when none.  An accel
/// family's kernels are found by their grid, as several grids may share a
/// width (native_accel_grid).
constexpr const conv_kernel_caps_t *conv_accel_grid_in(
        const conv_kernel_caps_t *entries, size_t n, conv_family_t f,
        conv_kernel_kind_t k, int mt, int nt) {
    for (size_t i = 0; i < n; ++i)
        if (entries[i].family == f && entries[i].kind == k
                && entries[i].tile_mt == mt && entries[i].tile_nt == nt)
            return &entries[i];
    return nullptr;
}

/// conv_accel_grid_in over kConvKernels.
constexpr const conv_kernel_caps_t *conv_accel_grid(
        conv_family_t f, conv_kernel_kind_t k, int mt, int nt) {
    return conv_accel_grid_in(
            kConvKernels, std::size(kConvKernels), f, k, mt, nt);
}

/// Why a plan of family f's kernels of kind k, on engine, in tiles of mr
/// rows by nr columns, does not fit them among the n kernel entries at
/// entries, f being of family_engine; nullptr when it does.  As the native
/// BRGEMM checks a plan (validate_native_plan, native_accel_plan_misfit):
/// the engine is the family's; a vec plan has no grid, and kernels of its
/// width with its rows; an accel plan, on a machine whose accel engine
/// (accel) is present, has kernels of its family on its grid, a grid of at
/// most the accumulators a thread has (accel.tiles), its rows the grid's
/// accumulator rows (tile_mt of the engine's) and its columns the grid's
/// 32-bit sums (tile_nt of an accumulator row's).
inline const char *conv_plan_misfit_in(const conv_kernel_caps_t *entries,
        size_t n, matmul::native::native_engine_t family_engine,
        conv_family_t f, conv_kernel_kind_t k,
        const matmul::native::native_plan_engine_t &engine, int mr, int nr,
        const matmul::native::native_accel_caps_t &accel) {
    if (engine.id != family_engine)
        return "the engine is not that of the family's kernels";
    if (engine.id == matmul::native::native_engine_t::vec) {
        const conv_kernel_caps_t *c = conv_kernel_caps_in(entries, n, f, k, nr);
        if (engine.tile_mt != 0 || engine.tile_nt != 0)
            return "a vec plan has a grid of accumulators";
        if (c == nullptr || mr < 1 || mr > c->max_mr)
            return "no kernel of the plan's tile";
        return nullptr;
    }
    if (!accel.present() || engine.tile_mt < 1 || engine.tile_nt < 1)
        return "the machine does not offer the accel engine, or the plan has "
               "no grid";
    if (engine.tile_mt * engine.tile_nt > accel.tiles)
        return "the grid needs more accumulators than a thread has";
    if (conv_accel_grid_in(entries, n, f, k, engine.tile_mt, engine.tile_nt)
            == nullptr)
        return "no kernel of the family on the plan's grid";
    if (mr < 1 || nr < 1 || mr != engine.tile_mt * accel.tile_rows
            || int64_t {nr} * 4 != int64_t {engine.tile_nt} * accel.row_bytes)
        return "the tile is not the grid's rows and columns";
    return nullptr;
}

/// conv_plan_misfit_in over kConvKernels and family f's engine.
inline const char *conv_plan_misfit(conv_family_t f, conv_kernel_kind_t k,
        const matmul::native::native_plan_engine_t &engine, int mr, int nr,
        const matmul::native::native_accel_caps_t &accel) {
    return conv_plan_misfit_in(kConvKernels, std::size(kConvKernels),
            conv_family_engine(f).engine, f, k, engine, mr, nr, accel);
}

} // namespace native
} // namespace conv
} // namespace lowoha
} // namespace zendnnl

#endif // LOWOHA_CONV_NATIVE_REGISTRY_HPP
