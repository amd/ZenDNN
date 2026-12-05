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

#ifndef LOWOHA_CONV_NATIVE_FAMILIES_HPP
#define LOWOHA_CONV_NATIVE_FAMILIES_HPP

#include <cstddef>
#include <cstdint>
#include <iterator>

#include "common/data_types.hpp"
#include "lowoha_operators/conv/conv_native/common/conv_native_format.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/int8/native_int8_ukernel.hpp"
#include "lowoha_operators/matmul/matmul_native/common/cost_model.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_engine.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_format.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_hw.hpp"

namespace zendnnl {
namespace lowoha {
namespace conv {
namespace native {

// The families and routes of the native convolution, as tables in the shape
// of the native BRGEMM's (matmul_native/common/native_format.hpp): a family
// is how the kernels multiply, a route a family over the outputs its calls
// write, and how a family's kernels run is a table parallel to the
// families'.  The planner, the packer and the refusals read a family's facts
// from its row, so that a further family is a row of each table and kernels
// of its own; conv_tables_agree checks the tables at compile time.

/// The bit of type t in a set of types; 0 for a type past the set's bits,
/// which no set holds.
constexpr uint32_t conv_type_bit(data_type_t t) {
    const unsigned v = static_cast<unsigned>(t);
    return v < 32 ? uint32_t {1} << v : 0;
}

/// An instruction set a family's kernels need besides the AVX-512 base: its
/// name (a key of the schema dump's hardware block), the machine's flag of
/// it and the refusal of a CPU without it; all null for none.
struct conv_isa_need_t {
    const char *name;
    bool matmul::native::UarchParams::*flag;
    const char *refusal;
};

/// A family: the types its kernels read and sum, the bytes of an element,
/// the K values a step of its kernels sums, the format of its packed filter,
/// whether it takes an input zero point, the instruction set it needs besides
/// the AVX-512 base, the dot products that price it, the largest reduction
/// its sums hold exactly and the widest tile the heuristic takes.
struct conv_family_desc_t {
    conv_family_t id;
    const char *name;
    /// The types of input its kernels read (conv_type_bit): an f32 input
    /// the call quantizes is of the type it is quantized to.
    uint32_t src_types;
    data_type_t acc_dt; ///< the type of the sums: f32, or s32
    int elem_bytes; ///< bytes of an input element and of a filter element
    int k_step; ///< K values of a row one step of its kernels sums
    /// The packed filter's format, whose type is the filter's.
    conv_format_t format;
    /// The call takes an input zero point, within the input type's values,
    /// which the finish takes off the sums with the format's column sums.
    bool src_zp;
    /// The input's name in plan lines and tuning entries: of an unsigned
    /// input, and of a signed one.
    const char *src_names[2];
    conv_isa_need_t isa;
    matmul::native::native_dot_path_t path; ///< the cost model's dot products
    /// The largest reduction of one output (taps times a segment's K) its
    /// sums hold exactly; 0: no bound.
    int64_t max_k;
    const char *max_k_refusal; ///< the refusal of a longer one
    /// The tile the heuristic takes over two blocks or more: 64 columns for
    /// INT8 (half the broadcasts per dot product, whole 64-byte output rows),
    /// 32 for BF16 (twice the filter bytes per product, which a wider tile
    /// doubles again per broadcast).
    int wide_nr;
};

inline constexpr conv_family_desc_t kConvFamilies[] = {
        {conv_family_t::bf16, "bf16", conv_type_bit(data_type_t::bf16),
                data_type_t::f32, 2, 2, conv_format_t::bf16, false,
                {"bf16", "bf16"},
                {"avx512bf16", &matmul::native::UarchParams::avx512bf16,
                        "no AVX512-BF16"},
                matmul::native::native_dot_path_t::bf16, 0, nullptr,
                kConvBlockN},
        {conv_family_t::int8, "int8",
                conv_type_bit(data_type_t::u8) | conv_type_bit(data_type_t::s8),
                data_type_t::s32, 1, 4, conv_format_t::s8, true, {"u8", "s8"},
                {"avx512vnni", &matmul::native::UarchParams::avx512vnni,
                        "no AVX512-VNNI"},
                matmul::native::native_dot_path_t::int8,
                matmul::native::kMaxSafeInt8AccumK,
                "an INT8 reduction past the exact int32 range",
                2 * kConvBlockN},
};

inline constexpr size_t kConvFamilyCount = std::size(kConvFamilies);

constexpr const conv_family_desc_t &conv_family(conv_family_t f) {
    return kConvFamilies[static_cast<size_t>(f)];
}

inline const char *conv_family_name(conv_family_t f) {
    return conv_family(f).name;
}

/// The input's name of a call of family f.
inline const char *conv_src_name(conv_family_t f, bool src_signed) {
    return conv_family(f).src_names[src_signed ? 1 : 0];
}

/// How a family's kernels run, parallel to kConvFamilies: the engine, where
/// the kernels hold their sums during the K loop, how they read the input
/// (rows, input row m at a + m * lda; panel, an accel engine's rows
/// interleaved by K group, conv_panel), and the accel ops they need (none
/// on the vec engine).  A family is offered only where the machine runs its
/// engine and has its ops (conv_family_offered).
struct conv_family_engine_t {
    conv_family_t id;
    matmul::native::native_engine_t engine;
    matmul::native::native_acc_home_t acc;
    matmul::native::native_a_layout_t a_layout;
    uint32_t accel_ops; ///< a mask of native_accel_op_bit
};

inline constexpr conv_family_engine_t kConvFamilyEngines[] = {
        {conv_family_t::bf16, matmul::native::native_engine_t::vec,
                matmul::native::native_acc_home_t::regs,
                matmul::native::native_a_layout_t::rows, 0},
        {conv_family_t::int8, matmul::native::native_engine_t::vec,
                matmul::native::native_acc_home_t::regs,
                matmul::native::native_a_layout_t::rows, 0},
};

constexpr const conv_family_engine_t &conv_family_engine(conv_family_t f) {
    return kConvFamilyEngines[static_cast<size_t>(f)];
}

/// The family of the vector engine whose kernels read an input of type src
/// over a filter of type wei; false for none.  A family of another engine
/// computes the route of a vec family (kConvRouteBase).
constexpr bool conv_family_of(
        data_type_t src, data_type_t wei, conv_family_t &f) {
    for (size_t i = 0; i < kConvFamilyCount; ++i) {
        const conv_family_desc_t &d = kConvFamilies[i];
        if (kConvFamilyEngines[i].engine == matmul::native::native_engine_t::vec
                && (d.src_types & conv_type_bit(src)) != 0
                && conv_format(d.format).wei_dt == wei) {
            f = d.id;
            return true;
        }
    }
    return false;
}

/// Whether hw runs family f's kernels: its engine, every accel op of the
/// family, and the instruction set the family needs.
inline bool conv_family_offered(
        conv_family_t f, const matmul::native::native_hw_t &hw) {
    const conv_family_engine_t &e = conv_family_engine(f);
    const conv_isa_need_t &isa = conv_family(f).isa;
    return matmul::native::native_engine_offered(e.engine, hw)
            && (hw.accel.ops & e.accel_ops) == e.accel_ops
            && (isa.flag == nullptr || hw.uarch.*isa.flag);
}

/// Whether a family of the tables runs on the accel engine.  Code that only
/// a plan of that engine reaches compiles under it (if constexpr), so that
/// the code every plan of the vector engine runs is the same with that code
/// as without it.
constexpr bool conv_has_accel_families() {
    for (const conv_family_engine_t &e : kConvFamilyEngines)
        if (e.engine != matmul::native::native_engine_t::vec) return true;
    return false;
}
inline constexpr bool kConvHasAccelFamilies = conv_has_accel_families();

/// What the call does to its input before the kernels read it, once per
/// call: none, the rows as given; quantize, an f32 input quantized to the
/// family's input type into rows of its own; stage, the looper's copy of
/// the rows with their padding and the channels up to a K step (the plan's
/// staged input); quantize_stage, that copy of an f32 input, quantized on
/// the way.  A family of panels writes its panels from the rows these give.
enum class conv_a_prep_t : uint8_t { none, quantize, stage, quantize_stage };

inline constexpr const char *kConvAPrepNames[]
        = {"none", "quantize", "stage", "quantize_stage"};

/// The preparation of a call that quantizes its input or not, under a plan
/// that stages it or not.
constexpr conv_a_prep_t conv_a_prep(bool quantizes, bool staged) {
    if (staged)
        return quantizes ? conv_a_prep_t::quantize_stage : conv_a_prep_t::stage;
    return quantizes ? conv_a_prep_t::quantize : conv_a_prep_t::none;
}

/// The panel of family f's input for op on an accel engine of caps: the
/// engine's accumulator rows, and per row and K group the K values one step
/// of op sums (native_accel_caps_t::op_k, from detection) of the family's
/// elements, whatever K values a word of its format holds.
constexpr matmul::native::native_panel_desc_t conv_panel(
        const matmul::native::native_accel_caps_t &caps,
        const conv_family_desc_t &f, matmul::native::native_accel_op_t op) {
    const int k = caps.op_k[static_cast<int>(op)];
    return {caps.tile_rows, k, k * f.elem_bytes};
}

/// The routes of the native convolution: a family over the outputs its calls
/// write.  An index of kConvRoutes.
enum class conv_route_t : uint8_t { bf16, int8 };

struct conv_route_desc_t {
    conv_route_t id;
    const char *name;
    conv_family_t family;
    uint32_t dst_types; ///< the outputs its calls write (conv_type_bit)
    /// The refusal of an output of another type; nullptr where the call's
    /// validation keeps the outputs to these.
    const char *dst_refusal;
};

inline constexpr conv_route_desc_t kConvRoutes[] = {
        {conv_route_t::bf16, "bf16", conv_family_t::bf16,
                conv_type_bit(data_type_t::bf16)
                        | conv_type_bit(data_type_t::f32),
                "a bf16 convolution of an output other than bf16 or f32"},
        {conv_route_t::int8, "int8", conv_family_t::int8,
                conv_type_bit(data_type_t::u8) | conv_type_bit(data_type_t::s8)
                        | conv_type_bit(data_type_t::f32)
                        | conv_type_bit(data_type_t::bf16),
                nullptr},
};

/// The rows a route's kernels leave for a finish from rows, parallel to
/// kConvRoutes: f32 sums for the epilogue, or the INT8 kernels' exact int32
/// sums of the input (plus 128 for an s8 input) times the filter, whose
/// offset the finish takes off with the zero-point term over the column
/// sums.  The kernels of every engine of a route leave the same rows with
/// the same values, so that the result bits are the route's.
inline constexpr matmul::native::native_rows_t kConvRouteRows[] = {
        matmul::native::native_rows_t::f32, matmul::native::native_rows_t::i32};

constexpr const conv_route_desc_t &conv_route(conv_route_t r) {
    return kConvRoutes[static_cast<size_t>(r)];
}

/// The route of a call of family f; each family has one route
/// (conv_tables_agree).
constexpr conv_route_t conv_route_of(conv_family_t f) {
    for (const conv_route_desc_t &r : kConvRoutes)
        if (r.family == f) return r.id;
    return kConvRoutes[0].id;
}

/// The vec route each route computes, parallel to kConvRoutes, as the
/// native BRGEMM's kNativeRouteBase: a route of the vector engine computes
/// itself; a route of another engine names the vec route whose outputs,
/// rows and finish it takes, and is that route's only route of its engine.
/// A call's family and route are of the vector engine (conv_family_of), and
/// a plan of another engine runs conv_engine_route of the call's route.
inline constexpr conv_route_t kConvRouteBase[]
        = {conv_route_t::bf16, conv_route_t::int8};

constexpr conv_route_t conv_route_base(conv_route_t r) {
    return kConvRouteBase[static_cast<size_t>(r)];
}

/// The route of engine e that computes the vec route base; base itself on
/// the vector engine or where no route of e computes it.
constexpr conv_route_t conv_engine_route(
        conv_route_t base, matmul::native::native_engine_t e) {
    for (const conv_route_desc_t &r : kConvRoutes)
        if (conv_route_base(r.id) == base
                && conv_family_engine(r.family).engine == e)
            return r.id;
    return base;
}

/// The name of a type the tables hold, in plan lines and the schema dump.
constexpr const char *conv_type_name(data_type_t t) {
    switch (t) {
        case data_type_t::u8: return "u8";
        case data_type_t::s8: return "s8";
        case data_type_t::bf16: return "bf16";
        case data_type_t::f32: return "f32";
        case data_type_t::s32: return "s32";
        default: return "none";
    }
}

/// The types of the tables' sets, in the order the schema dump lists them.
inline constexpr data_type_t kConvTableTypes[] = {data_type_t::u8,
        data_type_t::s8, data_type_t::bf16, data_type_t::f32, data_type_t::s32};

constexpr bool conv_names_equal(const char *a, const char *b) {
    while (*a != '\0' && *a == *b) {
        ++a;
        ++b;
    }
    return *a == *b;
}

/// Whether name is the name of a type of set.
constexpr bool conv_names_a_type_of(const char *name, uint32_t set) {
    for (const data_type_t t : kConvTableTypes)
        if ((set & conv_type_bit(t)) != 0
                && conv_names_equal(name, conv_type_name(t)))
            return true;
    return false;
}

/// Whether family f's input names are its types' as conv_src_name reads
/// them, the second for an s8 input: the second is s8's exactly when it
/// takes s8, and the first is s8's only when s8 is its only input type.
constexpr bool conv_src_names_agree(const conv_family_desc_t &f) {
    const char *s8 = conv_type_name(data_type_t::s8);
    const uint32_t s8_bit = conv_type_bit(data_type_t::s8);
    return ((f.src_types & s8_bit) != 0) == conv_names_equal(f.src_names[1], s8)
            && (!conv_names_equal(f.src_names[0], s8) || f.src_types == s8_bit);
}

constexpr bool conv_tables_agree() {
    if (std::size(kConvFamilyEngines) != kConvFamilyCount
            || std::size(kConvRouteRows) != std::size(kConvRoutes)
            || std::size(kConvRouteBase) != std::size(kConvRoutes))
        return false;
    uint32_t table_types = 0;
    for (const data_type_t t : kConvTableTypes) {
        if (conv_type_bit(t) == 0) return false;
        table_types |= conv_type_bit(t);
    }
    for (size_t i = 0; i < kConvFamilyCount; ++i) {
        const conv_family_desc_t &f = kConvFamilies[i];
        const conv_family_engine_t &e = kConvFamilyEngines[i];
        if (static_cast<size_t>(f.id) != i || e.id != f.id) return false;
        // The dump names every type of a set; the input's names in plan
        // lines are the names of its types, each of them.
        if ((f.src_types & ~table_types) != 0
                || !conv_names_a_type_of(f.src_names[0], f.src_types)
                || !conv_names_a_type_of(f.src_names[1], f.src_types))
            return false;
        for (const data_type_t t : kConvTableTypes)
            if ((f.src_types & conv_type_bit(t)) != 0
                    && !conv_names_equal(conv_type_name(t), f.src_names[0])
                    && !conv_names_equal(conv_type_name(t), f.src_names[1]))
                return false;
        if (!conv_src_names_agree(f)) return false;
        // A vec family steps a word of its format; an accel family what its
        // op sums, which divides the word or is whole words.  Its elements
        // are its format's, whose column sums it has exactly where it sums
        // in int32, and needs for an input zero point.
        if (static_cast<size_t>(f.format) >= std::size(kConvFormats))
            return false;
        const conv_format_desc_t &fmt = conv_format(f.format);
        const bool vec = e.engine == matmul::native::native_engine_t::vec;
        const bool sums = conv_block(f.format).side(conv_side_kind_t::col_sums)
                != nullptr;
        if (f.elem_bytes != fmt.elem_bytes
                || (vec ? f.k_step != fmt.k_per_word
                        : f.k_step <= 0
                                        || (fmt.k_per_word % f.k_step != 0
                                                && f.k_step % fmt.k_per_word
                                                        != 0))
                || sums != (f.acc_dt == data_type_t::s32)
                || (f.src_zp && !sums))
            return false;
        if (f.src_types == 0
                || (f.isa.name == nullptr) != (f.isa.flag == nullptr)
                || (f.isa.name == nullptr) != (f.isa.refusal == nullptr))
            return false;
        if ((f.wide_nr != kConvBlockN && f.wide_nr != 2 * kConvBlockN)
                || f.max_k < 0 || (f.max_k > 0) != (f.max_k_refusal != nullptr))
            return false;
        // A pair of types is one vec family's: a family of another engine
        // computes the route of a vec family of its types.
        for (const data_type_t t : kConvTableTypes)
            if (vec && (f.src_types & conv_type_bit(t)) != 0)
                for (size_t j = 0; j < i; ++j)
                    if (kConvFamilyEngines[j].engine
                                    == matmul::native::native_engine_t::vec
                            && (kConvFamilies[j].src_types & conv_type_bit(t))
                                    != 0
                            && conv_format(kConvFamilies[j].format).wei_dt
                                    == fmt.wei_dt)
                        return false;
        for (size_t j = 0; j < i; ++j)
            if (conv_names_equal(kConvFamilies[j].name, f.name)) return false;
        // A vec family sums in registers, reads rows and needs no accel op;
        // an accel family sums in the engine's accumulators and names its
        // ops.
        if (vec != (e.acc == matmul::native::native_acc_home_t::regs)
                || vec != (e.accel_ops == 0)
                || (vec
                        && e.a_layout
                                != matmul::native::native_a_layout_t::rows))
            return false;
        int routes = 0;
        for (const conv_route_desc_t &r : kConvRoutes)
            routes += r.family == f.id ? 1 : 0;
        if (routes != 1) return false;
    }
    for (size_t i = 0; i < std::size(kConvRoutes); ++i) {
        const conv_route_desc_t &r = kConvRoutes[i];
        if (static_cast<size_t>(r.id) != i
                || static_cast<size_t>(r.family) >= kConvFamilyCount
                || r.dst_types == 0 || (r.dst_types & ~table_types) != 0)
            return false;
        // A route leaves its family's sums.
        if ((kConvRouteRows[i] == matmul::native::native_rows_t::i32)
                != (conv_family(r.family).acc_dt == data_type_t::s32))
            return false;
        for (size_t j = 0; j < i; ++j)
            if (conv_names_equal(kConvRoutes[j].name, r.name)) return false;
        // A vec route computes itself; a route of another engine computes a
        // vec route of its family's input types and filter type, writes its
        // outputs, leaves its rows, and is its engine's only route of it.
        const conv_route_desc_t &b = conv_route(conv_route_base(r.id));
        const conv_family_desc_t &rf = conv_family(r.family);
        const conv_family_desc_t &bf = conv_family(b.family);
        const matmul::native::native_engine_t e
                = conv_family_engine(r.family).engine;
        if (conv_family_engine(b.family).engine
                        != matmul::native::native_engine_t::vec
                || (e == matmul::native::native_engine_t::vec) != (b.id == r.id)
                || rf.src_types != bf.src_types
                || conv_format(rf.format).wei_dt
                        != conv_format(bf.format).wei_dt
                || r.dst_types != b.dst_types
                || kConvRouteRows[i]
                        != kConvRouteRows[static_cast<size_t>(b.id)]
                || conv_engine_route(b.id, e) != r.id)
            return false;
    }
    return true;
}
static_assert(conv_tables_agree(),
        "the native convolution's family and route tables disagree");

} // namespace native
} // namespace conv
} // namespace lowoha
} // namespace zendnnl

#endif // LOWOHA_CONV_NATIVE_FAMILIES_HPP
