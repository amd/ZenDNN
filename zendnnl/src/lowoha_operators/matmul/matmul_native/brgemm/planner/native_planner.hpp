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

#ifndef MATMUL_NATIVE_BRGEMM_PLANNER_NATIVE_PLANNER_HPP
#define MATMUL_NATIVE_BRGEMM_PLANNER_NATIVE_PLANNER_HPP

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

#include "lowoha_operators/matmul/lowoha_common.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/gemv/native_gemv_ukernel.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/native_kernel_registry.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_config.hpp"
#include "lowoha_operators/matmul/matmul_native/common/cost_model.hpp"
#include "lowoha_operators/matmul/matmul_native/common/gemm_descriptor.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_format.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_int8_scheme.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

/// What the epilogue of a call does after the accumulation (first match):
/// gated: a gated activation; postops: any post-op, INT8 requantization, or
/// alpha / beta other than 1 / 0; bias: a bias the epilogue must add (BF16 or
/// FP32, or an INT8 bias the dequantization cannot take); store: the store
/// only (no bias, or an INT8 bias the dequantization takes).
enum class native_epilogue_class_t : uint8_t { store, bias, postops, gated };

/// Everything a plan may depend on.  Equal problems get equal plans on one
/// process; a field a source can match on must be here.
struct native_problem_t {
    int M = 0;
    int N = 0;
    int K = 0;
    int pack_nr = 0; ///< native_weight_ref_t::pack_nr
    /// 1 inside a parallel region, else max(1, desc.num_threads).
    int threads = 1;
    /// bf16, u8, s8, f32, f16, or bf16 / f32 quantized in the call.
    data_type_t src_dt = data_type_t::none;
    data_type_t wei_dt = data_type_t::none; ///< bf16, s8, s4, f32 or f16
    data_type_t dst_dt = data_type_t::none;
    bool trans_a = false;
    bool dynamic_quant = false; ///< the call quantizes a bf16 / f32 source
    bool has_bias = false;
    native_epilogue_class_t epilogue = native_epilogue_class_t::store;
    /// INT8: decide_int8_call's scheme.  The plan check consults it, and a
    /// key a scheme does not apply (native_config_key_t::int8_schemes) is not
    /// applied to it.
    native_int8_scheme_t int8_scheme = native_int8_scheme_t::per_channel;
    /// A weight of a format of group scales only (s4): the K values of a
    /// group of its weight scales (K for one group over K); 0 for any other
    /// weight.
    int wei_group_size = 0;
    /// A weight of a format of group scales only: the bytes of one of its
    /// weight scales; 0 for any other weight.
    int wei_scale_bytes = 0;
    /// The call's N where N above is its padded width (N not a multiple of
    /// the layout's blocks), else 0.
    int valid_n = 0;

    /// A weight of format id.
    bool is(native_format_t id) const {
        return wei_dt == native_format(id).wei_dt;
    }
    /// The format of its weight.
    native_format_t format() const { return native_format(wei_dt).id; }
    /// The route of its tiles: its format's; of an f16 weight, the last of
    /// the format's routes whose family the kernel registry has
    /// (native_kernel_registry_t::has: F16_PH where it has them, as
    /// f16_kind() says); of a quantized weight, the format's route of the INT8
    /// scheme, the kernels of one group over K for one group over K of a
    /// format of group scales only ({1, N} weight scales; a group of 0 is
    /// one, as the layout query takes it).  A route of the vector engine
    /// (native_route_base): a plan of another engine runs that engine's route
    /// of it (native_engine_route).  Derived from the fields above, which
    /// equal problems share.
    native_route_t route() const;
    bool bf16() const { return is(native_format_t::bf16); }
    bool f32() const { return is(native_format_t::f32); }
    /// An f16 weight: the F16 kernels, whose source rows are widened to f32,
    /// or the F16_PH kernels over the source rows (native_plan_t::kind).
    bool f16() const { return is(native_format_t::f16); }
    /// A weight of a quantized format (s8 or s4): the INT8 tile and its plan
    /// fields.
    bool int8() const {
        return (native_type_bit(wei_dt) & kNativeQuantizedTypes) != 0;
    }
    /// A route of the INT4 kernels (an s4 weight), of one group over K
    /// (int4_one_group()) or the group kernels; int8_scheme is per_group for
    /// every s4 weight.
    bool int4() const {
        return native_on_family<native_kernel_kind_t::int4>(route());
    }
    /// The route of the INT4 kernels of one group over K, which take more
    /// rows per call.
    bool int4_one_group() const {
        return route() == native_route_t::s4_one_group;
    }
    bool operator==(const native_problem_t &o) const;
};

size_t hash_native_problem(const native_problem_t &p) noexcept;

/// The problem of a call native_brgemm_execute serves.  decision is the
/// call's decide_int8_call, read only for an s8 or s4 weight (an s4 weight's
/// group size from its groups).  N is the width its
/// tiles run on: native_padded_n(desc.N, pack_nr), the call's N when that is
/// a multiple of the blocks.  Cheap; no allocation.
native_problem_t make_native_problem(const GemmDescriptor &desc,
        const matmul_params &params, const void *bias, int pack_nr,
        const native_int8_decision_t &decision);

enum class native_plan_source_t : uint8_t { heuristic, rules, table, override };

struct native_config_entry_t;

/// The resolved plan of one call: everything the looper, the partition and
/// the INT8 tile read.  Legal for its problem (validate_native_plan).
struct native_plan_t {
    // Tile grid and schedule.
    /// Tile width: 16 or 32, dividing pack_nr; F16_PH also 64, two pack
    /// blocks of 32; every kind also 64 or 128 of slabs of its widest call
    /// (native_slab_cols): 32-column slabs, each inside one pack block, of
    /// whole blocks or of one block, or the F16_PH slabs of 64.
    int nr = 0;
    /// BF16 and FP32 rows per call; rows of the row-split rounding
    int mr = 0;
    int mb = 0; ///< rows per M block
    int m_blocks = 0;
    int n_tiles = 0;
    /// BF16 and FP32 K per pass; BF16 even and F16_PH whole blocks of
    /// kNativeF16AccumBlockK unless it covers K
    int kc = 0;
    /// The kernels of the tiles, the family of the problem's route
    /// (native_problem_t::route): for an f16 weight F16_PH where the
    /// registry has them, else F16.
    native_kernel_kind_t kind = native_kernel_kind_t::bf16;
    /// That route, which the call's tiles and GEMV kernels run.
    native_route_t route = native_route_t::bf16;
    int threads = 1; ///< compute team
    int col_groups = 0; ///< 0: slice schedule; > 0: row-group schedule
    /// > 0: the blocks schedule (col_groups 0): units of a row block by
    /// unit_tiles column tiles; each domain_threads adjacent threads take
    /// the units of their rows from one counter, then the other domains'.
    int unit_tiles = 0;
    int domain_threads = 1;
    int row_unit = 12; ///< rows per unit of the row-group ranges
    native_traversal_t traversal = native_traversal_t::m_inner;
    /// > 0: an m_inner slice walks its row blocks in superblocks of this
    /// many, the team splitting each superblock's tiles (bf16_superblock).
    int sb_blocks = 0;
    size_t scratch_floats = 0; ///< accumulators per thread
    /// The tiles pair a gated call's halves at a width above the plan's
    /// (native_paired_plan): the plan's INT8 K pass is one call's.
    bool paired_wider = false;
    // INT8 tile.
    int int8_rows_nv1 = 12; ///< rows per INT8 call at NR 16
    int int8_rows_nv2 = 12; ///< at NR 32
    uint8_t int8_cw_mask = kNativeInt8CwAll;
    /// Bytes for one pass's B slab and one call's A rows.
    int64_t int8_pass_budget = 0;
    int int8_pass_quads = 0; ///< > 0: quads per pass, replacing the rule
    bool int8_direct_store = true; ///< permission; the call needs the gate
    bool int8_bias_in_dequant = true; ///< permission; the call needs the gate
    /// The problem's: which INT8 keys the plan applies.
    native_int8_scheme_t int8_scheme = native_int8_scheme_t::per_channel;
    // Source preparation.
    int copy_block = 64;
    int64_t copy_par_min = 0; ///< of the problem's dtype
    // M = 1 calls.
    /// An M = 1 call on the GEMV kernels of route; false on the tiles.
    bool gemv = false;
    /// > 0: the gemv_blocks pin at most the route's, which
    /// native_gemv_call_blocks takes in whole units of the call; 0:
    /// native_gemv_call_blocks' rule.
    int gemv_blocks = 0;
    /// The percent of L2 the layout of an M = 1 call that runs on the
    /// calling thread takes at most (native_one_thread); 0 for any other M.
    int gemv_one_thread_pct = 0;
    // Provenance.
    uint8_t sources = 0; ///< bit 1 << native_plan_source_t per layer applied
    // engine takes the bytes the alignment leaves free after sources, so the
    // plan keeps the size and offsets the looper's copies of it read, and is
    // zero-initialized as a whole: initializers of its own members would
    // change the planner's code for every plan of today.
    /// The engine of kind's kernels; zero: the vector engine, no grid.
    native_plan_engine_t engine = {};
    const native_config_entry_t *rules_entry = nullptr;
    const native_config_entry_t *table_entry = nullptr;
    const native_config_entry_t *override_entry = nullptr;

    int tiles() const { return m_blocks * n_tiles; }
};
static_assert(offsetof(native_plan_t, rules_entry)
                == (offsetof(native_plan_t, sources) / alignof(void *) + 1)
                        * alignof(void *),
        "the engine fields of native_plan_t outgrow the padding after "
        "sources");

/// The built-in planner.  With heuristic_params_t{} it returns the built-in
/// tile plan plus the INT8 tile's choices: the plan of the rules and, with
/// cost_model, the cost model's choice among the rules' variants of a BF16
/// or per-channel INT8 plan (native_cost_model.hpp); then an M = 1 call's
/// GEMV fields.  A set pin replaces its decision, and later rules read the
/// pinned value.  Pure: no allocation, no global state other than the kernel
/// bounds.
native_plan_t heuristic_plan(const native_problem_t &p,
        const UarchParams &uarch, const heuristic_params_t &params);

/// nullptr when plan is legal for p, else the first rule it breaks.
const char *validate_native_plan(
        const native_plan_t &plan, const native_problem_t &p);

/// nullptr when accel plan q fits problem p on an accel engine of caps a
/// with the kernel entries of a registry (native_kernel_registry_t::all()),
/// else the rule it breaks: kernels of its route on its grid
/// (native_accel_grid); the rows and columns of that grid, mr of tile_mt
/// accumulators of a.tile_rows rows and nr of tile_nt accumulators of
/// a.row_bytes / 4 columns (32-bit sums); a route of its family that
/// computes the problem's (native_route_base); the tiles, not the GEMV
/// kernels.  Its rows per call are its grid's, which no bound of the vector
/// kernels (kMaxCallRows, covers) applies to.  validate_native_plan applies
/// it while the tables hold an accel family (kNativeHasAccelFamilies).
inline const char *native_accel_plan_misfit(const native_plan_t &q,
        const native_problem_t &p, const native_accel_caps_t &a,
        const std::vector<native_kernel_caps_t> &entries) {
    const native_plan_engine_t &e = q.engine;
    if (native_accel_grid(entries, q.route, e.tile_mt, e.tile_nt) == nullptr)
        return "no accel kernel of the plan's route on its grid";
    if (q.mr != a.tile_rows * e.tile_mt || q.nr != a.row_bytes / 4 * e.tile_nt)
        return "mr or nr is not that of the plan's grid of accumulators";
    if (native_route(q.route).family != q.kind
            || native_route_base(q.route) != p.route())
        return "the route is not of the plan's family or does not compute "
               "the problem's route";
    if (q.gemv) return "an accel plan is a plan of the tiles, not of GEMV";
    return nullptr;
}

/// The accumulators per thread a plan for p needs: one row call's for a BF16
/// or FP32 plan of one K pass; else a row block's for each tile a unit
/// computes between K passes.
size_t native_plan_scratch_floats(
        const native_plan_t &plan, const native_problem_t &p);

/// INT8 tile helpers; the INT8 tile calls these instead of its constants.
/// The widest INT8 call width, which the tiles' per-call buffers hold.
inline constexpr int kNativeInt8MaxCallCols = 32;
/// Widest allowed width <= remaining (remaining is a multiple of 16).
inline int native_int8_col_width(const native_plan_t &p, int remaining) {
    if ((p.int8_cw_mask & kNativeInt8Cw32) != 0
            && remaining >= kNativeInt8MaxCallCols)
        return kNativeInt8MaxCallCols;
    return 16;
}
/// Rows per INT8 call at NR = 16 * nv, nv 1 or 2.
inline int native_int8_call_rows(const native_plan_t &p, int nv) {
    return nv == 2 ? p.int8_rows_nv2 : p.int8_rows_nv1;
}
/// Columns of one K pass of an INT8 tile of p: its call width, or the
/// tile's for a tile of several slabs, whose calls take each row call in
/// turn, paired or not, unless the pairing widened the plan's tiles
/// (paired_wider).
inline int native_int8_pass_cols(const native_plan_t &p) {
    return p.nr > native_slab_cols(p.kind) && !p.paired_wider
            ? p.nr
            : native_int8_col_width(p, p.nr);
}
/// Quads per K pass of a tile cw columns wide and rows tall, max_mr rows per
/// call, with the pass budget of the plan.
int native_int8_pass_quads(
        const native_plan_t &p, int k_quads, int cw, int rows, int max_mr);
/// Quads per K pass of the one group (group_quads quads) of an s4 tile cw
/// columns wide and rows tall, max_mr rows per call: the whole group while
/// the tile takes one row call or the group's slab and one call's source
/// rows fit the pass budget of the plan; else equal passes of whole octets
/// within it, so every row call after the first reads a pass's slab again.
int native_int4_pass_quads(
        const native_plan_t &p, int group_quads, int cw, int rows, int max_mr);

/// M = 1 helpers, inline: the looper evaluates them on every M = 1 call,
/// whose cost the smallest calls feel.  Whether a call of plan p over a
/// layout of packed bytes, on an L2 of l2 bytes, runs on the calling thread:
/// an M = 1 call whose layout is at most gemv_one_thread_pct percent of L2,
/// which one core reads in less time than a region of the call's team takes
/// to open.
inline bool native_one_thread(
        const native_plan_t &p, size_t packed, size_t l2) {
    return packed <= l2 * static_cast<size_t>(p.gemv_one_thread_pct) / 100;
}
/// A call on the GEMV kernels (native_plan_t::gemv): the threads that take
/// its units (the blocks of its columns a thread takes whole, units of
/// them), one where it runs on the calling thread, else the plan's team, at
/// most one per unit.
inline int native_gemv_threads(
        const native_plan_t &p, size_t packed, size_t l2, int units) {
    if (native_one_thread(p, packed, l2)) return 1;
    return std::max(1, std::min(p.threads, units));
}
/// The blocks one of its GEMV kernel calls on threads threads reads side by
/// side, each a stream of its own: the plan's gemv_blocks; else two, the
/// streams per core DRAM and the L3 serve best, unless a thread's share of
/// a float route's layout fits half of L2, where four give the multiply-adds
/// the accumulators that hide their latency.  The kernels of the INT8 tile's
/// routes split their exact sums over more accumulators of their own.  A
/// kernel call reads whole units of unit_blocks blocks, one at least: a
/// gated call whose halves pair as whole blocks (a gate block and its up
/// block, 2) reads 2 for 1, 2 or 3, and 4 for 4 on a float route.
inline int native_gemv_call_blocks(const native_plan_t &p, size_t packed,
        size_t l2, int threads, int unit_blocks) {
    int blocks = p.gemv_blocks;
    if (blocks == 0 && native_route(p.route).cls != native_route_class_t::rows)
        blocks = kNativeGemvMaxIntBlocks;
    if (blocks == 0) {
        const size_t share
                = threads <= 1 ? packed : packed / static_cast<size_t>(threads);
        blocks = share <= l2 / 2 ? kNativeGemvMaxBlocks : 2;
    }
    return std::max(1, blocks / unit_blocks) * unit_blocks;
}

/// A partial config and where it came from.  Owned by its source and
/// immutable, except for the one-warning flag.
struct native_config_entry_t {
    native_config_t config;
    /// For warnings and the log, e.g. "<file> entry 17 (id ...)".
    std::string label;
    mutable std::atomic<bool> warned {false};
    /// Set once the entry's keys an INT8 scheme does not apply are logged.
    mutable std::atomic<bool> scope_noted {false};
};

/// One source of partial configs: the developer override, a tuning table or
/// rules.  Built once; lookup runs concurrently and does not allocate, lock
/// or touch files.
class native_config_source_t {
public:
    virtual ~native_config_source_t() = default;
    /// The entry this source gives for p (its first match), or nullptr.  The
    /// entry lives as long as the source.
    virtual const native_config_entry_t *lookup(
            const native_problem_t &p) const noexcept
            = 0;
};

inline constexpr size_t kNativePlanCacheSlots = 8192;
inline constexpr int kNativePlanCacheMaxM = 1024;

/// Plans calls from the built-in heuristic and up to three sources.
class native_planner_t {
public:
    /// Any source may be null.  uarch is what heuristic_plan reads; accel
    /// the accel terms of the same model.
    native_planner_t(const UarchParams &uarch,
            std::unique_ptr<const native_config_source_t> override_source,
            std::unique_ptr<const native_config_source_t> table_source,
            std::unique_ptr<const native_config_source_t> rules_source,
            const native_accel_terms_t &accel = native_accel_terms_t {});
    ~native_planner_t();
    native_planner_t(const native_planner_t &) = delete;
    native_planner_t &operator=(const native_planner_t &) = delete;

    /// The plan of p; never fails.  Without sources this is heuristic_plan
    /// with the built-in parameters.  Plans of M up to
    /// kNativePlanCacheMaxM are cached: the first call of a problem plans
    /// and allocates its entry, the later ones read it, without a lock.
    native_plan_t plan(const native_problem_t &p) const noexcept;

    bool has_sources() const noexcept;

    /// The machine model heuristic_plan reads.
    const UarchParams &uarch() const noexcept { return uarch_; }

    /// The accel terms of its machine model.
    const native_accel_terms_t &accel() const noexcept { return accel_; }

private:
    struct cache_entry_t;

    /// heuristic_plan without sources; else merges the entries of the
    /// sources for p, and a layer that makes the plan illegal is dropped
    /// with one warning.
    native_plan_t resolve(const native_problem_t &p) const noexcept;
    native_plan_t resolve_layers(const native_problem_t &p) const;
    /// Caches plan for p unless the probe window of p is full.
    void remember(const native_problem_t &p,
            const native_plan_t &plan) const noexcept;

    UarchParams uarch_;
    std::unique_ptr<const native_config_source_t> override_;
    std::unique_ptr<const native_config_source_t> table_;
    std::unique_ptr<const native_config_source_t> rules_;
    /// kNativePlanCacheSlots slots.
    std::unique_ptr<std::atomic<const cache_entry_t *>[]> cache_;
    /// Entries dropped with a warning.
    mutable std::atomic<uint32_t> drop_warnings_ {0};
    // Last: the members above keep their offsets.
    native_accel_terms_t accel_;
};

/// The planner native_brgemm_execute uses.  Built on the first call from
/// ZENDNNL_MATMUL_NATIVE_CONFIG and ZENDNNL_MATMUL_NATIVE_TUNING_FILE, and
/// never destroyed.
const native_planner_t &native_planner();

/// The planner native_planner() builds from the two settings' values
/// (nullptr or "" = unset); warnings as at process start.  Its model is
/// native_plan_uarch() and native_plan_accel(), or over a tuning file's
/// machine model native_model_uarch(native_plan_uarch(native_hw()), the
/// file's items, native_uarch_text()) and native_model_accel(the file's
/// items, native_uarch_text()).
std::unique_ptr<native_planner_t> make_native_planner(
        const char *config, const char *tuning_file);

/// base with a tuning file's machine model applied (file_items, as
/// apply_native_uarch reads them; dot_source file), then the items of a
/// ZENDNNL_MATMUL_NATIVE_UARCH value over it, item by item (dot_source set
/// when there are any): the variable wins where both set an item.  A value
/// apply_native_uarch refuses is not applied.
UarchParams native_model_uarch(UarchParams base, std::string_view file_items,
        std::string_view variable_items);

/// The accel terms of the same model: zero terms with the accel items of
/// file_items, then those of variable_items over them, each value applied
/// as native_model_uarch applies it.
native_accel_terms_t native_model_accel(
        std::string_view file_items, std::string_view variable_items);

/// The layers kept in plan, highest first, joined with '+'; "heuristic"
/// when none.
std::string native_plan_source_names(const native_plan_t &plan);

/// The fields a plan line gives an accel plan, " engine=accel mt=<tile_mt>
/// nt=<tile_nt>"; empty for a vec plan, whose line has none of them.
inline std::string native_plan_engine_fields(const native_plan_t &plan) {
    const native_plan_engine_t &e = plan.engine;
    if (e.id == native_engine_t::vec) return std::string();
    return std::string(" engine=") + kNativeEngineNames[static_cast<int>(e.id)]
            + " mt=" + std::to_string(e.tile_mt)
            + " nt=" + std::to_string(e.tile_nt);
}

/// The merged config of the layers kept in plan, without the keys its INT8
/// scheme does not apply.
native_config_t native_plan_config(const native_plan_t &plan);

/// format_native_config of native_plan_config(plan); "-" when empty.
std::string native_plan_config_text(const native_plan_t &plan);

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // MATMUL_NATIVE_BRGEMM_PLANNER_NATIVE_PLANNER_HPP
