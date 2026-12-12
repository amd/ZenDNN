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

#include "lowoha_operators/conv/conv_native/planner/conv_native_planner.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include "lowoha_operators/conv/conv_native/common/conv_native_families.hpp"
#include "lowoha_operators/conv/conv_native/families/bf16/bf16_plan.hpp"
#include "lowoha_operators/conv/conv_native/families/int8/int8_plan.hpp"
#include "lowoha_operators/conv/conv_native/kernel/conv_native_kernels.hpp"
#include "lowoha_operators/conv/conv_native/planner/conv_native_family_plan.hpp"
#include "lowoha_operators/conv/lowoha_conv_utils.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_tuning_file.hpp"
#include "lowoha_operators/matmul/matmul_native/common/cost_model.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_format.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_hw.hpp"
#include "nlohmann/json.hpp"
#include <unordered_map>

namespace zendnnl {
namespace lowoha {
namespace conv {
namespace native {

namespace {

constexpr size_t kMaxCachedPlans = 4096;
// The heuristic's constants, the defaults of the config keys of their names.
/// Items per thread the plan aims for: a thread takes a contiguous run of
/// items, so finer items cost little reuse and bound the imbalance
/// (units_per_thread).
constexpr int64_t kUnitsPerThread = 8;
/// Output columns up to which a padded convolution stages its input when its
/// rows are too few for row groups: there the border tiles (a third of a
/// 7-wide row) cost more than the copy. On wider rows, or in row groups (the
/// border columns in whole tiles), the copy costs more: the threads read
/// rows other threads (of other L3 domains) just wrote (stage_max_ow).
constexpr int64_t kStageMaxOw = 7;
/// Filter KiB of a group up to which tiles run outer: the group's blocks
/// stay in L1 while every block of a tile runs, which writes its pixels'
/// outputs whole (tiles_outer_kib).
constexpr int64_t kTilesOuterKib = 32;
/// The percent faster the cost model must time another grid than the rule's
/// for the heuristic to take it (grid_gain_pct).
constexpr int64_t kGridGainPct = 5;
/// Source KiB of a gemm chunk: it stays in L2 while the thread's blocks run
/// over it, and fewer, longer chunks run longer runs (chunk_src_kib).
constexpr int64_t kChunkSrcKib = 64;
/// The largest value of a heuristic's constant: its products with the
/// threads and with 1024 stay far inside int64_t.
constexpr int64_t kMaxConstant = int64_t(1) << 20;

int64_t ceil_div(int64_t a, int64_t b) {
    return a / b + (a % b != 0);
}

int64_t round_up(int64_t a, int64_t b) {
    return ceil_div(a, b) * b;
}

int64_t l2_bytes() {
    const int64_t l2 = matmul::native::native_hw().uarch.l2_bytes;
    return l2 > 0 ? l2 : (1 << 20);
}

/// Bytes of one block of p's packed filter.
int64_t block_bytes(const conv_problem_t &p) {
    conv_pack_geom_t g;
    if (!conv_pack_geom(p.family, p.ic, p.oc, p.kh, p.kw, g)) return 1;
    return std::max<int64_t>(g.block_bytes, 1);
}

/// The plan fields and heuristic constants ZENDNNL_CONV_NATIVE_CONFIG or a
/// tuning entry sets; -1 where it sets none.
struct conv_override_t {
    int64_t kernel = -1;
    int64_t mode = -1;
    int64_t staged = -1;
    int64_t tiles_outer = -1;
    int64_t stream = -1;
    int64_t nr = -1;
    int64_t mr = -1;
    int64_t oc_threads = -1;
    int64_t oc_blocks = -1;
    int64_t row_group = -1;
    int64_t row_chunks = -1;
    int64_t chunk_pixels = -1;
    int64_t units_per_thread = -1;
    int64_t stage_max_ow = -1;
    int64_t tiles_outer_kib = -1;
    int64_t grid_gain_pct = -1;
    int64_t chunk_src_kib = -1;
    bool any() const;
    /// This with the fields o sets.
    conv_override_t over(const conv_override_t &o) const;
};

/// v where an override sets it, else the heuristic's constant d.
int64_t param(int64_t v, int64_t d) {
    return v >= 0 ? v : d;
}

/// How a config key reads its value: a name of names (the field takes its
/// index), 0 or 1, one of values, or an integer of lo to hi (hi 0: none).
enum class conv_key_kind_t : uint8_t { names, flag, values, range };

/// The families of a key that concerns the plans of every family.
constexpr uint32_t kKeyEveryFamily = ~uint32_t {0};

/// A key of ZENDNNL_CONV_NATIVE_CONFIG and of tuning entries. The parser
/// and the schema dump read this table.
struct conv_config_key_t {
    const char *name;
    int64_t conv_override_t::*field;
    conv_key_kind_t kind;
    const char *const *names; ///< names: the values
    int count; ///< names or values: how many
    int64_t values[2]; ///< values
    int64_t lo, hi; ///< range
    int64_t fallback; ///< a heuristic constant's value; -1 for a plan field
    const char *fallback_name; ///< names: the heuristic's, when it has one
    int64_t max_at_nr64; ///< range: the bound at nr 64; 0 for none
    bool divides_threads; ///< range: a divisor of the threads
    /// The families whose plans the key concerns, a mask of bits 1 << family;
    /// the planner drops the key for the calls of the other families, as the
    /// native BRGEMM's drops a key an INT8 call's scheme does not apply
    /// (native_config_for_scheme).
    uint32_t families = kKeyEveryFamily;

    constexpr bool concerns(conv_family_t f) const {
        return ((families >> static_cast<unsigned>(f)) & 1u) != 0;
    }
};

constexpr const char *kModeNames[] = {"rows", "flat", "gemm"};

// The tile keys take the vector engine's tiles (kConvKernels): nr their
// widths, mr up to their rows at each.  An accel engine's kernels have no nr
// (conv_kernels_agree), their tiles are its grid.
static_assert(conv_kernels_max_mr(32) == kConvMaxMr
                && conv_kernels_max_mr(64) == kConvMaxMrWide &&
                [] {
                    for (const conv_kernel_caps_t &c : kConvKernels)
                        if (c.engine == matmul::native::native_engine_t::vec
                                && c.nr != 32 && c.nr != 64)
                            return false;
                    return true;
                }(),
        "the tile keys disagree with the kernels");

using ck = conv_key_kind_t;
using co = conv_override_t;
constexpr conv_config_key_t kConfigKeys[] = {
        {"kernel", &co::kernel, ck::names, kConvKernelKindNames, 2, {}, 0, 0,
                -1, "brgemm", 0, false},
        {"mode", &co::mode, ck::names, kModeNames, 3, {}, 0, 0, -1, nullptr, 0,
                false},
        {"staged", &co::staged, ck::flag, nullptr, 0, {}, 0, 1, -1, nullptr, 0,
                false},
        {"tiles_outer", &co::tiles_outer, ck::flag, nullptr, 0, {}, 0, 1, -1,
                nullptr, 0, false},
        {"stream", &co::stream, ck::flag, nullptr, 0, {}, 0, 1, -1, nullptr, 0,
                false},
        {"nr", &co::nr, ck::values, nullptr, 2, {32, 64}, 0, 0, -1, nullptr, 0,
                false},
        {"mr", &co::mr, ck::range, nullptr, 0, {}, 1, kConvMaxMr, -1, nullptr,
                kConvMaxMrWide, false},
        {"oc_threads", &co::oc_threads, ck::range, nullptr, 0, {}, 1, 0, -1,
                nullptr, 0, true},
        {"oc_blocks", &co::oc_blocks, ck::range, nullptr, 0, {}, 1, 0, -1,
                nullptr, 0, false},
        {"row_group", &co::row_group, ck::range, nullptr, 0, {}, 1, 0, -1,
                nullptr, 0, false},
        {"row_chunks", &co::row_chunks, ck::range, nullptr, 0, {}, 1, 0, -1,
                nullptr, 0, false},
        {"chunk_pixels", &co::chunk_pixels, ck::range, nullptr, 0, {}, 1, 0, -1,
                nullptr, 0, false},
        {"units_per_thread", &co::units_per_thread, ck::range, nullptr, 0, {},
                1, kMaxConstant, kUnitsPerThread, nullptr, 0, false},
        {"stage_max_ow", &co::stage_max_ow, ck::range, nullptr, 0, {}, 0,
                kMaxConstant, kStageMaxOw, nullptr, 0, false},
        {"tiles_outer_kib", &co::tiles_outer_kib, ck::range, nullptr, 0, {}, 1,
                kMaxConstant, kTilesOuterKib, nullptr, 0, false},
        {"grid_gain_pct", &co::grid_gain_pct, ck::range, nullptr, 0, {}, 0, 100,
                kGridGainPct, nullptr, 0, false},
        {"chunk_src_kib", &co::chunk_src_kib, ck::range, nullptr, 0, {}, 1,
                kMaxConstant, kChunkSrcKib, nullptr, 0, false},
};

/// Every key concerns a family of the tables at least.
constexpr bool keys_name_families() {
    constexpr uint32_t all = (uint32_t {1} << kConvFamilyCount) - 1;
    for (const conv_config_key_t &k : kConfigKeys)
        if (k.families != kKeyEveryFamily
                && ((k.families & all) == 0 || (k.families & ~all) != 0))
            return false;
    return true;
}
static_assert(keys_name_families(), "a key concerns a family of the tables");

bool conv_override_t::any() const {
    for (const conv_config_key_t &k : kConfigKeys)
        if (this->*k.field >= 0) return true;
    return false;
}

conv_override_t conv_override_t::over(const conv_override_t &o) const {
    conv_override_t r = *this;
    for (const conv_config_key_t &k : kConfigKeys)
        if (o.*k.field >= 0) r.*k.field = o.*k.field;
    return r;
}

/// The value of k that val gives; -1 for none.
int64_t key_value(const conv_config_key_t &k, const std::string &val) {
    if (k.kind == conv_key_kind_t::names) {
        for (int i = 0; i < k.count; ++i)
            if (val == k.names[i]) return i;
        return -1;
    }
    char *end = nullptr;
    errno = 0;
    const long long num = std::strtoll(val.c_str(), &end, 10);
    if (val.empty() || end == nullptr || *end != '\0' || errno == ERANGE)
        return -1;
    switch (k.kind) {
        case conv_key_kind_t::flag: return num == 0 || num == 1 ? num : -1;
        case conv_key_kind_t::values:
            for (int i = 0; i < k.count; ++i)
                if (num == k.values[i]) return num;
            return -1;
        default: return num >= k.lo && (k.hi == 0 || num <= k.hi) ? num : -1;
    }
}

/// The plan fields text's clauses set; each clause it ignores (of another
/// key, or of a value out of range) appended to ignored.
conv_override_t parse_override(
        const char *text, std::vector<std::string> &ignored) {
    conv_override_t o;
    if (text == nullptr) return o;
    std::string s(text);
    std::replace(s.begin(), s.end(), ',', ':');
    std::istringstream in(s);
    std::string clause;
    while (std::getline(in, clause, ':')) {
        if (clause.empty()) continue;
        const size_t eq = clause.find('=');
        const std::string key = clause.substr(0, eq);
        const std::string val
                = eq == std::string::npos ? "" : clause.substr(eq + 1);
        int64_t v = -1;
        const conv_config_key_t *k = nullptr;
        for (const conv_config_key_t &c : kConfigKeys)
            if (key == c.name) k = &c;
        if (k != nullptr) v = key_value(*k, val);
        if (v >= 0)
            o.*k->field = v;
        else
            ignored.push_back(clause);
    }
    return o;
}

constexpr const char *kConfigEnv = "ZENDNNL_CONV_NATIVE_CONFIG";
constexpr const char *kTuningEnv = "ZENDNNL_CONV_NATIVE_TUNING_FILE";
constexpr const char *kUarchEnv = "ZENDNNL_CONV_NATIVE_UARCH";
/// The items of the accel terms begin so (kNativeUarchAccelKeys).
constexpr const char *kAccelItemPrefix = "accel_";

/// The machine terms of the cost model: by default those of Zen 4 and Zen 5
/// class cores, the figures the heuristic's grid rule was ranked with; the
/// dot products a cycle of a family the native BRGEMM's machine model's,
/// where ZENDNNL_MATMUL_NATIVE_UARCH sets its paths; each item of
/// ZENDNNL_CONV_NATIVE_UARCH over both.
struct conv_terms_t {
    double ghz = 3.5;
    double int8_ipc = 2.0; ///< 512-bit dot products a cycle
    double bf16_ipc = 2.0;
    double loads_per_cycle = 3.0;
    double l2_bytes_per_cycle = 32.0;
    double copy_bytes_per_cycle = 8.0;
    double src_bytes_per_cycle = 16.0; ///< a thread's source, from L3
    double tile_cycles = 60.0; ///< call, zeroing, finish of a tile
    double fork_us = 5.0;
    double barrier_us = 2.0;
    double stage_remote = 3.0; ///< a staged row read in another domain
    double chunk_l1_kib = 48.0; ///< a chunk of blocks past it reads L2
    double filter_l1_kib = 32.0; ///< a thread's filter up to it stays in L1
    /// The accel engine's terms: the native BRGEMM's machine model's
    /// (native_plan_accel, items of ZENDNNL_MATMUL_NATIVE_UARCH), each accel
    /// item of ZENDNNL_CONV_NATIVE_UARCH over them.  Zero unless a machine's
    /// own probe sets them; while they are not priced, no plan of the accel
    /// engine is taken.
    matmul::native::native_accel_terms_t accel;
};

/// The dot products a cycle of each family, parallel to kConvFamilies.
struct conv_family_ipc_t {
    conv_family_t id;
    double conv_terms_t::*ipc;
};
constexpr conv_family_ipc_t kFamilyIpc[]
        = {{conv_family_t::bf16, &conv_terms_t::bf16_ipc},
                {conv_family_t::int8, &conv_terms_t::int8_ipc}};
static_assert(std::size(kFamilyIpc) == kConvFamilyCount && [] {
    for (size_t i = 0; i < std::size(kFamilyIpc); ++i)
        if (static_cast<size_t>(kFamilyIpc[i].id) != i) return false;
    return true;
}(), "every family has its dot products a cycle, at its index");

/// The planning steps of each family, its module's row; indexed by
/// conv_family_t.
constexpr conv_family_plan_t kFamilyPlans[]
        = {conv_bf16_family_plan(), conv_int8_family_plan()};

constexpr bool plans_in_order() {
    if (std::size(kFamilyPlans) != kConvFamilyCount) return false;
    for (size_t i = 0; i < std::size(kFamilyPlans); ++i)
        if (static_cast<size_t>(kFamilyPlans[i].family) != i
                || kFamilyPlans[i].tile_nr == nullptr)
            return false;
    return true;
}
static_assert(
        plans_in_order(), "a planning row per family, in the families' order");

/// An item of ZENDNNL_CONV_NATIVE_UARCH: the term it sets, above 0 (or at
/// least 0 where zero is) and at most max.
struct conv_term_t {
    const char *name;
    double conv_terms_t::*field;
    bool zero;
    double max;
};

constexpr conv_term_t kTerms[] = {{"ghz", &conv_terms_t::ghz, false, 10},
        {"int8_ipc", &conv_terms_t::int8_ipc, false, 64},
        {"bf16_ipc", &conv_terms_t::bf16_ipc, false, 64},
        {"loads_per_cycle", &conv_terms_t::loads_per_cycle, false, 64},
        {"l2_bytes_per_cycle", &conv_terms_t::l2_bytes_per_cycle, false, 4096},
        {"copy_bytes_per_cycle", &conv_terms_t::copy_bytes_per_cycle, false,
                4096},
        {"src_bytes_per_cycle", &conv_terms_t::src_bytes_per_cycle, false,
                4096},
        {"tile_cycles", &conv_terms_t::tile_cycles, true, 1e6},
        {"fork_us", &conv_terms_t::fork_us, true, 1e4},
        {"barrier_us", &conv_terms_t::barrier_us, true, 1e4},
        {"stage_remote", &conv_terms_t::stage_remote, true, 100},
        {"chunk_l1_kib", &conv_terms_t::chunk_l1_kib, false, 1 << 20},
        {"filter_l1_kib", &conv_terms_t::filter_l1_kib, false, 1 << 20}};

/// The terms of this machine and text (ZENDNNL_CONV_NATIVE_UARCH items,
/// comma separated; an accel item as the native BRGEMM's model reads it,
/// apply_native_uarch); an item of another name or value out of range is
/// ignored with a warning.
conv_terms_t parse_terms(const char *text) {
    conv_terms_t t;
    namespace mn = matmul::native;
    const mn::UarchParams &m = mn::native_plan_uarch();
    if (mn::native_dot_prices(m))
        for (size_t f = 0; f < kConvFamilyCount; ++f)
            t.*kFamilyIpc[f].ipc
                    = m.dot[static_cast<int>(kConvFamilies[f].path)].ipc;
    t.accel = mn::native_plan_accel();
    if (text == nullptr) return t;
    std::istringstream in(text);
    std::string item;
    while (std::getline(in, item, ',')) {
        // Spaces and tabs around an item are dropped, as apply_native_uarch
        // drops them.
        const size_t first = item.find_first_not_of(" \t");
        if (first == std::string::npos) continue;
        item = item.substr(first, item.find_last_not_of(" \t") + 1 - first);
        const size_t eq = item.find('=');
        const std::string key = item.substr(0, eq);
        if (key.rfind(kAccelItemPrefix, 0) == 0) {
            mn::UarchParams unused = m;
            std::string why;
            if (!mn::apply_native_uarch(unused, t.accel, item, why))
                log_warning(kUarchEnv, ": ignoring item '", item, "'");
            continue;
        }
        const std::string val
                = eq == std::string::npos ? "" : item.substr(eq + 1);
        char *end = nullptr;
        const double v = std::strtod(val.c_str(), &end);
        const conv_term_t *term = nullptr;
        for (const conv_term_t &c : kTerms)
            if (key == c.name) term = &c;
        const bool ok = term != nullptr && !val.empty() && end != nullptr
                && *end == '\0' && std::isfinite(v)
                && (term->zero ? v >= 0 : v > 0) && v <= term->max;
        if (ok)
            t.*term->field = v;
        else
            log_warning(kUarchEnv, ": ignoring item '", item, "'");
    }
    return t;
}

struct config_state_t {
    std::mutex m;
    bool read = false;
    conv_override_t o;
    conv_terms_t terms;
};

// The planner's process-wide state is never destroyed: a convolution planned
// from an exit handler, or by a thread still running at exit, finds it.
config_state_t &config_state() {
    static auto *s = new config_state_t;
    return *s;
}

/// The state of ZENDNNL_CONV_NATIVE_CONFIG and ZENDNNL_CONV_NATIVE_UARCH,
/// read with the first plan (or again by conv_native_reload_config).
config_state_t &read_config() {
    config_state_t &s = config_state();
    if (!s.read) {
        std::vector<std::string> ignored;
        s.o = parse_override(std::getenv(kConfigEnv), ignored);
        for (const std::string &clause : ignored)
            log_warning(kConfigEnv, ": ignoring clause '", clause, "'");
        s.terms = parse_terms(std::getenv(kUarchEnv));
        s.read = true;
    }
    return s;
}

conv_override_t current_override() {
    config_state_t &s = config_state();
    std::lock_guard<std::mutex> lock(s.m);
    return read_config().o;
}

conv_terms_t current_terms() {
    config_state_t &s = config_state();
    std::lock_guard<std::mutex> lock(s.m);
    return read_config().terms;
}

/// The fields of plan from its threads across the output channels on (tg of
/// them): the staging of a small padded output, the chunk of blocks, the
/// loop order and the items.
void plan_grid(const conv_problem_t &p, const conv_override_t &o, int64_t tg,
        conv_plan_t &plan) {
    const int64_t T = plan.threads;
    const int64_t ocb = ceil_div(p.oc, kConvBlockN);
    const int64_t bb = block_bytes(p);
    const int64_t half_l2 = l2_bytes() / 2;
    const int64_t m_all = p.n * p.oh * p.ow;
    const int64_t m_img = conv_flat_pixels(p);
    const bool padded = p.pt || p.pl || p.pb || p.pr;
    plan.oc_threads = tg;
    const int64_t tp = T / tg;
    if (o.staged < 0 && o.mode < 0 && padded
            && p.ow <= param(o.stage_max_ow, kStageMaxOw)
            && p.n * ceil_div(p.oh, plan.mr) < tp)
        plan.staged = true;
    const int64_t my_blocks = ceil_div(ocb, tg);
    int64_t g = std::min(my_blocks, std::max<int64_t>(1, half_l2 / bb));
    if (o.oc_blocks >= 0) g = std::min(o.oc_blocks, ocb);
    if (plan.nr == 64 && g % 2 == 1 && g < ocb) ++g;
    plan.oc_blocks = g;
    plan.tiles_outer = o.tiles_outer >= 0
            ? o.tiles_outer == 1
            : g * bb <= param(o.tiles_outer_kib, kTilesOuterKib) * 1024;
    // Items: units_per_thread per spatial share of the threads.
    const int64_t want = param(o.units_per_thread, kUnitsPerThread) * tp;
    switch (plan.mode) {
        case conv_mode_t::gemm: {
            // A thread's own pixels in chunks of about chunk_src_kib.
            const int64_t share = ceil_div(m_all, tp);
            const int64_t px_bytes
                    = p.ic_pad * conv_family(p.family).elem_bytes;
            const int64_t chunks = std::max<int64_t>(1,
                    ceil_div(share * px_bytes,
                            param(o.chunk_src_kib, kChunkSrcKib) * 1024));
            plan.chunk_pixels = o.chunk_pixels >= 0
                    ? std::min(o.chunk_pixels, m_all)
                    : round_up(ceil_div(share, chunks), plan.mr);
            plan.items = ceil_div(m_all, plan.chunk_pixels);
            break;
        }
        case conv_mode_t::flat: {
            const int64_t chunks = std::clamp<int64_t>(
                    ceil_div(want, p.n), 1, ceil_div(m_img, plan.mr));
            plan.chunk_pixels = o.chunk_pixels >= 0
                    ? std::min(o.chunk_pixels, m_img)
                    : round_up(ceil_div(m_img, chunks), plan.mr);
            plan.items = p.n * ceil_div(m_img, plan.chunk_pixels);
            break;
        }
        case conv_mode_t::rows: {
            // With border columns, groups of mr rows (their border columns
            // whole tiles) where they still give each spatial share one.
            const bool borders = !plan.staged && (p.pl > 0 || p.pr > 0);
            int64_t rg = borders && p.n * ceil_div(p.oh, plan.mr) >= tp
                    ? plan.mr
                    : 1;
            if (o.row_group >= 0) rg = std::min(o.row_group, p.oh);
            plan.row_group = rg;
            const int64_t units = p.n * ceil_div(p.oh, rg);
            const int64_t cap = ceil_div(p.ow, 4);
            // Groups are of about equal work: the fewest chunks of their rows
            // that leave the busiest spatial share at most 1/16 over the
            // mean, as chunks only shorten the rows' runs; else, and without
            // groups, kUnitsPerThread items per share.
            int64_t rc = 0;
            for (int64_t c = 1; rg > 1 && c <= cap && rc == 0; ++c)
                if (ceil_div(units * c, tp) * tp * 16 <= units * c * 17) rc = c;
            if (rc == 0)
                rc = units >= want
                        ? 1
                        : std::clamp<int64_t>(ceil_div(want, units), 1, cap);
            plan.row_chunks = rc;
            if (o.row_chunks >= 0)
                plan.row_chunks = std::min(o.row_chunks, p.ow);
            plan.items = units * plan.row_chunks;
            break;
        }
    }
}

/// Whether p's input must be staged: the stem's folded rows, or channels not
/// a multiple of the kernels' dot product.
bool must_stage_of(const conv_problem_t &p) {
    return p.fold_kw || p.ic % conv_family(p.family).k_step != 0;
}

/// Whether p may run as one GEMM: a 1x1 filter of stride 1, no padding, an
/// input that need not stage.
bool gemm_ok_of(const conv_problem_t &p) {
    const bool padded = p.pt || p.pl || p.pb || p.pr;
    return !must_stage_of(p) && p.kh == 1 && p.kw == 1 && p.sh == 1 && p.sw == 1
            && !padded;
}

/// Whether p's shape, under the overrides' staged (-1 for none), takes an
/// override's mode (0 rows, 1 flat, 2 gemm): gemm runs unstaged.
bool mode_takes(const conv_problem_t &p, int64_t mode, int64_t staged) {
    if (mode == 1) return p.sh == 1 && p.sw == 1;
    if (mode == 2) return gemm_ok_of(p) && staged != 1;
    return true;
}

/// The heuristic's plan of p, with o's fields where p allows them.
conv_plan_t make_plan(const conv_problem_t &p, const conv_override_t &o) {
    conv_plan_t plan;
    plan.threads = std::max(1, p.threads);
    const bool must_stage = must_stage_of(p);
    const bool gemm_ok = gemm_ok_of(p);

    plan.staged = must_stage;
    if (o.staged == 1) plan.staged = true;
    if (o.staged == 0 && !must_stage) plan.staged = false;
    // Flat (staged, stride 1) computes kw - 1 columns per row it does not
    // store, more than staged rows' shorter tiles cost: only by override.
    plan.mode = gemm_ok && !plan.staged ? conv_mode_t::gemm : conv_mode_t::rows;
    if (o.mode == 0) plan.mode = conv_mode_t::rows;
    if (o.mode == 1 && mode_takes(p, 1, o.staged)) {
        plan.mode = conv_mode_t::flat;
        plan.staged = true;
    }
    if (o.mode == 2 && mode_takes(p, 2, o.staged)) {
        plan.mode = conv_mode_t::gemm;
        plan.staged = false;
    }
    if (o.kernel >= 0)
        plan.kernel = o.kernel == 0 ? conv_kernel_kind_t::per_tap
                                    : conv_kernel_kind_t::brgemm;
    const int64_t ocb_all = ceil_div(p.oc, kConvBlockN);
    // The family's tile (its module's row), where the plan's kernels have
    // it; one block's otherwise.  The tile's rows are at most its kernels'.
    plan.nr = kFamilyPlans[static_cast<size_t>(p.family)].tile_nr(p, ocb_all);
    if (o.nr >= 0) plan.nr = static_cast<int>(o.nr);
    if (ocb_all < 2 || !conv_kernel_caps(p.family, plan.kernel, plan.nr))
        plan.nr = 32;
    // Each vec family has kernels of 32 columns of each kind
    // (conv_kernels_agree); an accel family's are found by its grid.
    static_assert(!kConvHasAccelFamilies,
            "the planner takes an accel family's kernels by its grid");
    const conv_kernel_caps_t &caps
            = *conv_kernel_caps(p.family, plan.kernel, plan.nr);
    const int64_t mr_cap = caps.max_mr;
    plan.mr = static_cast<int>(std::min(o.mr >= 0 ? o.mr : mr_cap, mr_cap));
    plan.engine = {caps.engine, caps.tile_mt, caps.tile_nt};
    // Streaming stores where the call's tensors leave the threads' L3 anyway:
    // cached stores would read each output line first.
    const int64_t out_elems = p.n * p.oh * p.ow * p.oc;
    const int64_t call_bytes = p.n * p.ih * p.iw * p.ic * p.src_bytes
            + out_elems * (2 + p.operand_bytes);
    const int64_t l3 = conv_native_team_l3_bytes(plan.threads);
    plan.stream = p.dst_dt == data_type_t::bf16 && p.fuses
            && plan.kernel == conv_kernel_kind_t::brgemm
            && (o.stream >= 0 ? o.stream == 1 : l3 > 0 && call_bytes > l3);

    const int64_t T = plan.threads;
    const int64_t ocb = ceil_div(p.oc, kConvBlockN);
    const int64_t bb = block_bytes(p);
    const int64_t half_l2 = l2_bytes() / 2;
    const int64_t m_all = p.n * p.oh * p.ow;
    const int64_t m_img = conv_flat_pixels(p);
    // Pixel tiles of the whole output: the spatial parallelism.
    const int64_t tiles = plan.mode == conv_mode_t::gemm
            ? ceil_div(m_all, plan.mr)
            : (plan.mode == conv_mode_t::flat
                              ? p.n * ceil_div(m_img, plan.mr)
                              : p.n * p.oh * ceil_div(p.ow, plan.mr));
    // oc_threads: the fewest (a power of two dividing T, at most the tiles
    // of nr columns) that leave each thread a share of the filter half of L2
    // keeps, more while the pixels give too few tiles per spatial share.
    const int64_t units = ceil_div(ocb, plan.nr / kConvBlockN);
    int64_t tg = 1;
    while (tg * 2 <= std::min(T, units) && T % (tg * 2) == 0
            && (ceil_div(ocb, tg) * bb > half_l2 || tiles < 2 * (T / tg)))
        tg *= 2;
    if (o.oc_threads >= 0) {
        if (T % o.oc_threads == 0) {
            plan_grid(p, o, o.oc_threads, plan);
            return plan;
        }
        log_warning("conv native: ignoring oc_threads=", o.oc_threads,
                ", which does not divide the ", T, " threads");
    }
    // The rule's grid, or one of more threads across the channels the model
    // times grid_gain_pct faster: on few pixels the rule leaves each thread a
    // few of them over many blocks, where more across the channels give each
    // thread runs of all its pixels over the blocks of one chunk (as oneDNN's
    // brgemm convolutions split a small batch).
    conv_plan_t best = plan;
    plan_grid(p, o, tg, best);
    double best_us = conv_native_plan_cost(p, best);
    const double gain
            = static_cast<double>(param(o.grid_gain_pct, kGridGainPct)) / 100.0;
    for (int64_t t = tg * 2; t <= std::min(T, units); t *= 2) {
        if (T % t != 0) continue;
        conv_plan_t c = plan;
        plan_grid(p, o, t, c);
        const double us = conv_native_plan_cost(p, c);
        if (us < best_us * (1.0 - gain)) {
            best = c;
            best_us = us;
        }
    }
    return best;
}

/// Every field of a problem the plan reads.
struct plan_key_t {
    std::array<int64_t, 25> v;
    bool operator==(const plan_key_t &o) const { return v == o.v; }
};

struct plan_key_hash_t {
    size_t operator()(const plan_key_t &k) const {
        uint64_t h = 1469598103934665603ull;
        for (int64_t x : k.v)
            h = (h ^ static_cast<uint64_t>(x)) * 1099511628211ull;
        return static_cast<size_t>(h);
    }
};

plan_key_t problem_key(const conv_problem_t &p) {
    return {{int64_t(p.family), int64_t(p.src_signed), int64_t(p.dst_dt), p.n,
            p.ih, p.iw, p.ic, p.oh, p.ow, p.oc, p.kh, p.kw, p.sh, p.sw, p.dh,
            p.dw, p.pt, p.pl, p.pb, p.pr, int64_t(p.fold_kw), p.threads,
            p.src_bytes, p.operand_bytes, int64_t(p.fuses)}};
}

std::mutex &plan_mutex() {
    static auto *m = new std::mutex;
    return *m;
}

std::unordered_map<plan_key_t, conv_plan_t, plan_key_hash_t> &plan_cache() {
    static auto *c
            = new std::unordered_map<plan_key_t, conv_plan_t, plan_key_hash_t>;
    return *c;
}

/// The values of a numeric match key: any of these ranges, bounds included.
using match_ranges_t = std::vector<std::pair<int64_t, int64_t>>;

/// One entry of the tuning file: the fields a problem matches (any other
/// field takes any value) and the plan fields it sets.
struct tuning_entry_t {
    std::vector<std::pair<std::string, match_ranges_t>> numbers;
    std::vector<std::pair<std::string, std::string>> names;
    conv_override_t o;
};

/// An integer JSON value of int64_t (an unsigned one past it is none).
bool int64_of(const nlohmann::json &v, int64_t &out) {
    if (v.is_number_unsigned()) {
        const uint64_t u = v.get<uint64_t>();
        if (u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
            return false;
        out = static_cast<int64_t>(u);
        return true;
    }
    if (!v.is_number_integer()) return false;
    out = v.get<int64_t>();
    return true;
}

/// The ranges of a numeric match value: an integer, a non-empty array of
/// them, or an object of "min" and "max" (either or both, min at most max),
/// each of int64_t; false for another value.
bool match_ranges(const nlohmann::json &v, match_ranges_t &out) {
    int64_t x = 0;
    if (int64_of(v, x)) {
        out.emplace_back(x, x);
        return true;
    }
    if (v.is_array()) {
        for (const nlohmann::json &e : v) {
            if (!int64_of(e, x)) return false;
            out.emplace_back(x, x);
        }
        return !v.empty();
    }
    if (!v.is_object() || v.empty()) return false;
    int64_t lo = std::numeric_limits<int64_t>::min();
    int64_t hi = std::numeric_limits<int64_t>::max();
    for (auto it = v.begin(); it != v.end(); ++it) {
        if (!int64_of(it.value(), x)) return false;
        if (it.key() == "min")
            lo = x;
        else if (it.key() == "max")
            hi = x;
        else
            return false;
    }
    out.emplace_back(lo, hi);
    return lo <= hi;
}

/// The most entries of a tuning file read, and the most warnings of its
/// entries logged: the native BRGEMM's limits.
constexpr size_t kMaxTuningEntries = 65536;
constexpr size_t kMaxEntryWarnings = 16;

struct tuning_state_t {
    std::mutex m;
    bool read = false;
    std::vector<tuning_entry_t> entries;
};

tuning_state_t &tuning_state() {
    static auto *s = new tuning_state_t;
    return *s;
}

/// The numeric match field key of p; false for a key of no number.
bool number_of(const conv_problem_t &p, const std::string &key, int64_t &v) {
    const std::pair<const char *, int64_t> fields[] = {{"n", p.n}, {"ih", p.ih},
            {"iw", p.iw}, {"ic", p.ic}, {"oh", p.oh}, {"ow", p.ow},
            {"oc", p.oc}, {"kh", p.kh}, {"kw", p.kw}, {"sh", p.sh},
            {"sw", p.sw}, {"dh", p.dh}, {"dw", p.dw}, {"pt", p.pt},
            {"pl", p.pl}, {"pb", p.pb}, {"pr", p.pr}, {"threads", p.threads}};
    for (const auto &f : fields)
        if (key == f.first) {
            v = f.second;
            return true;
        }
    return false;
}

/// The named match field key of p; false for a key of no name.
bool name_of(const conv_problem_t &p, const std::string &key, std::string &v) {
    if (key == "family") {
        v = conv_family_name(p.family);
        return true;
    }
    if (key == "src") {
        v = conv_src_name(p.family, p.src_signed);
        return true;
    }
    if (key == "dst") {
        v = conv_type_name(p.dst_dt);
        return true;
    }
    return false;
}

/// Whether a call's named match field key can be v: a name name_of gives,
/// of a family, an input of one, or an output of a route.
bool name_of_a_call(const std::string &key, const std::string &v) {
    for (const conv_family_desc_t &f : kConvFamilies)
        if ((key == "family" && v == f.name)
                || (key == "src"
                        && (v == f.src_names[0] || v == f.src_names[1])))
            return true;
    if (key == "dst")
        for (const conv_route_desc_t &r : kConvRoutes)
            for (const data_type_t t : kConvTableTypes)
                if ((r.dst_types & conv_type_bit(t)) != 0
                        && v == conv_type_name(t))
                    return true;
    return false;
}

/// Why an entry's match makes it skipped (not an object; a key of no match
/// field; a value of the other kind, a name no call has, or a number
/// match_ranges does not read); empty when t takes it.
std::string read_match(const nlohmann::json &match, tuning_entry_t &t) {
    if (!match.is_object()) return "the match is not an object";
    const conv_problem_t none {};
    for (auto it = match.begin(); it != match.end(); ++it) {
        const std::string key = matmul::native::native_name_text(it.key());
        std::string name;
        int64_t number = 0;
        match_ranges_t ranges;
        if (name_of(none, it.key(), name)) {
            if (!it.value().is_string()
                    || !name_of_a_call(it.key(), it.value().get<std::string>()))
                return "match " + key + " is not a name a call has";
            t.names.emplace_back(it.key(), it.value().get<std::string>());
        } else if (!number_of(none, it.key(), number)) {
            return "match " + key + " is no match key";
        } else if (!match_ranges(it.value(), ranges)) {
            return "match " + key
                    + " is neither an integer, a list of them nor a min-max "
                      "object";
        } else {
            t.numbers.emplace_back(it.key(), std::move(ranges));
        }
    }
    return "";
}

/// The entries of the tuning file at path, as load_tuning reads them; throws
/// what the JSON library or an allocation throws.
std::vector<tuning_entry_t> read_tuning(const char *path) {
    namespace mn = matmul::native;
    std::vector<tuning_entry_t> out;
    std::string text;
    if (const std::string why = mn::native_tuning_text(path, text);
            !why.empty()) {
        log_warning(kTuningEnv, ": ", path, " ignored: ", why);
        return out;
    }
    const nlohmann::json doc
            = nlohmann::json::parse(text.begin(), text.end(), nullptr, false);
    const auto field = [&doc](const char *key) -> const nlohmann::json * {
        if (!doc.is_object()) return nullptr;
        const auto it = doc.find(key);
        return it == doc.end() ? nullptr : &*it;
    };
    const nlohmann::json *format = field("format");
    const nlohmann::json *version = field("version");
    const nlohmann::json *entries = field("entries");
    const int64_t v = version != nullptr && version->is_number_integer()
            ? version->get<int64_t>()
            : 0;
    if (format == nullptr || !format->is_string()
            || format->get<std::string>() != kConvTuningFormat
            || (v != kConvTuningVersion && v != kConvTuningUncheckedVersion)
            || entries == nullptr || !entries->is_array()) {
        log_warning(kTuningEnv, ": ", path, " is not a ", kConvTuningFormat,
                " version ", kConvTuningVersion, " (or ",
                kConvTuningUncheckedVersion, ") file");
        return out;
    }
    const nlohmann::json *hardware = field("hardware");
    if (v == kConvTuningVersion && hardware != nullptr) {
        const auto &hw = mn::native_hw();
        const std::string why
                = mn::native_hardware_refusal(hardware->dump(), hw);
        if (!why.empty()) {
            log_warning(kTuningEnv, ": ", path,
                    " ignored: it does not apply to this CPU: ", why,
                    " (this CPU: ", mn::native_hardware_text(hw), ")");
            return out;
        }
    }
    size_t skipped = 0, warnings = 0;
    const auto warn
            = [&warnings](const std::string &where, const std::string &what) {
        if (++warnings <= kMaxEntryWarnings) log_warning(where, ": ", what);
    };
    const size_t n = std::min(entries->size(), kMaxTuningEntries);
    if (entries->size() > n)
        log_warning(kTuningEnv, ": ", path, ": only the first ", n, " of ",
                entries->size(), " entries are read");
    for (size_t i = 0; i < n; ++i) {
        const nlohmann::json &e = (*entries)[i];
        std::string where = std::string(kTuningEnv) + ": " + path + " entry "
                + std::to_string(i);
        if (e.is_object()) {
            const auto id = e.find("id");
            if (id != e.end() && id->is_string())
                where += " (" + mn::native_name_text(id->get<std::string>())
                        + ")";
        }
        const auto config = e.is_object() ? e.find("config") : e.end();
        tuning_entry_t t;
        std::string why;
        if (config == e.end() || !config->is_string()) {
            why = "no config string";
        } else if (const auto match = e.find("match"); match != e.end()) {
            why = read_match(*match, t);
        }
        if (why.empty()) {
            std::vector<std::string> ignored;
            t.o = parse_override(config->get<std::string>().c_str(), ignored);
            for (const std::string &clause : ignored)
                warn(where,
                        "ignoring clause '" + mn::native_name_text(clause)
                                + "'");
            if (!t.o.any()) why = "its config sets no key";
        }
        if (!why.empty()) {
            warn(where, why + "; skipped");
            ++skipped;
            continue;
        }
        out.push_back(std::move(t));
    }
    if (warnings > kMaxEntryWarnings)
        log_warning(kTuningEnv, ": ", path, ": ", warnings - kMaxEntryWarnings,
                " more warnings of its entries");
    log_info(kTuningEnv, ": ", path, ": ", out.size(), " entries kept, ",
            skipped, " skipped");
    return out;
}

/// The entries of the tuning file at path; empty, with a warning, for a file
/// matmul::native::native_tuning_text refuses (not a regular file, larger
/// than 64 MiB, too deep or of too many values), one that is not a tuning
/// file of this format and of version 1 or 2, one of version 2 with a
/// hardware block that does not hold on this CPU, or one that cannot be
/// loaded. An entry without a config string, of a match read_match refuses
/// (none matches every call), or whose config sets no key, is skipped; past
/// kMaxTuningEntries entries are not read, and past kMaxEntryWarnings
/// warnings of its entries are counted only. Never throws.
std::vector<tuning_entry_t> load_tuning(const char *path) {
    if (path == nullptr || *path == '\0') return {};
    try {
        return read_tuning(path);
    } catch (...) {
        log_warning(kTuningEnv, ": ", path, " ignored: it could not be loaded");
    }
    return {};
}

/// The plan fields of the first tuning entry p matches; none set when the
/// file has none (or there is no file).
conv_override_t tuned_override(const conv_problem_t &p) {
    tuning_state_t &s = tuning_state();
    std::lock_guard<std::mutex> lock(s.m);
    if (!s.read) {
        s.entries = load_tuning(std::getenv(kTuningEnv));
        s.read = true;
    }
    for (const tuning_entry_t &e : s.entries) {
        bool match = true;
        for (const auto &f : e.numbers) {
            int64_t v;
            bool in = false;
            if (match && number_of(p, f.first, v))
                for (const auto &r : f.second)
                    in = in || (v >= r.first && v <= r.second);
            match = match && in;
        }
        for (const auto &f : e.names) {
            std::string v;
            match = match && name_of(p, f.first, v) && v == f.second;
        }
        if (match) return e.o;
    }
    return conv_override_t {};
}

/// The names of the types of set, a mask of conv_type_bit.
std::vector<std::string> type_names(uint32_t set) {
    std::vector<std::string> names;
    for (const data_type_t t : kConvTableTypes)
        if ((set & conv_type_bit(t)) != 0)
            names.emplace_back(conv_type_name(t));
    return names;
}

/// The families of the schema dump, in kConvFamilies' order.
nlohmann::json families_json() {
    namespace mn = matmul::native;
    nlohmann::json out = nlohmann::json::array();
    for (size_t i = 0; i < kConvFamilyCount; ++i) {
        const conv_family_desc_t &f = kConvFamilies[i];
        const conv_family_engine_t &e = kConvFamilyEngines[i];
        std::vector<std::string> ops;
        for (int op = 0; op < mn::kNativeAccelOps; ++op)
            if ((e.accel_ops
                        & mn::native_accel_op_bit(
                                static_cast<mn::native_accel_op_t>(op)))
                    != 0)
                ops.emplace_back(mn::kNativeAccelOpNames[op]);
        out.push_back({{"name", f.name}, {"src", type_names(f.src_types)},
                {"wei", conv_type_name(conv_format(f.format).wei_dt)},
                {"acc", conv_type_name(f.acc_dt)}, {"elem_bytes", f.elem_bytes},
                {"k_step", f.k_step}, {"format", conv_format(f.format).name},
                {"src_zp", f.src_zp},
                {"isa",
                        f.isa.name != nullptr ? nlohmann::json(f.isa.name)
                                              : nlohmann::json()},
                {"path", mn::kNativeDotPathNames[static_cast<int>(f.path)]},
                {"max_k", f.max_k}, {"wide_nr", f.wide_nr},
                {"engine", mn::kNativeEngineNames[static_cast<int>(e.engine)]},
                {"acc_home", mn::kNativeAccHomeNames[static_cast<int>(e.acc)]},
                {"a_layout",
                        mn::kNativeALayoutNames[static_cast<int>(e.a_layout)]},
                {"accel_ops", ops}});
    }
    return out;
}

/// The formats of the schema dump, in kConvFormats' order: a block's
/// columns and words, the native BRGEMM format whose words they are, and
/// its sides in order.
nlohmann::json formats_json() {
    nlohmann::json out = nlohmann::json::array();
    for (const conv_format_desc_t &f : kConvFormats) {
        const conv_block_desc_t &b = conv_block(f.id);
        nlohmann::json sides = nlohmann::json::array();
        for (int i = 0; i < b.side_count; ++i)
            sides.push_back({{"kind",
                                     kConvSideKindNames[static_cast<int>(
                                             b.sides[i].kind)]},
                    {"at",
                            kConvSidePlaceNames[static_cast<int>(
                                    b.sides[i].at)]},
                    {"entry_bytes", b.sides[i].entry_bytes}});
        out.push_back({{"name", f.name}, {"wei", conv_type_name(f.wei_dt)},
                {"elem_bytes", f.elem_bytes}, {"k_per_word", f.k_per_word},
                {"cols", b.cols},
                {"words", matmul::native::native_format(f.words).name},
                {"sides", sides}});
    }
    return out;
}

/// The kernels of the schema dump, in kConvKernels' order.
nlohmann::json kernels_json() {
    nlohmann::json out = nlohmann::json::array();
    for (const conv_kernel_caps_t &c : kConvKernels)
        out.push_back({{"family", conv_family_name(c.family)},
                {"kind", conv_kernel_name(c.kind)},
                {"engine",
                        matmul::native::kNativeEngineNames[static_cast<int>(
                                c.engine)]},
                {"nr", c.nr}, {"max_mr", c.max_mr}, {"tile_mt", c.tile_mt},
                {"tile_nt", c.tile_nt}});
    return out;
}

/// The accel terms a of the schema dump's uarch block, as the native
/// BRGEMM's dump gives them: a rate per op, the other terms, and whether
/// they price a plan.
nlohmann::json accel_json(const matmul::native::native_accel_terms_t &a) {
    namespace mn = matmul::native;
    nlohmann::json rate = nlohmann::json::object();
    for (int i = 0; i < mn::kNativeAccelOps; ++i)
        rate[mn::kNativeAccelOpNames[i]] = a.rate[i];
    return {{"rate", rate}, {"latency", a.latency}, {"drain", a.drain},
            {"panel", a.panel}, {"session", a.session}, {"smt_pct", a.smt_pct},
            {"priced", a.priced()}};
}

/// The accel items of ZENDNNL_CONV_NATIVE_UARCH: a rate per op
/// ("accel_<op>_rate"), then the other terms, each with its bounds.
nlohmann::json accel_keys_json() {
    namespace mn = matmul::native;
    nlohmann::json terms = nlohmann::json::object();
    for (size_t i = 0; i < std::size(mn::kNativeUarchAccelKeys); ++i)
        terms[std::string(kAccelItemPrefix) + mn::kNativeUarchAccelKeys[i]]
                = {{"min", 1}, {"max", mn::kNativeUarchAccelMax[i]},
                        {"whole", true}};
    return {{"ops",
                    std::vector<std::string>(
                            std::begin(mn::kNativeAccelOpNames),
                            std::end(mn::kNativeAccelOpNames))},
            {"rate", {{"above", 0}, {"max", mn::kNativeUarchMaxIpc}}},
            {"terms", terms}};
}

/// The routes of the schema dump, in kConvRoutes' order.
nlohmann::json routes_json() {
    nlohmann::json out = nlohmann::json::array();
    for (size_t i = 0; i < std::size(kConvRoutes); ++i) {
        const conv_route_desc_t &r = kConvRoutes[i];
        out.push_back({{"name", r.name}, {"family", conv_family_name(r.family)},
                {"dst", type_names(r.dst_types)},
                {"rows",
                        matmul::native::kNativeRowsNames[static_cast<int>(
                                kConvRouteRows[i])]}});
    }
    return out;
}

} // namespace

int64_t conv_staged_rows(const conv_problem_t &p) {
    return (p.oh - 1) * p.sh + (p.kh - 1) * p.dh + 1;
}

int64_t conv_staged_cols(const conv_problem_t &p) {
    return (p.ow - 1) * p.sw + (p.kw - 1) * p.dw + 1;
}

int64_t conv_flat_pixels(const conv_problem_t &p) {
    return (p.oh - 1) * conv_staged_cols(p) + p.ow;
}

conv_plan_t conv_native_plan(const conv_problem_t &p, bool *created) {
    const plan_key_t key = problem_key(p);
    if (created) *created = false;
    {
        std::lock_guard<std::mutex> lock(plan_mutex());
        auto it = plan_cache().find(key);
        if (it != plan_cache().end()) return it->second;
    }
    // ZENDNNL_CONV_NATIVE_CONFIG over the tuning file over the heuristic,
    // field by field. An oc_threads of the variable that does not divide the
    // threads, and a mode p's shape and the layered staged do not take, are
    // ignored before, as a clause out of range is: the file's stand.
    conv_override_t env = current_override();
    conv_override_t file = tuned_override(p);
    // A key of other families than p's concerns none of its plans.
    for (const conv_config_key_t &k : kConfigKeys)
        if (!k.concerns(p.family)) env.*k.field = file.*k.field = -1;
    const int threads = std::max(1, p.threads);
    if (env.oc_threads > 0 && threads % env.oc_threads != 0) {
        log_warning(kConfigEnv, ": ignoring oc_threads=", env.oc_threads,
                ", which does not divide the ", threads, " threads");
        env.oc_threads = -1;
    }
    const int64_t staged = env.staged >= 0 ? env.staged : file.staged;
    if (env.mode >= 0 && !mode_takes(p, env.mode, staged)) env.mode = -1;
    conv_plan_t plan = make_plan(p, file.over(env));
    plan.source = file.any() ? (env.any() ? "tuned+override" : "tuned")
                             : (env.any() ? "override" : "heuristic");
    std::lock_guard<std::mutex> lock(plan_mutex());
    if (plan_cache().size() >= kMaxCachedPlans) plan_cache().clear();
    if (plan_cache().emplace(key, plan).second && created) *created = true;
    return plan;
}

void conv_native_reload_config() {
    {
        config_state_t &s = config_state();
        std::lock_guard<std::mutex> lock(s.m);
        s.read = false;
        read_config();
    }
    {
        tuning_state_t &t = tuning_state();
        std::lock_guard<std::mutex> lock(t.m);
        t.entries = load_tuning(std::getenv(kTuningEnv));
        t.read = true;
    }
    std::lock_guard<std::mutex> lock(plan_mutex());
    plan_cache().clear();
}

double conv_native_plan_cost(const conv_problem_t &p, const conv_plan_t &plan) {
    const conv_terms_t t = current_terms();
    const double dots_per_cycle
            = t.*kFamilyIpc[static_cast<size_t>(p.family)].ipc;
    conv_pack_geom_t g;
    if (!conv_pack_geom(p.family, p.ic, p.oc, p.kh, p.kw, g)) return 0.0;
    const int64_t T = std::max(1, plan.threads);
    const int64_t tg = std::max<int64_t>(1, plan.oc_threads);
    const int64_t tp = std::max<int64_t>(1, T / tg);
    const int64_t mr = std::clamp(plan.mr, 1, kConvMaxMr);
    // Pixels of a thread's items and the tiles they take.
    int64_t tiles_row = 0, border_tiles = 0;
    if (plan.mode == conv_mode_t::rows) {
        if (plan.staged || (p.pl == 0 && p.pr == 0)) {
            tiles_row = ceil_div(p.ow, mr);
        } else {
            // The border columns take tiles of their own: one per row, or
            // with row groups, each column of a group's rows its own tiles.
            const int64_t left = ceil_div(p.pl, p.sw);
            const int64_t right
                    = std::min<int64_t>(p.ow - left, ceil_div(p.pr, p.sw));
            const int64_t rg = std::clamp<int64_t>(plan.row_group, 1, p.oh);
            tiles_row = ceil_div(std::max<int64_t>(1, p.ow - left - right), mr);
            border_tiles = p.n * ceil_div(p.oh, rg) * (left + right)
                    * ceil_div(rg, mr);
        }
    }
    const int64_t all_tiles = plan.mode == conv_mode_t::rows
            ? p.n * p.oh * tiles_row + border_tiles
            : (plan.mode == conv_mode_t::gemm
                              ? ceil_div(p.n * p.oh * p.ow, mr)
                              : p.n * ceil_div(conv_flat_pixels(p), mr));
    const int64_t my_tiles = ceil_div(all_tiles, tp);
    const int64_t my_blocks = ceil_div(ceil_div(g.blocks, tg), plan.nr / 32);
    // A tile per block: the dot products at the slower of the dot and load
    // ports, then its fixed cycles, and its filter bytes from L2 when the
    // thread's chunk of blocks outgrows L1.
    const double steps = static_cast<double>(g.taps * g.k_groups);
    const double nv = plan.nr / 16.0;
    const double dots = steps
            * std::max(nv * mr / dots_per_cycle, (nv + mr) / t.loads_per_cycle);
    const int64_t chunk_bytes = plan.oc_blocks * g.block_bytes;
    const double l2 = static_cast<double>(chunk_bytes) > t.chunk_l1_kib * 1024
            ? steps * kConvGroupBytes * (plan.nr / 32) / t.l2_bytes_per_cycle
            : 0.0;
    double cycles = static_cast<double>(my_tiles * my_blocks)
            * (std::max(dots, l2) + t.tile_cycles);
    // The source a thread reads, once per chunk of its blocks: each of its
    // pixels the input rows its taps cover (oc_threads threads read each).
    const double src_px = static_cast<double>(p.ic_pad)
            * conv_family(p.family).elem_bytes
            * (plan.mode == conv_mode_t::gemm ? 1 : p.kh * p.sw);
    const double passes = static_cast<double>(ceil_div(
            ceil_div(g.blocks, tg), std::max<int64_t>(1, plan.oc_blocks)));
    cycles += static_cast<double>(p.n * p.oh * p.ow) / tp * src_px * passes
            / t.src_bytes_per_cycle;
    // The filter a thread loads from L2 for each of its items, or once where
    // its blocks stay in L1 beside the source.
    const double my_filter
            = static_cast<double>(ceil_div(g.blocks, tg) * g.block_bytes);
    const double my_items = static_cast<double>(
            std::max<int64_t>(1, ceil_div(plan.items, tp)));
    cycles += (my_filter <= t.filter_l1_kib * 1024 ? 1.0 : my_items) * my_filter
            / t.l2_bytes_per_cycle;
    double us = t.fork_us + cycles / (t.ghz * 1e3);
    if (plan.staged) {
        const double bytes = static_cast<double>(p.n * conv_staged_rows(p)
                * conv_staged_cols(p) * p.ic_pad
                * conv_family(p.family).elem_bytes);
        us += t.barrier_us
                + t.stage_remote * bytes / T / t.copy_bytes_per_cycle
                        / (t.ghz * 1e3);
    }
    return us;
}

std::string conv_native_tuning_schema() {
    const auto &hw = matmul::native::native_hw();
    nlohmann::json doc;
    doc["format"] = "zendnnl-native-conv-schema";
    doc["version"] = 1;
    doc["tuning_format"] = kConvTuningFormat;
    doc["tuning_version"] = kConvTuningVersion;
    doc["tuning_versions"] = {kConvTuningUncheckedVersion, kConvTuningVersion};
    doc["hardware_keys"] = matmul::native::kNativeHardwareKeys;
    doc["isa_names"] = matmul::native::kNativeIsaNames;
    doc["families"] = families_json();
    doc["formats"] = formats_json();
    doc["kernels"] = kernels_json();
    doc["routes"] = routes_json();
    doc["a_preps"] = kConvAPrepNames;
    nlohmann::json keys = nlohmann::json::object();
    for (const conv_config_key_t &k : kConfigKeys) {
        nlohmann::json &j = keys[k.name];
        if (k.families != kKeyEveryFamily) {
            std::vector<std::string> names;
            for (const conv_family_desc_t &f : kConvFamilies)
                if (k.concerns(f.id)) names.emplace_back(f.name);
            j["families"] = names;
        }
        switch (k.kind) {
            case conv_key_kind_t::names:
                j["type"] = "enum";
                j["values"]
                        = std::vector<std::string>(k.names, k.names + k.count);
                if (k.fallback_name != nullptr) j["default"] = k.fallback_name;
                break;
            case conv_key_kind_t::flag: j["type"] = "flag"; break;
            case conv_key_kind_t::values:
                j["type"] = "enum";
                j["values"]
                        = std::vector<int64_t>(k.values, k.values + k.count);
                break;
            case conv_key_kind_t::range:
                j["type"] = "int";
                j["min"] = k.lo;
                if (k.hi != 0) j["max"] = k.hi;
                if (k.max_at_nr64 != 0) j["max_at_nr64"] = k.max_at_nr64;
                if (k.divides_threads) j["divides"] = "threads";
                if (k.fallback >= 0) j["default"] = k.fallback;
                break;
        }
    }
    doc["config_keys"] = keys;
    nlohmann::json terms = nlohmann::json::object();
    const conv_terms_t defaults, current = current_terms();
    for (const conv_term_t &k : kTerms)
        terms[k.name] = {{"min", 0}, {"min_inclusive", k.zero}, {"max", k.max},
                {"default", defaults.*k.field}};
    doc["uarch_keys"] = terms;
    doc["uarch_accel_keys"] = accel_keys_json();
    doc["uarch_env"] = kUarchEnv;
    nlohmann::json uarch = nlohmann::json::object();
    for (const conv_term_t &k : kTerms)
        uarch[k.name] = current.*k.field;
    uarch["accel"] = accel_json(current.accel);
    doc["uarch"] = uarch;
    doc["match_keys"] = {"family", "src", "dst", "n", "ih", "iw", "ic", "oh",
            "ow", "oc", "kh", "kw", "sh", "sw", "dh", "dw", "pt", "pl", "pb",
            "pr", "threads"};
    doc["plan_line"] = {"kernel", "mode", "staged", "tiles_outer", "stream",
            "nr", "mr", "oc_threads", "oc_blocks", "row_group", "row_chunks",
            "chunk_pixels", "items", "threads", "source", "model_us"};
    doc["hardware"] = {{"l1d_kib", hw.uarch.l1d_bytes / 1024},
            {"l2_kib", hw.uarch.l2_bytes / 1024},
            {"l3_kib", hw.uarch.l3_domain_bytes / 1024},
            {"l3_threads", hw.l3_domain_threads},
            {"logical_cpus", hw.logical_cpus},
            {"avx512vnni", hw.uarch.avx512vnni},
            {"avx512bf16", hw.uarch.avx512bf16}};
    return doc.dump(2);
}

int64_t conv_native_team_l3_bytes(int threads) {
    namespace mn = matmul::native;
    const mn::native_hw_t &hw = mn::native_hw();
    const mn::UarchParams u
            = mn::native_team_uarch(mn::native_plan_uarch(hw), hw, threads);
    if (u.l3_domain_bytes <= 0) return 0;
    // SMT siblings and threads past the cores share the cores' domains.
    const int64_t team = u.physical_cores > 0
            ? std::min<int64_t>(threads, u.physical_cores)
            : threads;
    const int64_t cores = u.l3_domain_cores > 0
            ? u.l3_domain_cores
            : std::max(1, u.family_l3_cores);
    return ceil_div(std::max<int64_t>(team, 1), cores) * u.l3_domain_bytes;
}

std::string conv_native_plan_line(
        const conv_problem_t &p, const conv_plan_t &plan) {
    std::ostringstream os;
    os << "[CONV.NATIVE] " << conv_family_name(p.family)
       << " src=" << conv_src_name(p.family, p.src_signed) << " n=" << p.n
       << " in=" << p.ih << 'x' << p.iw << 'x' << p.ic << " out=" << p.oh << 'x'
       << p.ow << 'x' << p.oc << " k=" << p.kh << 'x' << p.kw << " s=" << p.sh
       << 'x' << p.sw << " d=" << p.dh << 'x' << p.dw << " pad=" << p.pt << ','
       << p.pl << ',' << p.pb << ',' << p.pr << " fold_kw=" << p.fold_kw
       << " kernel=" << conv_kernel_name(plan.kernel)
       << " mode=" << conv_mode_name(plan.mode) << " staged=" << plan.staged
       << " tiles_outer=" << plan.tiles_outer << " stream=" << plan.stream
       << " nr=" << plan.nr << " mr=" << plan.mr
       << " oc_threads=" << plan.oc_threads << " oc_blocks=" << plan.oc_blocks
       << " row_group=" << plan.row_group << " row_chunks=" << plan.row_chunks
       << " chunk_pixels=" << plan.chunk_pixels << " items=" << plan.items
       << " threads=" << plan.threads << " source=" << plan.source
       << " model_us=" << conv_native_plan_cost(p, plan);
    return os.str();
}

} // namespace native
} // namespace conv
} // namespace lowoha
} // namespace zendnnl
