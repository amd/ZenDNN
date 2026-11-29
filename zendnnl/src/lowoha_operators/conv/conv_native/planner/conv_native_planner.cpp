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
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <mutex>
#include <sstream>
#include <string>
#include "lowoha_operators/conv/conv_native/kernel/conv_native_kernels.hpp"
#include "lowoha_operators/conv/lowoha_conv_utils.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_hw.hpp"
#include "nlohmann/json.hpp"
#include <unordered_map>

namespace zendnnl {
namespace lowoha {
namespace conv {
namespace native {

namespace {

constexpr size_t kMaxCachedPlans = 4096;
/// Items per thread the plan aims for: a thread takes a contiguous run of
/// items, so finer items cost little reuse and bound the imbalance.
constexpr int64_t kUnitsPerThread = 8;
/// Output columns up to which a padded convolution stages its input when its
/// rows are too few for row groups: there the border tiles (a third of a
/// 7-wide row) cost more than the copy. On wider rows, or in row groups (the
/// border columns in whole tiles), the copy costs more: the threads read
/// rows other threads (of other L3 domains) just wrote.
constexpr int64_t kStageMaxOw = 7;
/// Filter bytes of a group up to which tiles run outer: the group's blocks
/// stay in L1 while every block of a tile runs, which writes its pixels'
/// outputs whole.
constexpr int64_t kTilesOuterBytes = 32 * 1024;
/// How much faster the cost model must time another grid than the rule's
/// for the heuristic to take it.
constexpr double kGridGain = 0.05;
/// Source bytes of a gemm chunk: it stays in L2 while the thread's blocks
/// run over it, and fewer, longer chunks run longer runs.
constexpr int64_t kChunkSrcBytes = 64 * 1024;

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

/// The plan fields ZENDNNL_CONV_NATIVE_CONFIG sets; -1 where it sets none.
struct conv_override_t {
    int kernel = -1;
    int mode = -1;
    int staged = -1;
    int tiles_outer = -1;
    int nr = -1;
    int mr = -1;
    int64_t oc_threads = -1;
    int64_t oc_blocks = -1;
    int64_t row_group = -1;
    int64_t row_chunks = -1;
    int64_t chunk_pixels = -1;
    bool any() const {
        return kernel >= 0 || mode >= 0 || staged >= 0 || tiles_outer >= 0
                || nr >= 0 || mr >= 0 || oc_threads >= 0 || oc_blocks >= 0
                || row_group >= 0 || row_chunks >= 0 || chunk_pixels >= 0;
    }
};

conv_override_t parse_override(const char *text, const std::string &source) {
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
        char *end = nullptr;
        errno = 0;
        const long long num = std::strtoll(val.c_str(), &end, 10);
        const bool is_num
                = !val.empty() && end && *end == '\0' && errno != ERANGE;
        const bool flag = is_num && (num == 0 || num == 1);
        bool ok = true;
        if (key == "kernel" && (val == "per_tap" || val == "brgemm"))
            o.kernel = val == "per_tap" ? 0 : 1;
        else if (key == "mode"
                && (val == "rows" || val == "flat" || val == "gemm"))
            o.mode = val == "rows" ? 0 : (val == "flat" ? 1 : 2);
        else if (key == "staged" && flag)
            o.staged = static_cast<int>(num);
        else if (key == "tiles_outer" && flag)
            o.tiles_outer = static_cast<int>(num);
        else if (key == "nr" && is_num && (num == 32 || num == 64))
            o.nr = static_cast<int>(num);
        else if (key == "mr" && is_num && num >= 1 && num <= kConvMaxMr)
            o.mr = static_cast<int>(num);
        else if (key == "oc_threads" && is_num && num >= 1)
            o.oc_threads = num;
        else if (key == "oc_blocks" && is_num && num >= 1)
            o.oc_blocks = num;
        else if (key == "row_group" && is_num && num >= 1)
            o.row_group = num;
        else if (key == "row_chunks" && is_num && num >= 1)
            o.row_chunks = num;
        else if (key == "chunk_pixels" && is_num && num >= 1)
            o.chunk_pixels = num;
        else
            ok = false;
        if (!ok) log_warning(source, ": ignoring clause '", clause, "'");
    }
    return o;
}

constexpr const char *kConfigEnv = "ZENDNNL_CONV_NATIVE_CONFIG";
constexpr const char *kTuningEnv = "ZENDNNL_CONV_NATIVE_TUNING_FILE";

struct config_state_t {
    std::mutex m;
    bool read = false;
    conv_override_t o;
};

// The planner's process-wide state is never destroyed: a convolution planned
// from an exit handler, or by a thread still running at exit, finds it.
config_state_t &config_state() {
    static auto *s = new config_state_t;
    return *s;
}

conv_override_t current_override() {
    config_state_t &s = config_state();
    std::lock_guard<std::mutex> lock(s.m);
    if (!s.read) {
        s.o = parse_override(std::getenv(kConfigEnv), kConfigEnv);
        s.read = true;
    }
    return s.o;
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
    if (o.staged < 0 && o.mode < 0 && padded && p.ow <= kStageMaxOw
            && p.n * ceil_div(p.oh, plan.mr) < tp)
        plan.staged = true;
    const int64_t my_blocks = ceil_div(ocb, tg);
    int64_t g = std::min(my_blocks, std::max<int64_t>(1, half_l2 / bb));
    if (o.oc_blocks >= 0) g = std::min(o.oc_blocks, ocb);
    if (plan.nr == 64 && g % 2 == 1 && g < ocb) ++g;
    plan.oc_blocks = g;
    plan.tiles_outer = o.tiles_outer >= 0 ? o.tiles_outer == 1
                                          : g * bb <= kTilesOuterBytes;
    // Items: kUnitsPerThread per spatial share of the threads.
    const int64_t want = kUnitsPerThread * tp;
    switch (plan.mode) {
        case conv_mode_t::gemm: {
            // A thread's own pixels in chunks of about kChunkSrcBytes.
            const int64_t share = ceil_div(m_all, tp);
            const int64_t px_bytes
                    = p.ic_pad * (p.family == conv_family_t::int8 ? 1 : 2);
            const int64_t chunks = std::max<int64_t>(
                    1, ceil_div(share * px_bytes, kChunkSrcBytes));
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

/// The heuristic's plan of p, with o's fields where p allows them.
conv_plan_t make_plan(const conv_problem_t &p, const conv_override_t &o) {
    conv_plan_t plan;
    plan.threads = std::max(1, p.threads);
    if (o.any()) plan.source = "override";
    const int v = p.family == conv_family_t::int8 ? 4 : 2;
    const bool must_stage = p.fold_kw || p.ic % v != 0;
    const bool padded = p.pt || p.pl || p.pb || p.pr;
    const bool gemm_ok = !must_stage && p.kh == 1 && p.kw == 1 && p.sh == 1
            && p.sw == 1 && !padded;

    plan.staged = must_stage;
    if (o.staged == 1) plan.staged = true;
    if (o.staged == 0 && !must_stage) plan.staged = false;
    // Flat (staged, stride 1) computes kw - 1 columns per row it does not
    // store, more than staged rows' shorter tiles cost: only by override.
    plan.mode = gemm_ok && !plan.staged ? conv_mode_t::gemm : conv_mode_t::rows;
    if (o.mode == 0) plan.mode = conv_mode_t::rows;
    if (o.mode == 1 && p.sh == 1 && p.sw == 1) {
        plan.mode = conv_mode_t::flat;
        plan.staged = true;
    }
    if (o.mode == 2 && gemm_ok && o.staged != 1) {
        plan.mode = conv_mode_t::gemm;
        plan.staged = false;
    }
    if (o.kernel >= 0)
        plan.kernel = o.kernel == 0 ? conv_kernel_kind_t::per_tap
                                    : conv_kernel_kind_t::brgemm;
    const int64_t ocb_all = ceil_div(p.oc, kConvBlockN);
    // INT8: 64-column tiles, half the broadcasts per dot product and whole
    // 64-byte output rows, over two blocks. BF16 keeps 32: its filter has
    // twice the bytes per product, which the wider tile doubles again per
    // broadcast.
    plan.nr = ocb_all >= 2 && p.family == conv_family_t::int8 ? 64 : 32;
    if (o.nr >= 0) plan.nr = o.nr;
    if (plan.kernel != conv_kernel_kind_t::brgemm || ocb_all < 2) plan.nr = 32;
    const int mr_cap = plan.nr == 64 ? kConvMaxMrWide : kConvMaxMr;
    plan.mr = std::min(o.mr >= 0 ? o.mr : mr_cap, mr_cap);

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
    // times kGridGain faster: on few pixels the rule leaves each thread a
    // few of them over many blocks, where more across the channels give each
    // thread runs of all its pixels over the blocks of one chunk (as oneDNN's
    // brgemm convolutions split a small batch).
    conv_plan_t best = plan;
    plan_grid(p, o, tg, best);
    double best_us = conv_native_plan_cost(p, best);
    for (int64_t t = tg * 2; t <= std::min(T, units); t *= 2) {
        if (T % t != 0) continue;
        conv_plan_t c = plan;
        plan_grid(p, o, t, c);
        const double us = conv_native_plan_cost(p, c);
        if (us < best_us * (1.0 - kGridGain)) {
            best = c;
            best_us = us;
        }
    }
    return best;
}

/// Every field of a problem the plan reads.
struct plan_key_t {
    std::array<int64_t, 22> v;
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
            p.dw, p.pt, p.pl, p.pb, p.pr, int64_t(p.fold_kw), p.threads}};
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

/// One entry of the tuning file: the fields a problem matches (any other
/// field takes any value) and the plan fields it sets.
struct tuning_entry_t {
    std::vector<std::pair<std::string, int64_t>> numbers;
    std::vector<std::pair<std::string, std::string>> names;
    conv_override_t o;
};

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
        v = p.family == conv_family_t::int8 ? (p.src_signed ? "s8" : "u8")
                                            : "bf16";
        return true;
    }
    if (key == "dst") {
        switch (p.dst_dt) {
            case data_type_t::u8: v = "u8"; break;
            case data_type_t::s8: v = "s8"; break;
            case data_type_t::bf16: v = "bf16"; break;
            default: v = "f32"; break;
        }
        return true;
    }
    return false;
}

/// The entries of the tuning file at path; empty, with a warning, for a file
/// that cannot be read or is not a tuning file of this format and version.
/// An entry without a config string, or with a match value other than an
/// integer or a string, is skipped with a warning.
std::vector<tuning_entry_t> load_tuning(const char *path) {
    std::vector<tuning_entry_t> out;
    if (path == nullptr || *path == '\0') return out;
    std::ifstream in(path);
    if (!in) {
        log_warning(kTuningEnv, ": cannot read ", path);
        return out;
    }
    const std::string text((std::istreambuf_iterator<char>(in)),
            std::istreambuf_iterator<char>());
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
    if (format == nullptr || !format->is_string()
            || format->get<std::string>() != kConvTuningFormat
            || version == nullptr || !version->is_number_integer()
            || version->get<int64_t>() != kConvTuningVersion
            || entries == nullptr || !entries->is_array()) {
        log_warning(kTuningEnv, ": ", path, " is not a ", kConvTuningFormat,
                " version ", kConvTuningVersion, " file");
        return out;
    }
    for (size_t i = 0; i < entries->size(); ++i) {
        const nlohmann::json &e = (*entries)[i];
        const std::string where = std::string(kTuningEnv) + ": " + path
                + " entry " + std::to_string(i);
        const auto config = e.find("config");
        if (config == e.end() || !config->is_string()) {
            log_warning(where, ": no config string; skipped");
            continue;
        }
        tuning_entry_t t;
        bool typed = true;
        const auto match = e.find("match");
        if (match != e.end() && match->is_object())
            for (auto it = match->begin(); it != match->end(); ++it) {
                if (it.value().is_number_integer())
                    t.numbers.emplace_back(it.key(), it.value().get<int64_t>());
                else if (it.value().is_string())
                    t.names.emplace_back(
                            it.key(), it.value().get<std::string>());
                else
                    typed = false;
            }
        if (!typed) {
            log_warning(where,
                    ": a match value is neither an integer nor a string; "
                    "skipped");
            continue;
        }
        t.o = parse_override(config->get<std::string>().c_str(), where);
        if (t.o.any()) out.push_back(std::move(t));
    }
    return out;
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
            match = match && number_of(p, f.first, v) && v == f.second;
        }
        for (const auto &f : e.names) {
            std::string v;
            match = match && name_of(p, f.first, v) && v == f.second;
        }
        if (match) return e.o;
    }
    return conv_override_t {};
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
    // ZENDNNL_CONV_NATIVE_CONFIG over the tuning file over the heuristic.
    conv_override_t o = current_override();
    const bool tuned = !o.any() && (o = tuned_override(p)).any();
    conv_plan_t plan = make_plan(p, o);
    if (tuned) plan.source = "tuned";
    std::lock_guard<std::mutex> lock(plan_mutex());
    if (plan_cache().size() >= kMaxCachedPlans) plan_cache().clear();
    if (plan_cache().emplace(key, plan).second && created) *created = true;
    return plan;
}

void conv_native_reload_config() {
    {
        config_state_t &s = config_state();
        std::lock_guard<std::mutex> lock(s.m);
        s.o = parse_override(std::getenv(kConfigEnv), kConfigEnv);
        s.read = true;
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
    // Machine constants of the model: Zen4 / Zen5 class cores.
    constexpr double kGhz = 3.5;
    constexpr double kDotsPerCycle = 2.0; // 512-bit dot products
    constexpr double kLoadsPerCycle = 3.0;
    constexpr double kL2BytesPerCycle = 32.0;
    constexpr double kCopyBytesPerCycle = 8.0;
    constexpr double kSrcBytesPerCycle = 16.0; // a thread's source, from L3
    constexpr double kTileCycles = 60.0; // call, zeroing, finish of a tile
    constexpr double kForkUs = 5.0;
    constexpr double kBarrierUs = 2.0;
    constexpr double kStageRemote = 3.0; // a staged row read in another domain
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
            * std::max(nv * mr / kDotsPerCycle, (nv + mr) / kLoadsPerCycle);
    const int64_t chunk_bytes = plan.oc_blocks * g.block_bytes;
    const double l2 = chunk_bytes > (48 << 10)
            ? steps * kConvGroupBytes * (plan.nr / 32) / kL2BytesPerCycle
            : 0.0;
    double cycles = static_cast<double>(my_tiles * my_blocks)
            * (std::max(dots, l2) + kTileCycles);
    // The source a thread reads, once per chunk of its blocks: each of its
    // pixels the input rows its taps cover (oc_threads threads read each).
    const double src_px = static_cast<double>(p.ic_pad)
            * (p.family == conv_family_t::int8 ? 1 : 2)
            * (plan.mode == conv_mode_t::gemm ? 1 : p.kh * p.sw);
    const double passes = static_cast<double>(ceil_div(
            ceil_div(g.blocks, tg), std::max<int64_t>(1, plan.oc_blocks)));
    cycles += static_cast<double>(p.n * p.oh * p.ow) / tp * src_px * passes
            / kSrcBytesPerCycle;
    // The filter a thread loads from L2 for each of its items, or once where
    // its blocks stay in L1 beside the source.
    const double my_filter
            = static_cast<double>(ceil_div(g.blocks, tg) * g.block_bytes);
    const double my_items = static_cast<double>(
            std::max<int64_t>(1, ceil_div(plan.items, tp)));
    cycles += (my_filter <= (32 << 10) ? 1.0 : my_items) * my_filter
            / kL2BytesPerCycle;
    double us = kForkUs + cycles / (kGhz * 1e3);
    if (plan.staged) {
        const double bytes = static_cast<double>(p.n * conv_staged_rows(p)
                * conv_staged_cols(p) * p.ic_pad
                * (p.family == conv_family_t::int8 ? 1 : 2));
        us += kBarrierUs
                + kStageRemote * bytes / T / kCopyBytesPerCycle / (kGhz * 1e3);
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
    doc["config_keys"] = {
            {"kernel",
                    {{"type", "enum"}, {"values", {"per_tap", "brgemm"}},
                            {"default", "brgemm"}}},
            {"mode", {{"type", "enum"}, {"values", {"rows", "flat", "gemm"}}}},
            {"staged", {{"type", "flag"}}}, {"tiles_outer", {{"type", "flag"}}},
            {"nr", {{"type", "enum"}, {"values", {32, 64}}}},
            {"mr",
                    {{"type", "int"}, {"min", 1}, {"max", kConvMaxMr},
                            {"max_at_nr64", kConvMaxMrWide}}},
            {"oc_threads",
                    {{"type", "int"}, {"min", 1}, {"divides", "threads"}}},
            {"oc_blocks", {{"type", "int"}, {"min", 1}}},
            {"row_group", {{"type", "int"}, {"min", 1}}},
            {"row_chunks", {{"type", "int"}, {"min", 1}}},
            {"chunk_pixels", {{"type", "int"}, {"min", 1}}}};
    doc["match_keys"] = {"family", "src", "dst", "n", "ih", "iw", "ic", "oh",
            "ow", "oc", "kh", "kw", "sh", "sw", "dh", "dw", "pt", "pl", "pb",
            "pr", "threads"};
    doc["plan_line"] = {"kernel", "mode", "staged", "tiles_outer", "nr", "mr",
            "oc_threads", "oc_blocks", "row_group", "row_chunks",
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

std::string conv_native_plan_line(
        const conv_problem_t &p, const conv_plan_t &plan) {
    std::ostringstream os;
    os << "[CONV.NATIVE] " << conv_family_name(p.family) << " src="
       << (p.family == conv_family_t::int8 ? (p.src_signed ? "s8" : "u8")
                                           : "bf16")
       << " n=" << p.n << " in=" << p.ih << 'x' << p.iw << 'x' << p.ic
       << " out=" << p.oh << 'x' << p.ow << 'x' << p.oc << " k=" << p.kh << 'x'
       << p.kw << " s=" << p.sh << 'x' << p.sw << " d=" << p.dh << 'x' << p.dw
       << " pad=" << p.pt << ',' << p.pl << ',' << p.pb << ',' << p.pr
       << " fold_kw=" << p.fold_kw
       << " kernel=" << conv_kernel_name(plan.kernel)
       << " mode=" << conv_mode_name(plan.mode) << " staged=" << plan.staged
       << " tiles_outer=" << plan.tiles_outer << " nr=" << plan.nr
       << " mr=" << plan.mr << " oc_threads=" << plan.oc_threads
       << " oc_blocks=" << plan.oc_blocks << " row_group=" << plan.row_group
       << " row_chunks=" << plan.row_chunks
       << " chunk_pixels=" << plan.chunk_pixels << " items=" << plan.items
       << " threads=" << plan.threads << " source=" << plan.source
       << " model_us=" << conv_native_plan_cost(p, plan);
    return os.str();
}

} // namespace native
} // namespace conv
} // namespace lowoha
} // namespace zendnnl
