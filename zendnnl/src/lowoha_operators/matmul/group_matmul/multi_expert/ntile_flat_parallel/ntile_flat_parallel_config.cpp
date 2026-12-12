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

#include "ntile_flat_parallel_config.hpp"

#include <algorithm>
#include <atomic>
#include <bitset>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <locale>
#include <mutex>
#include <sstream>
#include <utility>
#include <unordered_set>

#include "lowoha_operators/matmul/group_matmul/common/grp_matmul_machine.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/formats/formats.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/planner/families/gmm_families.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/planner/gmm_problem.hpp"
#include "lowoha_operators/matmul/lowoha_common.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_hw.hpp"
#include "nlohmann/json.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace ntile_flat_parallel {

namespace {

using json = nlohmann::json;

constexpr const char *kEnv = "ZENDNNL_GRP_MATMUL_NTILE_FLAT_PARALLEL_CONFIG";
constexpr const char *kFileEnv
        = "ZENDNNL_GRP_MATMUL_NTILE_FLAT_PARALLEL_TUNING_FILE";
constexpr const char *kFileFormat
        = "zendnnl-grp-matmul-ntile-flat-parallel-tuning";
constexpr int kFileVersion = 1;
constexpr const char *kSchemaFormat
        = "zendnnl-grp-matmul-ntile-flat-parallel-schema";
constexpr int kSchemaVersion = 1;
/// A tuning file's bounds: bytes and entries.
constexpr size_t kMaxFileBytes = size_t {64} << 20;
constexpr size_t kMaxEntries = 65536;
/// Arrays and objects nested deeper, or more values, leave the file unused:
/// they bound the parsed document, whatever the text size.
constexpr int kMaxJsonNesting = 128;
constexpr size_t kMaxJsonValues = size_t {1} << 21;
/// Dropped entries warned of one by one; the rest are counted in one warning.
constexpr size_t kMaxEntryWarnings = 16;
/// An entry id: 1 to 64 of letters, digits, '.', '_' and '-' (the plan line
/// prints it, and the tuner reads it back).
constexpr size_t kMaxIdLength = 64;
/// N-tile flat parallel's formats, then any other row.
constexpr int kTypes = nr32::kFormatCount;
constexpr int kPhases = 2;
constexpr int kApis = 2;

/// The index of the format named `v`, or -1.
int format_named(const std::string &v) {
    for (int i = 0; i < nr32::kFormatCount; ++i)
        if (v == nr32::kFormats[i].name) return i;
    return -1;
}

/// The settings, in table order: a setting's index is its bit in a
/// `setting_mask` and its place in the schema dump.  Append new settings
/// before `count`.
enum class setting : uint8_t {
    units,
    prompt_units,
    sweep_rows,
    unit_order,
    heavy_light,
    share_mib,
    share_chunks,
    share_min_steps,
    cost_wei_mult,
    chunk_rows,
    l2_frac,
    subtile_rows,
    u8_src,
    gather_rows,
    wait_spins,
    scratch_keep_mib,
    call_sites,
    warmed_pools,
    count
};
static_assert(static_cast<int>(setting::count) <= 32,
        "a setting_mask holds one bit per setting");

enum class scope : uint8_t { call, plan, limit };

/// How a setting's value reads: an integer or a fraction in [lo, hi], or a
/// choice among `choices` (separated by '|'; the index is the value).
struct setting_info {
    const char *name;
    setting id;
    scope where;
    double lo;
    double hi;
    bool integer;
    const char *choices;
    /// The built-in value, as the config writes it.
    const char *builtin;
    const char *meaning;
};

constexpr setting_info kSettings[] = {
        {"units", setting::units, scope::call, 1, 256, true, nullptr, "2",
                "units per thread a decode call's queue aims for"},
        {"prompt_units", setting::prompt_units, scope::call, 1, 256, true,
                nullptr, "6",
                "units per thread a prompt call cuts each projection into"},
        {"sweep_rows", setting::sweep_rows, scope::call, 1, 1 << 20, true,
                nullptr, "64",
                "rows of the busiest expert above which units sweep L2-sized "
                "column chunks"},
        {"unit_order", setting::unit_order, scope::call, 0, 0, true,
                "auto|queue|own", "auto",
                "whether a decode call's threads run their own units first"},
        {"heavy_light", setting::heavy_light, scope::call, 0, 0, true, "off|on",
                "on",
                "whether a sweeping queue alternates heavy and light units"},
        {"share_mib", setting::share_mib, scope::call, 0, 1 << 20, false,
                nullptr, "4",
                "weight MiB per thread from which a call that does not sweep "
                "shares its units' column chunks"},
        {"share_chunks", setting::share_chunks, scope::call, 1, 1024, true,
                nullptr, "4", "the most chunks a shared unit is cut into"},
        {"share_min_steps", setting::share_min_steps, scope::call, 1, 1024,
                true, nullptr, "2",
                "kernel calls a shared unit's chunk takes at least"},
        {"cost_wei_mult", setting::cost_wei_mult, scope::call, 0, 1e6, false,
                nullptr, "16",
                "weight term of a group's cost: rows + this times weight "
                "bytes per element"},
        {"chunk_rows", setting::chunk_rows, scope::call, 0, 1 << 20, true,
                nullptr, "64",
                "source rows a sweeping unit's L2 chunk leaves room for"},
        {"l2_frac", setting::l2_frac, scope::plan, 0.01, 1.0, false, nullptr,
                "auto", "share of L2 a tile's weights may fill (auto: 0.8)"},
        {"subtile_rows", setting::subtile_rows, scope::plan, 1, 1024, true,
                nullptr, "16",
                "source rows a tile's L2 budget reserves beside its weights"},
        {"u8_src", setting::u8_src, scope::plan, 0, 0, true, "auto|off|on",
                "auto",
                "DA8W8's kernels that read sources XOR-ed with 0x80 (s8 "
                "only)"},
        {"gather_rows", setting::gather_rows, scope::limit, 1, 4096, true,
                nullptr, "16",
                "rows a W13 unit copies at a time when it shares a run's "
                "gather"},
        {"wait_spins", setting::wait_spins, scope::limit, 0, 1 << 24, true,
                nullptr, "4096",
                "pauses a waiting unit spends before it yields the core"},
        {"scratch_keep_mib", setting::scratch_keep_mib, scope::limit, 0,
                1 << 20, true, nullptr, "1024",
                "a calling thread's scratch above this many MiB is freed "
                "after a call"},
        {"call_sites", setting::call_sites, scope::limit, 1, 1 << 20, true,
                nullptr, "1024",
                "grouped call sites kept before they are all dropped"},
        {"warmed_pools", setting::warmed_pools, scope::limit, 1, 1 << 20, true,
                nullptr, "4096",
                "prepack-extras pool fingerprints kept before they are all "
                "dropped"},
};

constexpr bool settings_in_order() {
    if (std::size(kSettings) != static_cast<size_t>(setting::count))
        return false;
    for (size_t i = 0; i < std::size(kSettings); ++i)
        if (static_cast<size_t>(kSettings[i].id) != i) return false;
    return true;
}
static_assert(settings_in_order(),
        "kSettings lists every setting once, in the enum's order");

const setting_info &info_of(const setting s) {
    return kSettings[static_cast<size_t>(s)];
}

const setting_info *find_setting(const std::string &name) {
    for (const setting_info &s : kSettings)
        if (name == s.name) return &s;
    return nullptr;
}

constexpr setting_mask bit_of(const setting s) {
    return setting_mask {1} << static_cast<int>(s);
}

/// The problem fields a clause may take a range of.  The layer's (e, topk,
/// h, i, threads) hold for every call of a layer on one team; the call's
/// (active, tokens, max_rows) change from call to call.
enum class shape : uint8_t {
    e,
    active,
    topk,
    h,
    i,
    tokens,
    max_rows,
    threads,
    count
};
constexpr int kShapes = static_cast<int>(shape::count);
const char *const kShapeNames[kShapes]
        = {"e", "active", "topk", "h", "i", "tokens", "max_rows", "threads"};
constexpr bool kCallShape[kShapes]
        = {false, true, false, false, false, true, true, false};

int shape_value(const shape f, const planner::gmm_problem_t &p) {
    switch (f) {
        case shape::e: return p.experts;
        case shape::active: return p.active;
        case shape::topk: return p.topk;
        case shape::h: return p.k13;
        case shape::i: return planner::intermediate(p);
        case shape::tokens: return p.tokens;
        case shape::max_rows: return p.max_rows;
        case shape::threads: return p.threads;
        default: return 0;
    }
}

/// The `act` filter's names and the epilogue each stands for.
const char *const kActChoices = "none|silu|gelu|swiglu_oai";
constexpr nr32::epilogue kActEpilogues[]
        = {nr32::epilogue::plain, nr32::epilogue::silu_split,
                nr32::epilogue::gelu_split, nr32::epilogue::swiglu_pairs};

/// [lo, hi], or any value when lo < 0.
struct range_t {
    int lo = -1;
    int hi = -1;
    bool holds(const int v) const { return lo < 0 || (v >= lo && v <= hi); }
};

/// A config clause or a tuning entry.
struct clause_t {
    /// -1 for any; else the phase (0 decode, 1 prompt), the type index, the
    /// API or the epilogue.
    int phase = -1;
    int type = -1;
    int api = -1;
    int act = -1;
    range_t ranges[kShapes];
    /// The clause has a shape filter or an `act` filter.
    bool has_shape = false;
    std::vector<std::pair<setting, double>> sets;
};

struct config_t {
    std::string text;
    std::vector<clause_t> clauses;
    std::vector<std::string> warnings;
    /// The tuning file's entries and their ids, in file order.
    std::string file;
    std::vector<clause_t> entries;
    std::vector<std::string> entry_ids;
    /// Some clause or entry has a shape filter, so calls resolve their
    /// settings against their problem.
    bool has_shape = false;
    /// The settings of a call no shape filter selects, which of them the
    /// tuning entry and a clause gave, and the entry.
    call_knobs call[kPhases][kTypes + 1][kApis];
    setting_mask call_file[kPhases][kTypes + 1][kApis] = {};
    setting_mask call_env[kPhases][kTypes + 1][kApis] = {};
    const char *call_entry[kPhases][kTypes + 1][kApis] = {};
    plan_knobs plan[kTypes + 1][kApis];
    limits_t limits;
};

std::string trim(const std::string &s) {
    const size_t b = s.find_first_not_of(" \t");
    if (b == std::string::npos) return {};
    const size_t e = s.find_last_not_of(" \t");
    return s.substr(b, e - b + 1);
}

std::vector<std::string> split(const std::string &s, const char sep) {
    std::vector<std::string> out;
    size_t start = 0;
    for (;;) {
        const size_t end = s.find(sep, start);
        out.push_back(trim(s.substr(start, end - start)));
        if (end == std::string::npos) return out;
        start = end + 1;
    }
}

/// The index of `v` among `choices`, or -1.
int choice_of(const char *choices, const std::string &v) {
    const std::vector<std::string> names = split(choices, '|');
    for (size_t i = 0; i < names.size(); ++i)
        if (names[i] == v) return static_cast<int>(i);
    return -1;
}

/// `d` with `digits` significant digits, in the C locale (as %g writes it
/// there), whatever the process's LC_NUMERIC.
std::string number_text(const double d, const int digits) {
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os << std::setprecision(digits) << d;
    return os.str();
}

bool parse_value(const setting_info &s, const std::string &v, double &out) {
    if (s.choices != nullptr) {
        const int c = choice_of(s.choices, v);
        if (c < 0) return false;
        out = c;
        return true;
    }
    if (v.empty()) return false;
    // A numeric setting whose built-in is "auto" takes it back: 0, the
    // machine's value.
    if (v == "auto" && std::strcmp(s.builtin, "auto") == 0) {
        out = 0.0;
        return true;
    }
    // The C locale's numbers, whatever the process's LC_NUMERIC.
    std::istringstream in(v);
    in.imbue(std::locale::classic());
    double d = 0.0;
    in >> d;
    if (in.fail() || !in.eof()) return false;
    // In range before any integer conversion: nan, inf and 1e30 are not.
    if (!std::isfinite(d) || d < s.lo || d > s.hi) return false;
    if (s.integer && d != std::trunc(d)) return false;
    out = d;
    return true;
}

/// A non-negative integer below 2^30 in `v`, or -1.
int parse_count(const std::string &v) {
    if (v.empty() || v.size() > 10) return -1;
    long long n = 0;
    for (const char ch : v) {
        if (ch < '0' || ch > '9') return -1;
        n = n * 10 + (ch - '0');
    }
    return n < (1LL << 30) ? static_cast<int>(n) : -1;
}

/// `v` as a value or a range `lo-hi` into `r`; false when it is neither.
bool parse_range(const std::string &v, range_t &r) {
    const size_t dash = v.find('-');
    if (dash == std::string::npos) {
        r.lo = r.hi = parse_count(v);
        return r.lo >= 0;
    }
    r.lo = parse_count(trim(v.substr(0, dash)));
    r.hi = parse_count(trim(v.substr(dash + 1)));
    return r.lo >= 0 && r.hi >= r.lo;
}

int shape_named(const std::string &k) {
    for (int f = 0; f < kShapes; ++f)
        if (k == kShapeNames[f]) return f;
    return -1;
}

/// Reads one clause into `c`, or returns why it is bad.
std::string parse_clause(const std::string &text, clause_t &c) {
    std::string filters, sets = text;
    const size_t colon = text.find(':');
    if (colon != std::string::npos) {
        filters = trim(text.substr(0, colon));
        sets = trim(text.substr(colon + 1));
    }
    if (!filters.empty()) {
        for (const std::string &f : split(filters, ',')) {
            const size_t eq = f.find('=');
            if (eq == std::string::npos) return "filter '" + f + "' has no '='";
            const std::string k = trim(f.substr(0, eq));
            const std::string v = trim(f.substr(eq + 1));
            if (const int sf = shape_named(k); sf >= 0) {
                range_t &r = c.ranges[sf];
                if (r.lo >= 0) return "filter " + k + " given twice";
                if (!parse_range(v, r)) {
                    r = range_t {};
                    return "filter " + k + " takes no '" + v + "'";
                }
                c.has_shape = true;
                continue;
            }
            int *slot = nullptr;
            int value = -1;
            if (k == "phase") {
                slot = &c.phase;
                value = choice_of("decode|prompt", v);
            } else if (k == "dtype") {
                slot = &c.type;
                value = format_named(v);
            } else if (k == "api") {
                slot = &c.api;
                value = choice_of("routed|grouped", v);
            } else if (k == "act") {
                slot = &c.act;
                const int a = choice_of(kActChoices, v);
                value = a < 0 ? -1 : static_cast<int>(kActEpilogues[a]);
                c.has_shape = true;
            } else {
                return "unknown filter '" + k + "'";
            }
            if (value < 0) return "filter " + k + " takes no '" + v + "'";
            if (*slot >= 0) return "filter " + k + " given twice";
            *slot = value;
        }
    }
    if (sets.empty()) return "no settings";
    std::bitset<static_cast<size_t>(setting::count)> seen;
    for (const std::string &a : split(sets, ',')) {
        const size_t eq = a.find('=');
        if (eq == std::string::npos) return "setting '" + a + "' has no '='";
        const std::string k = trim(a.substr(0, eq));
        const std::string v = trim(a.substr(eq + 1));
        const setting_info *s = find_setting(k);
        if (s == nullptr) return "unknown setting '" + k + "'";
        if (seen[static_cast<size_t>(s->id)]) return k + " given twice";
        seen[static_cast<size_t>(s->id)] = true;
        double value = 0;
        if (!parse_value(*s, v, value)) return k + " takes no '" + v + "'";
        if (s->where == scope::plan && c.phase >= 0)
            return k + " is a plan setting and takes no phase filter";
        if (s->where == scope::plan && c.has_shape)
            return k + " is a plan setting and takes no shape filter";
        if (s->id == setting::u8_src && c.type >= 0
                && !nr32::kFormats[c.type].u8_src) {
            return k + " takes only the dtypes with u8-source kernels (s8)";
        }
        if (s->where == scope::limit
                && (c.phase >= 0 || c.type >= 0 || c.api >= 0 || c.has_shape)) {
            return k + " is a process limit and takes no filter";
        }
        c.sets.emplace_back(s->id, value);
    }
    return {};
}

bool matches(
        const clause_t &c, const int phase, const int type, const int api) {
    return (c.phase < 0 || c.phase == phase) && (c.type < 0 || c.type == type)
            && (c.api < 0 || c.api == api);
}

/// The shape filters of `c` that `call` says (the call's or the layer's)
/// hold for `p`; the `act` filter is the layer's.
bool shapes_hold(
        const clause_t &c, const planner::gmm_problem_t &p, const bool call) {
    if (!c.has_shape) return true;
    if (!call && c.act >= 0 && c.act != static_cast<int>(p.ep)) return false;
    for (int f = 0; f < kShapes; ++f) {
        if (kCallShape[f] != call) continue;
        if (!c.ranges[f].holds(shape_value(static_cast<shape>(f), p)))
            return false;
    }
    return true;
}

void apply_call(call_knobs &k, const setting s, const double v) {
    switch (s) {
        case setting::units: k.units = static_cast<int>(v); break;
        case setting::prompt_units: k.prompt_units = static_cast<int>(v); break;
        case setting::sweep_rows: k.sweep_rows = static_cast<int>(v); break;
        case setting::unit_order:
            k.order = static_cast<unit_order>(static_cast<int>(v));
            break;
        case setting::heavy_light: k.heavy_light = v != 0; break;
        case setting::share_mib: k.share_mib = v; break;
        case setting::share_chunks: k.share_chunks = static_cast<int>(v); break;
        case setting::share_min_steps:
            k.share_min_steps = static_cast<int>(v);
            break;
        case setting::cost_wei_mult: k.cost_wei_mult = v; break;
        case setting::chunk_rows: k.chunk_rows = static_cast<int>(v); break;
        default: break;
    }
}

void apply_plan(plan_knobs &k, const setting s, const double v) {
    switch (s) {
        case setting::l2_frac: k.l2_frac = v; break;
        case setting::subtile_rows: k.subtile_rows = static_cast<int>(v); break;
        case setting::u8_src:
            k.u8_src = static_cast<switch3>(static_cast<int>(v));
            break;
        default: break;
    }
}

void apply_limit(limits_t &k, const setting s, const double v) {
    switch (s) {
        case setting::gather_rows: k.gather_rows = static_cast<int>(v); break;
        case setting::wait_spins: k.wait_spins = static_cast<int>(v); break;
        case setting::scratch_keep_mib:
            k.scratch_keep_bytes = static_cast<size_t>(v) << 20;
            break;
        case setting::call_sites: k.call_sites = static_cast<size_t>(v); break;
        case setting::warmed_pools:
            k.warmed_pools = static_cast<size_t>(v);
            break;
        default: break;
    }
}

/// Applies the call settings of the entry `c`, all of them; returns them.
setting_mask apply_entry_calls(const clause_t &c, call_knobs &k) {
    setting_mask set = 0;
    for (const auto &[s, v] : c.sets) {
        if (info_of(s).where != scope::call) continue;
        set |= bit_of(s);
        apply_call(k, s, v);
    }
    return set;
}

/// Applies to `k` the call settings of the clauses `take(c)` holds for:
/// each setting from the first such clause that sets it.  Returns the
/// settings a clause gave.
template <typename Take>
setting_mask apply_calls(
        const std::vector<clause_t> &clauses, call_knobs &k, const Take &take) {
    setting_mask done = 0;
    for (const clause_t &c : clauses) {
        if (!take(c)) continue;
        for (const auto &[s, v] : c.sets) {
            if (info_of(s).where != scope::call || (done & bit_of(s)) != 0)
                continue;
            done |= bit_of(s);
            apply_call(k, s, v);
        }
    }
    return done;
}

// The tuning file.

/// This machine's values of the fields a tuning file's hardware block
/// matches.
struct hw_facts_t {
    int64_t l1d_kib = 0;
    int64_t l2_kib = 0;
    int64_t l3_kib = 0;
    int64_t l3_cores = 0;
    int64_t cores = 0;
    std::vector<std::string> isa;
};

hw_facts_t hw_facts() {
    const grp_machine::machine_t &m = grp_machine::machine();
    const native::native_hw_t &hw = native::native_hw();
    hw_facts_t f;
    f.l1d_kib = m.l1d_bytes / 1024;
    f.l2_kib = m.l2_bytes / 1024;
    f.l3_kib = m.l3_domain_bytes / 1024;
    f.l3_cores = m.l3_domain_cores;
    f.cores = hw.cpuset_cores > 0 ? hw.cpuset_cores : hw.physical_cores;
    // The names native BRGEMM's tuning files give them.
    if (hw.uarch.avx512f) f.isa.emplace_back("avx512f");
    if (hw.uarch.avx512bf16) f.isa.emplace_back("avx512bf16");
    if (hw.uarch.avx512vnni) f.isa.emplace_back("avx512vnni");
    if (hw.uarch.avx512fp16) f.isa.emplace_back("avx512fp16");
    return f;
}

const char *const kHardwareFields[]
        = {"l1d_kib", "l2_kib", "l3_kib", "l3_cores", "cores", "isa"};

/// Whether the object `v` is a range: min, max or both, and nothing else (a
/// misspelled or missing bound would hold for every machine).
bool range_form(const json &v) {
    if (v.empty()) return false;
    for (auto it = v.begin(); it != v.end(); ++it)
        if (it.key() != "min" && it.key() != "max") return false;
    return true;
}

/// Whether `v` (a number, a list of numbers or `{min, max}`) holds `x`.
bool number_holds(const json &v, const int64_t x) {
    if (v.is_number_integer()) return v.get<int64_t>() == x;
    if (v.is_array()) {
        for (const json &e : v)
            if (e.is_number_integer() && e.get<int64_t>() == x) return true;
        return false;
    }
    if (v.is_object()) {
        if (!range_form(v)) return false;
        const bool lo = !v.contains("min")
                || (v["min"].is_number() && x >= v["min"].get<double>());
        const bool hi = !v.contains("max")
                || (v["max"].is_number() && x <= v["max"].get<double>());
        return lo && hi;
    }
    return false;
}

/// Whether the hardware block `hw` holds for this machine; else why not.
bool hardware_holds(const json &hw, std::string &why) {
    if (!hw.is_object()) {
        why = "hardware is not an object";
        return false;
    }
    const hw_facts_t f = hw_facts();
    for (auto it = hw.begin(); it != hw.end(); ++it) {
        const std::string &k = it.key();
        const json &v = it.value();
        if (k == "isa") {
            std::vector<std::string> need;
            if (v.is_string()) need.push_back(v.get<std::string>());
            if (v.is_array()) {
                for (const json &n : v)
                    need.push_back(n.is_string() ? n.get<std::string>() : "?");
            }
            if (need.empty()) need.emplace_back("?");
            for (const std::string &n : need) {
                if (std::find(f.isa.begin(), f.isa.end(), n) == f.isa.end()) {
                    why = "isa " + n;
                    return false;
                }
            }
            continue;
        }
        int64_t x = 0;
        if (k == "l1d_kib") {
            x = f.l1d_kib;
        } else if (k == "l2_kib") {
            x = f.l2_kib;
        } else if (k == "l3_kib") {
            x = f.l3_kib;
        } else if (k == "l3_cores") {
            x = f.l3_cores;
        } else if (k == "cores") {
            x = f.cores;
        } else {
            why = "unknown hardware field " + k;
            return false;
        }
        if (v.is_object() && !range_form(v)) {
            why = k + " takes {min, max}";
            return false;
        }
        if (!number_holds(v, x)) {
            why = k + " is " + std::to_string(x);
            return false;
        }
    }
    return true;
}

/// A JSON value as a clause writes it, or "" when it has no such form.
std::string clause_value(const json &v) {
    if (v.is_number_integer()) return std::to_string(v.get<int64_t>());
    if (v.is_number()) { return number_text(v.get<double>(), 17); }
    if (v.is_boolean()) return v.get<bool>() ? "on" : "off";
    if (v.is_string()) {
        const std::string s = v.get<std::string>();
        return s.find_first_of(",;:=") == std::string::npos ? s : "";
    }
    if (v.is_object() && v.size() == 2 && v.contains("min") && v.contains("max")
            && v["min"].is_number_integer() && v["max"].is_number_integer()) {
        return std::to_string(v["min"].get<int64_t>()) + "-"
                + std::to_string(v["max"].get<int64_t>());
    }
    return {};
}

/// Whether `k` is a name ([a-z0-9_]+): a key written into clause text that
/// held ',', ':', ';' or '=' would add settings or filters of its own.
bool plain_key(const std::string &k) {
    if (k.empty()) return false;
    for (const char c : k) {
        if (!(c >= 'a' && c <= 'z') && !(c >= '0' && c <= '9') && c != '_')
            return false;
    }
    return true;
}

/// Entry `e` as the clause text "filters:settings" the config's parser
/// reads, or why it has none.
std::string entry_text(const json &e, std::string &text) {
    if (!e.is_object()) return "not an object";
    std::string filters, sets;
    if (e.contains("match")) {
        if (!e["match"].is_object()) return "match is not an object";
        for (auto it = e["match"].begin(); it != e["match"].end(); ++it) {
            if (!plain_key(it.key()))
                return "match key '" + it.key() + "' is not a name";
            const std::string v = clause_value(it.value());
            if (v.empty()) return "match " + it.key() + " has no clause form";
            filters += (filters.empty() ? "" : ",") + it.key() + "=" + v;
        }
    }
    if (!e.contains("config") || !e["config"].is_object()
            || e["config"].empty()) {
        return "no config";
    }
    for (auto it = e["config"].begin(); it != e["config"].end(); ++it) {
        if (!plain_key(it.key()))
            return "config key '" + it.key() + "' is not a name";
        const std::string v = clause_value(it.value());
        if (v.empty()) return "config " + it.key() + " has no clause form";
        sets += (sets.empty() ? "" : ",") + it.key() + "=" + v;
    }
    text = filters.empty() ? sets : filters + ":" + sets;
    return {};
}

void read_file(const std::string &path, config_t &cfg);

/// The deepest nesting of arrays and objects in `text` and an upper bound of
/// its values (opening brackets and commas, plus one), outside strings.
std::pair<int, size_t> json_shape(const std::string &text) {
    int depth = 0, deepest = 0;
    size_t values = 1;
    bool in_string = false, escaped = false;
    for (const char c : text) {
        if (in_string) {
            if (escaped)
                escaped = false;
            else if (c == '\\')
                escaped = true;
            else if (c == '"')
                in_string = false;
        } else if (c == '"') {
            in_string = true;
        } else if (c == '[' || c == '{') {
            deepest = std::max(deepest, ++depth);
            ++values;
        } else if (c == ']' || c == '}') {
            --depth;
        } else if (c == ',') {
            ++values;
        }
    }
    return {deepest, values};
}

bool valid_id(const std::string &id) {
    if (id.empty() || id.size() > kMaxIdLength) return false;
    for (const char c : id) {
        if (!std::isalnum(static_cast<unsigned char>(c)) && c != '.' && c != '_'
                && c != '-')
            return false;
    }
    return true;
}

/// Reads the tuning file at `path` into `cfg`'s entries; each problem with it
/// becomes a warning, and a file made for other hardware, or one whose JSON
/// holds a value of an unexpected type anywhere, gives no entry.
void load_file(const std::string &path, config_t &cfg) {
    try {
        read_file(path, cfg);
    } catch (const std::exception &e) {
        cfg.entries.clear();
        cfg.entry_ids.clear();
        cfg.warnings.push_back(std::string(kFileEnv) + ": '" + path
                + "': not used: " + e.what());
    }
}

void read_file(const std::string &path, config_t &cfg) {
    cfg.file = path;
    const auto warn = [&](const std::string &w) {
        cfg.warnings.push_back(
                std::string(kFileEnv) + ": '" + path + "': " + w);
    };
    // Opening a FIFO or a device can block the first call, under the config's
    // lock.
    std::error_code ec;
    const std::filesystem::file_status st = std::filesystem::status(path, ec);
    if (ec || !std::filesystem::exists(st)) {
        warn("cannot be read");
        return;
    }
    if (!std::filesystem::is_regular_file(st)) {
        warn("not a regular file; not used");
        return;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        warn("cannot be read");
        return;
    }
    std::string text;
    char buf[1 << 16];
    while (in.read(buf, sizeof(buf)) || in.gcount() > 0) {
        text.append(buf, static_cast<size_t>(in.gcount()));
        if (text.size() > kMaxFileBytes) {
            warn("larger than 64 MiB");
            return;
        }
    }
    const auto [depth, values] = json_shape(text);
    if (depth > kMaxJsonNesting || values > kMaxJsonValues) {
        warn("nests deeper than " + std::to_string(kMaxJsonNesting)
                + " levels or holds more than " + std::to_string(kMaxJsonValues)
                + " values; not used");
        return;
    }
    json j;
    try {
        j = json::parse(text);
    } catch (const std::exception &e) {
        warn(std::string("not JSON: ") + e.what());
        return;
    }
    if (!j.is_object() || !j.contains("format") || !j["format"].is_string()
            || j["format"].get<std::string>() != kFileFormat) {
        warn(std::string("not a ") + kFileFormat + " file");
        return;
    }
    if (!j.contains("version") || !j["version"].is_number_integer()
            || j["version"].get<int64_t>() != kFileVersion) {
        warn("not of version " + std::to_string(kFileVersion));
        return;
    }
    // A misspelled key would be read as absent: "hardware" as any machine.
    for (auto it = j.begin(); it != j.end(); ++it) {
        const std::string &k = it.key();
        if (k != "format" && k != "version" && k != "hardware" && k != "entries"
                && k != "meta") {
            warn("unknown key '" + k + "'; not used");
            return;
        }
    }
    if (j.contains("hardware")) {
        std::string why;
        if (!hardware_holds(j["hardware"], why)) {
            warn("made for other hardware (" + why + "); not used");
            return;
        }
    }
    if (!j.contains("entries") || !j["entries"].is_array()) {
        warn("no entries");
        return;
    }
    if (j["entries"].size() > kMaxEntries) {
        warn("more than 65536 entries");
        return;
    }
    size_t index = 0, dropped = 0;
    std::unordered_set<std::string> taken;
    for (const json &e : j["entries"]) {
        const bool named
                = e.is_object() && e.contains("id") && e["id"].is_string();
        const std::string id = named && valid_id(e["id"].get<std::string>())
                ? e["id"].get<std::string>()
                : "#" + std::to_string(index);
        ++index;
        std::string why;
        if (e.is_object()) {
            if (e.contains("id") && (!named || id[0] == '#'))
                why = "an id is 1 to 64 of letters, digits, '.', '_' and '-'";
            // A misspelled "match" would make the entry hold for every call.
            for (auto it = e.begin(); why.empty() && it != e.end(); ++it) {
                if (it.key() != "id" && it.key() != "match"
                        && it.key() != "config")
                    why = "unknown key '" + it.key() + "'";
            }
        }
        std::string clause;
        if (why.empty()) why = entry_text(e, clause);
        clause_t c;
        if (why.empty()) why = parse_clause(clause, c);
        for (const auto &[s, v] : c.sets) {
            if (why.empty() && info_of(s).where == scope::limit)
                why = std::string(info_of(s).name)
                        + " is a process limit, which no entry sets";
        }
        // The plan line's source=file:<id> names one entry.
        if (why.empty() && id[0] != '#' && taken.count(id) != 0)
            why = "an earlier entry has this id";
        if (!why.empty()) {
            if (++dropped <= kMaxEntryWarnings)
                warn("dropped entry '" + id + "': " + why);
            continue;
        }
        taken.insert(id);
        cfg.entries.push_back(std::move(c));
        cfg.entry_ids.push_back(id);
    }
    if (dropped > kMaxEntryWarnings)
        warn(std::to_string(dropped - kMaxEntryWarnings)
                + " more entries dropped");
}

config_t build(const char *text, const char *file) {
    config_t cfg;
    cfg.text = text != nullptr ? text : "";
    for (const std::string &raw : split(cfg.text, ';')) {
        if (raw.empty()) continue;
        clause_t c;
        const std::string why = parse_clause(raw, c);
        if (!why.empty()) {
            cfg.warnings.push_back(std::string(kEnv) + ": dropped clause '"
                    + raw + "': " + why);
            continue;
        }
        cfg.has_shape = cfg.has_shape || c.has_shape;
        cfg.clauses.push_back(std::move(c));
    }
    if (file != nullptr && *file != '\0') load_file(file, cfg);
    for (const clause_t &e : cfg.entries)
        cfg.has_shape = cfg.has_shape || e.has_shape;
    // The calls no shape filter selects: the first entry without one that
    // holds, whole, then for each setting the first clause without one that
    // holds and sets it.  call_settings_for resolves the others.
    using done_t = std::bitset<static_cast<size_t>(setting::count)>;
    for (int t = 0; t <= kTypes; ++t) {
        for (int a = 0; a < kApis; ++a) {
            for (int p = 0; p < kPhases; ++p) {
                call_knobs &k = cfg.call[p][t][a];
                for (size_t i = 0; i < cfg.entries.size(); ++i) {
                    const clause_t &e = cfg.entries[i];
                    if (e.has_shape || !matches(e, p, t, a)) continue;
                    cfg.call_file[p][t][a] = apply_entry_calls(e, k);
                    cfg.call_entry[p][t][a] = cfg.entry_ids[i].c_str();
                    break;
                }
                cfg.call_env[p][t][a]
                        = apply_calls(cfg.clauses, k, [&](const clause_t &c) {
                    return !c.has_shape && matches(c, p, t, a);
                });
            }
            plan_knobs &pk = cfg.plan[t][a];
            for (const clause_t &e : cfg.entries) {
                if (e.phase >= 0 || e.has_shape || !matches(e, 0, t, a))
                    continue;
                for (const auto &[s, v] : e.sets)
                    if (info_of(s).where == scope::plan) apply_plan(pk, s, v);
                break;
            }
            done_t done;
            for (const clause_t &c : cfg.clauses) {
                if (c.phase >= 0 || c.has_shape || !matches(c, 0, t, a))
                    continue;
                for (const auto &[s, v] : c.sets) {
                    if (info_of(s).where != scope::plan
                            || done[static_cast<size_t>(s)]) {
                        continue;
                    }
                    done[static_cast<size_t>(s)] = true;
                    apply_plan(pk, s, v);
                }
            }
        }
    }
    done_t done;
    for (const clause_t &c : cfg.clauses) {
        if (c.phase >= 0 || c.type >= 0 || c.api >= 0 || c.has_shape) continue;
        for (const auto &[s, v] : c.sets) {
            if (info_of(s).where != scope::limit
                    || done[static_cast<size_t>(s)])
                continue;
            done[static_cast<size_t>(s)] = true;
            apply_limit(cfg.limits, s, v);
        }
    }
    return cfg;
}

void log_config(const config_t &cfg) {
    if (apilog_info_enabled()) {
        apilog_info("[GRP_MATMUL.NTILE_FLAT_PARALLEL.CONFIG] machine: ",
                grp_machine::describe(
                        grp_machine::machine(), grp_machine::dot_rates()));
        const hw_facts_t f = hw_facts();
        std::string isa;
        for (const std::string &s : f.isa)
            isa += (isa.empty() ? "" : "+") + s;
        apilog_info(
                "[GRP_MATMUL.NTILE_FLAT_PARALLEL.CONFIG] hardware: l1d_kib=",
                f.l1d_kib, " l2_kib=", f.l2_kib, " l3_kib=", f.l3_kib,
                " l3_cores=", f.l3_cores, " cores=", f.cores,
                " isa=", isa.empty() ? "-" : isa);
        if (!cfg.text.empty()) {
            apilog_info("[GRP_MATMUL.NTILE_FLAT_PARALLEL.CONFIG] ", kEnv, "='",
                    cfg.text, "': ", cfg.clauses.size(), " clause(s)");
        }
        if (!cfg.file.empty()) {
            apilog_info("[GRP_MATMUL.NTILE_FLAT_PARALLEL.CONFIG] ", kFileEnv,
                    "='", cfg.file, "': ", cfg.entries.size(), " entries");
        }
    }
    if (!cfg.warnings.empty() && apilog_warning_enabled()) {
        for (const std::string &w : cfg.warnings)
            apilog_warning("[GRP_MATMUL.NTILE_FLAT_PARALLEL.CONFIG] ", w);
    }
}

std::atomic<const config_t *> g_config {nullptr};

std::mutex &config_mutex() {
    static auto *mutex = new std::mutex;
    return *mutex;
}

const config_t &config() {
    if (const config_t *c = g_config.load(std::memory_order_acquire)) return *c;
    std::lock_guard<std::mutex> lock(config_mutex());
    if (const config_t *c = g_config.load(std::memory_order_relaxed)) return *c;
    // Never destroyed: calls may still read it while static objects are
    // destroyed.
    const config_t *c
            = new config_t(build(std::getenv(kEnv), std::getenv(kFileEnv)));
    log_config(*c);
    g_config.store(c, std::memory_order_release);
    return *c;
}

/// The entries whose layer filters hold for `p`'s layer, by index: a
/// thread's last layer's, so calls of a layer check only their call filters.
const std::vector<int> &layer_entries(
        const config_t &cfg, const planner::gmm_problem_t &p) {
    struct cache_t {
        const config_t *cfg = nullptr;
        int key[9] = {};
        std::vector<int> entries;
    };
    thread_local cache_t cache;
    const int key[9] = {p.format, static_cast<int>(p.api),
            static_cast<int>(p.ep), p.experts, p.k13, planner::intermediate(p),
            p.topk, p.threads, p.fused ? 1 : 0};
    if (cache.cfg != &cfg || !std::equal(key, key + 9, cache.key)) {
        cache.cfg = &cfg;
        std::copy(key, key + 9, cache.key);
        cache.entries.clear();
        const int t = std::clamp(p.format, 0, kTypes);
        const int a = static_cast<int>(p.api);
        for (size_t i = 0; i < cfg.entries.size(); ++i) {
            const clause_t &e = cfg.entries[i];
            if ((e.type < 0 || e.type == t) && (e.api < 0 || e.api == a)
                    && shapes_hold(e, p, /*call=*/false)) {
                cache.entries.push_back(static_cast<int>(i));
            }
        }
    }
    return cache.entries;
}

/// `v` as the config writes a value of `s`.
std::string value_text(const setting_info &s, const double v) {
    if (s.choices != nullptr) {
        const std::vector<std::string> names = split(s.choices, '|');
        const size_t i = static_cast<size_t>(v);
        return i < names.size() ? names[i] : std::string("?");
    }
    if (s.integer) return std::to_string(static_cast<long long>(v));
    return number_text(v, 6);
}

double call_value(const call_knobs &k, const setting s) {
    switch (s) {
        case setting::units: return k.units;
        case setting::prompt_units: return k.prompt_units;
        case setting::sweep_rows: return k.sweep_rows;
        case setting::unit_order: return static_cast<int>(k.order);
        case setting::heavy_light: return k.heavy_light ? 1 : 0;
        case setting::share_mib: return k.share_mib;
        case setting::share_chunks: return k.share_chunks;
        case setting::share_min_steps: return k.share_min_steps;
        case setting::cost_wei_mult: return k.cost_wei_mult;
        case setting::chunk_rows: return k.chunk_rows;
        default: return 0;
    }
}

const char *scope_name(const scope s) {
    switch (s) {
        case scope::call: return "call";
        case scope::plan: return "plan";
        default: return "limit";
    }
}

} // namespace

const call_knobs &call_knobs_for(const grp_matmul_phase phase,
        const nr32::format_desc &f, const api_kind api) {
    const int p = phase == grp_matmul_phase::prompt ? 1 : 0;
    return config().call[p][nr32::format_index(f)][static_cast<int>(api)];
}

call_settings call_settings_for(const planner::gmm_problem_t &p) {
    const config_t &cfg = config();
    const int ph = p.phase == grp_matmul_phase::prompt ? 1 : 0;
    const int t = std::clamp(p.format, 0, kTypes);
    const int a = static_cast<int>(p.api);
    call_settings s;
    if (!cfg.has_shape) {
        s.k = cfg.call[ph][t][a];
        s.from_file = cfg.call_file[ph][t][a];
        s.from_env = cfg.call_env[ph][t][a];
        s.file_entry = cfg.call_entry[ph][t][a];
        return s;
    }
    if (!cfg.entries.empty()) {
        for (const int i : layer_entries(cfg, p)) {
            const clause_t &e = cfg.entries[i];
            if ((e.phase >= 0 && e.phase != ph)
                    || !shapes_hold(e, p, /*call=*/true)) {
                continue;
            }
            s.from_file = apply_entry_calls(e, s.k);
            s.file_entry = cfg.entry_ids[i].c_str();
            break;
        }
    }
    s.from_env = apply_calls(cfg.clauses, s.k, [&](const clause_t &c) {
        return matches(c, ph, t, a) && shapes_hold(c, p, false)
                && shapes_hold(c, p, true);
    });
    return s;
}

call_knobs call_knobs_for(const planner::gmm_problem_t &p, setting_mask *set) {
    const call_settings s = call_settings_for(p);
    if (set != nullptr) *set = s.from_file | s.from_env;
    return s.k;
}

std::string describe_call_settings(
        const call_knobs &k, const setting_mask set) {
    std::string out;
    for (const setting_info &s : kSettings) {
        if (s.where != scope::call || (set & bit_of(s.id)) == 0) continue;
        if (!out.empty()) out += ',';
        out += s.name;
        out += '=';
        out += value_text(s, call_value(k, s.id));
    }
    return out.empty() ? "-" : out;
}

const std::vector<setting_doc> &setting_docs() {
    static const auto *docs = [] {
        auto *v = new std::vector<setting_doc>;
        for (const setting_info &s : kSettings) {
            v->push_back({s.name, scope_name(s.where), s.lo, s.hi, s.integer,
                    s.choices, s.builtin, false, s.meaning});
        }
        return v;
    }();
    return *docs;
}

const std::vector<std::string> &config_filters() {
    static const auto *filters = [] {
        auto *v = new std::vector<std::string> {"phase", "dtype", "api", "act"};
        for (const char *name : kShapeNames)
            v->emplace_back(name);
        return v;
    }();
    return *filters;
}

std::string schema_json() {
    json j;
    j["format"] = kSchemaFormat;
    j["version"] = kSchemaVersion;
    j["config_env"] = kEnv;
    j["tuning_file"] = {{"env", kFileEnv}, {"format", kFileFormat},
            {"version", kFileVersion},
            {"semantics",
                    "first matching entry applies whole; the config env "
                    "then overrides setting by setting"}};
    json settings = json::array();
    for (const setting_info &s : kSettings) {
        json d = {{"name", s.name}, {"scope", scope_name(s.where)},
                {"integer", s.integer}, {"builtin", s.builtin},
                {"bits", "same"}, {"meaning", s.meaning}};
        if (s.choices != nullptr) {
            d["choices"] = split(s.choices, '|');
        } else {
            d["min"] = s.lo;
            d["max"] = s.hi;
        }
        settings.push_back(d);
    }
    j["settings"] = settings;
    json filters = json::array();
    std::vector<std::string> formats;
    for (const nr32::format_desc &f : nr32::kFormats)
        formats.emplace_back(f.name);
    filters.push_back({{"name", "phase"}, {"kind", "choice"},
            {"choices", {"decode", "prompt"}}, {"level", "call"}});
    filters.push_back({{"name", "dtype"}, {"kind", "choice"},
            {"choices", formats}, {"level", "layer"}});
    filters.push_back({{"name", "api"}, {"kind", "choice"},
            {"choices", {"routed", "grouped"}}, {"level", "layer"}});
    filters.push_back({{"name", "act"}, {"kind", "choice"},
            {"choices", split(kActChoices, '|')}, {"level", "layer"}});
    for (int f = 0; f < kShapes; ++f) {
        filters.push_back({{"name", kShapeNames[f]}, {"kind", "range"},
                {"level", kCallShape[f] ? "call" : "layer"}});
    }
    j["filters"] = filters;
    json fmts = json::array();
    for (int i = 0; i < nr32::kFormatCount; ++i) {
        const nr32::format_desc &f = nr32::kFormats[i];
        fmts.push_back({{"name", f.name}, {"elem_bits", f.elem_bits},
                {"u8_src", f.u8_src}, {"scaled", f.scaled()},
                {"always_grouped", f.always_grouped},
                {"family", planner::family_of(i).name}});
    }
    j["formats"] = fmts;
    json fams = json::array();
    for (const planner::gmm_family_t &f : planner::kFamilies) {
        fams.push_back({{"name", f.name},
                {"builds_on",
                        f.builds_on != nullptr ? json(f.builds_on) : json()}});
    }
    j["families"] = fams;
    j["hardware_fields"] = std::vector<std::string>(
            std::begin(kHardwareFields), std::end(kHardwareFields));
    const hw_facts_t f = hw_facts();
    j["machine"] = {{"l1d_kib", f.l1d_kib}, {"l2_kib", f.l2_kib},
            {"l3_kib", f.l3_kib}, {"l3_cores", f.l3_cores}, {"cores", f.cores},
            {"isa", f.isa}};
    j["plan_line"] = {{"tag", "[GRP_MATMUL.NTILE_FLAT_PARALLEL.PLAN]"},
            {"level", 4},
            {"fields",
                    {"api", "fmt", "family", "act", "phase", "E", "active",
                            "topk", "tokens", "rows", "max_rows", "threads",
                            "h", "i", "units", "n13", "runs", "sweep",
                            "chunk13", "chunk2", "order", "shared",
                            "share_chunks", "source", "cfg"}},
            {"signature",
                    {"units", "n13", "runs", "sweep", "chunk13", "chunk2",
                            "order", "shared", "share_chunks"}}};
    return j.dump(1);
}

const plan_knobs &plan_knobs_for(
        const nr32::format_desc &f, const api_kind api) {
    return config().plan[nr32::format_index(f)][static_cast<int>(api)];
}

const limits_t &limits() {
    return config().limits;
}

int64_t l2_budget_bytes(const nr32::format_desc &f, const api_kind api) {
    const grp_machine::machine_t &m = grp_machine::machine();
    const double frac = plan_knobs_for(f, api).l2_frac;
    if (frac <= 0) return m.l2_budget_bytes;
    return std::max<int64_t>(static_cast<int64_t>(m.l2_plan_bytes * frac), 1);
}

bool u8_src(const nr32::format_desc &f, const api_kind api) {
    if (!f.u8_src) return false;
    const switch3 s = plan_knobs_for(f, api).u8_src;
    return s == switch3::on
            || (s == switch3::automatic
                    && grp_machine::dot_rates().u8_src_pays);
}

} // namespace ntile_flat_parallel

void test_api::set_ntile_flat_parallel_config(const char *text) {
    using namespace ntile_flat_parallel;
    std::lock_guard<std::mutex> lock(config_mutex());
    // The previous config is kept: a call may still read it.  A given text
    // comes alone, so a test is not changed by the environment's tuning file.
    const config_t *c = new config_t(text != nullptr
                    ? build(text, nullptr)
                    : build(std::getenv(kEnv), std::getenv(kFileEnv)));
    log_config(*c);
    g_config.store(c, std::memory_order_release);
}

void test_api::set_ntile_flat_parallel_tuning(
        const char *text, const char *file) {
    using namespace ntile_flat_parallel;
    std::lock_guard<std::mutex> lock(config_mutex());
    const config_t *c = new config_t(build(text, file));
    log_config(*c);
    g_config.store(c, std::memory_order_release);
}

std::vector<std::string> test_api::ntile_flat_parallel_config_warnings() {
    return ntile_flat_parallel::config().warnings;
}

} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
