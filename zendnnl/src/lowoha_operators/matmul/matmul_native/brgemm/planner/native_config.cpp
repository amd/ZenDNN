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

#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_config.hpp"

#include <cctype>
#include <charconv>
#include <cstddef>
#include <iterator>
#include <limits>
#include <variant>
#include <system_error>
#include <type_traits>

#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/gemv/native_gemv_ukernel.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_config_fields.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_tuning_keys.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace native {

std::string_view native_text_trim(std::string_view s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front())))
        s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back())))
        s.remove_suffix(1);
    return s;
}

bool native_text_iequals(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i]))
                != std::tolower(static_cast<unsigned char>(b[i])))
            return false;
    }
    return true;
}

bool native_text_int64(std::string_view s, int64_t &v) {
    if (s.empty()) return false;
    const char *last = s.data() + s.size();
    const std::from_chars_result r = std::from_chars(s.data(), last, v);
    return r.ec == std::errc() && r.ptr == last;
}

bool native_text_bool(std::string_view s, bool &v) {
    if (s == "1" || native_text_iequals(s, "true")
            || native_text_iequals(s, "on")) {
        v = true;
        return true;
    }
    if (s == "0" || native_text_iequals(s, "false")
            || native_text_iequals(s, "off")) {
        v = false;
        return true;
    }
    return false;
}

namespace {

using key_type = native_key_type_t;

// The generic keys: the key's index in the visible order, then its name,
// type, min, max, step, pow2; a key that not every INT8 scheme applies lists
// the schemes that do
constexpr native_key_entry_t kGenericKeys[] = {
        {0, {"nr", key_type::int32, 16, 128, 1, true}},
        {1, {"mr", key_type::int32, 1, 12, 1, false}},
        {2, {"mb", key_type::int32, 1, 8192, 1, false}},
        {3, {"nb", key_type::int32, 16, kNativeKeyBig20, 16, false}},
        {4, {"kc", key_type::int32, 2, kNativeKeyBig30, 1, false}},
        {5, {"col_groups", key_type::int32, 0, 1024, 1, false}},
        {6, {"schedule", key_type::schedule, 0, 0, 1, false}},
        {7, {"traversal", key_type::traversal, 0, 0, 1, false}},
        {8, {"unit_tiles", key_type::int32, 1, 4096, 1, false}},
        {9, {"threads_cap", key_type::int32, 1, 4096, 1, false}},
        {10, {"min_tiles_per_thread", key_type::int32, 1, 64, 1, false}},
        {11, {"row_unit", key_type::int32, 1, 4096, 1, false}},
        {12, {"tile_rows", key_type::int32, 1, 12, 1, false}},
        {13, {"tall_rows", key_type::int32, 1, 12, 1, false}},
        {14, {"block_rows", key_type::int32, 1, 8192, 1, false}},
        {15, {"min_tile_cols", key_type::int32, 16, 32, 1, true}},
        {16, {"row_split", key_type::boolean, 0, 1, 1, false}},
        {17,
                {"min_pass_k", key_type::int32, 2, kNativeKeyBig20, 2, false,
                        kNativeKeyPerChannel}},
        {18, {"bf16_l2_pct", key_type::int32, 1, 1000, 1, false}},
        {19, {"kc_split", key_type::kc_split, 0, 0, 1, false}},
        {20, {"l3_pct", key_type::int32, 1, 1000, 1, false}},
        {21, {"domain_threads", key_type::int32, 1, 1024, 1, false}},
        {29, {"copy_block", key_type::int32, 1, 4096, 1, false}},
        {30,
                {"bf16_copy_par_min", key_type::int64, 0, kNativeKeyBig40, 1,
                        false}},
        {32, {"makespan", key_type::int32, 0, 1, 1, false}},
        {33, {"min_gain_pct", key_type::int32, 0, 100, 1, false}},
        {34, {"idle_pct", key_type::int32, 1, 100, 1, false}},
        {35, {"decode_m", key_type::int32, 0, kNativeKeyBig30, 1, false}},
        {36,
                {"l1_pass", key_type::int32, 0, 1, 1, false,
                        kNativeKeyPerChannel}},
        {37,
                {"l1_pct", key_type::int32, -1, 1000, 1, false,
                        kNativeKeyPerChannel}},
        {38,
                {"l1_pass_max_mb", key_type::int32, 1, 8192, 1, false,
                        kNativeKeyPerChannel}},
        {39, {"traffic_groups", key_type::int32, 0, 1, 1, false}},
        {40, {"bf16_alias", key_type::int32, 0, 1, 1, false}},
        {41, {"bf16_alias_mr", key_type::int32, 1, 12, 1, false}},
        {48, {"blocks", key_type::int32, 0, 1, 1, false}},
        {49,
                {"bf16_blocks_min_m", key_type::int32, 1, kNativeKeyBig30, 1,
                        false}},
        // The cost model's switch, margin and the inputs of its price of a
        // tile slice also apply to the per-group tile of an s4 weight.
        {51, {"cost_model", key_type::int32, 0, 1, 1, false}},
        {52, {"cm_gain_pct", key_type::int32, 0, 100, 1, false}},
        {53, {"cm_short_rows", key_type::int32, 1, 12, 1, false}},
        {54, {"cm_fma_pipes", key_type::int32, 0, 16, 1, false}},
        {55, {"cm_fma_lat", key_type::int32, 0, 64, 1, false}},
        {56, {"cm_call_cycles", key_type::int32, 0, kNativeKeyBig20, 1, false}},
        {57, {"cm_tall_pct", key_type::int32, -1, 100, 1, false}},
        {58, {"cm_l2_bytes", key_type::int32, 1, 4096, 1, false}},
        {59, {"cm_l3_cycles", key_type::int32, 0, kNativeKeyBig20, 1, false}},
        {60, {"cm_mem_cycles", key_type::int32, 0, kNativeKeyBig20, 1, false}},
        {61,
                {"cm_prefetch_kib", key_type::int32, 0, kNativeKeyBig20, 1,
                        false}},
        {62, {"cm_overlap_pct", key_type::int32, 0, 100, 1, false}},
        {63,
                {"cm_reuse_pct", key_type::int32, 1, 1000, 1, false,
                        kNativeKeyPerChannel}},
        {64,
                {"cm_stream_cycles", key_type::int32, -1, kNativeKeyBig20, 1,
                        false}},
        {65, {"cm_sync_tiles", key_type::int32, 0, kNativeKeyBig20, 1, false}},
        {66,
                {"cm_group_slab_pct", key_type::int32, 1, 100000, 1, false,
                        kNativeKeyPerChannel}},
        {67,
                {"cm_group_l3_pct", key_type::int32, 1, 100000, 1, false,
                        kNativeKeyPerChannel}},
        {68,
                {"cm_group_skew_pct", key_type::int32, 100, 100000, 1, false,
                        kNativeKeyPerChannel}},
        {69,
                {"cm_group_rows_pct", key_type::int32, 100, 200, 1, false,
                        kNativeKeyPerChannel}},
        {70, {"cm_drift_kib", key_type::int32, 0, kNativeKeyBig30, 1, false}},
        {71, {"cm_pass_kib", key_type::int32, 0, kNativeKeyBig20, 1, false}},
        {72, {"cm_pass_calls", key_type::int32, 1, 4096, 1, false}},
        {73, {"cm_block_kib", key_type::int32, 0, kNativeKeyBig30, 1, false}},
        {74, {"cm_block_k", key_type::int32, 0, kNativeKeyBig30, 1, false}},
        // An M = 1 call: the GEMV kernels or the tiles, the blocks of one
        // GEMV kernel call, and the layouts the calling thread runs alone.
        {77, {"gemv", key_type::boolean, 0, 1, 1, false}},
        {78,
                {"gemv_blocks", key_type::int32, 1, kNativeGemvMaxBlocks, 1,
                        false}},
        {79, {"gemv_one_thread_pct", key_type::int32, 0, 1000, 1, false}},
};

using c = native_config_t;
using p = heuristic_params_t;

/// The fields of kGenericKeys, in the same order.
constexpr native_key_field_t kGenericFields[] = {
        native_bind<&c::nr, &p::nr>(),
        native_bind<&c::mr, &p::mr>(),
        native_bind<&c::mb, &p::mb>(),
        native_bind<&c::nb, &p::nb>(),
        native_bind<&c::kc, &p::kc>(),
        native_bind<&c::col_groups, &p::col_groups>(),
        native_bind<&c::schedule, &p::schedule>(),
        native_bind<&c::traversal, &p::traversal>(),
        native_bind<&c::unit_tiles, &p::unit_tiles>(),
        native_bind<&c::threads_cap, &p::threads_cap>(),
        native_bind<&c::min_tiles_per_thread, &p::min_tiles_per_thread>(),
        native_bind<&c::row_unit, &p::row_unit>(),
        native_bind<&c::tile_rows, &p::tile_rows>(),
        native_bind<&c::tall_rows, &p::tall_rows>(),
        native_bind<&c::block_rows, &p::block_rows>(),
        native_bind<&c::min_tile_cols, &p::min_tile_cols>(),
        native_bind<&c::row_split, &p::row_split>(),
        native_bind<&c::min_pass_k, &p::min_pass_k>(),
        native_bind<&c::bf16_l2_pct, &p::bf16_l2_pct>(),
        native_bind<&c::kc_split, &p::kc_split>(),
        native_bind<&c::l3_pct, &p::l3_pct>(),
        native_bind<&c::domain_threads, &p::domain_threads>(),
        native_bind<&c::copy_block, &p::copy_block>(),
        native_bind<&c::bf16_copy_par_min, &p::bf16_copy_par_min>(),
        native_bind<&c::makespan, &p::makespan>(),
        native_bind<&c::min_gain_pct, &p::min_gain_pct>(),
        native_bind<&c::idle_pct, &p::idle_pct>(),
        native_bind<&c::decode_m, &p::decode_m>(),
        native_bind<&c::l1_pass, &p::l1_pass>(),
        native_bind<&c::l1_pct, &p::l1_pct>(),
        native_bind<&c::l1_pass_max_mb, &p::l1_pass_max_mb>(),
        native_bind<&c::traffic_groups, &p::traffic_groups>(),
        native_bind<&c::bf16_alias, &p::bf16_alias>(),
        native_bind<&c::bf16_alias_mr, &p::bf16_alias_mr>(),
        native_bind<&c::blocks, &p::blocks>(),
        native_bind<&c::bf16_blocks_min_m, &p::bf16_blocks_min_m>(),
        native_bind<&c::cost_model, &p::cost_model>(),
        native_bind<&c::cm_gain_pct, &p::cm_gain_pct>(),
        native_bind<&c::cm_short_rows, &p::cm_short_rows>(),
        native_bind<&c::cm_fma_pipes, &p::cm_fma_pipes>(),
        native_bind<&c::cm_fma_lat, &p::cm_fma_lat>(),
        native_bind<&c::cm_call_cycles, &p::cm_call_cycles>(),
        native_bind<&c::cm_tall_pct, &p::cm_tall_pct>(),
        native_bind<&c::cm_l2_bytes, &p::cm_l2_bytes>(),
        native_bind<&c::cm_l3_cycles, &p::cm_l3_cycles>(),
        native_bind<&c::cm_mem_cycles, &p::cm_mem_cycles>(),
        native_bind<&c::cm_prefetch_kib, &p::cm_prefetch_kib>(),
        native_bind<&c::cm_overlap_pct, &p::cm_overlap_pct>(),
        native_bind<&c::cm_reuse_pct, &p::cm_reuse_pct>(),
        native_bind<&c::cm_stream_cycles, &p::cm_stream_cycles>(),
        native_bind<&c::cm_sync_tiles, &p::cm_sync_tiles>(),
        native_bind<&c::cm_group_slab_pct, &p::cm_group_slab_pct>(),
        native_bind<&c::cm_group_l3_pct, &p::cm_group_l3_pct>(),
        native_bind<&c::cm_group_skew_pct, &p::cm_group_skew_pct>(),
        native_bind<&c::cm_group_rows_pct, &p::cm_group_rows_pct>(),
        native_bind<&c::cm_drift_kib, &p::cm_drift_kib>(),
        native_bind<&c::cm_pass_kib, &p::cm_pass_kib>(),
        native_bind<&c::cm_pass_calls, &p::cm_pass_calls>(),
        native_bind<&c::cm_block_kib, &p::cm_block_kib>(),
        native_bind<&c::cm_block_k, &p::cm_block_k>(),
        native_bind<&c::gemv, &p::gemv>(),
        native_bind<&c::gemv_blocks, &p::gemv_blocks>(),
        native_bind<&c::gemv_one_thread_pct, &p::gemv_one_thread_pct>(),
};
static_assert(std::size(kGenericFields) == std::size(kGenericKeys),
        "a field per key, in the order of the table");

/// A key table and the fields of its keys.
struct key_table_t {
    const native_key_entry_t *keys;
    const native_key_field_t *fields;
    size_t count;
};

/// The key tables: the generic keys, then each module's.
constexpr key_table_t kTables[] = {
        {kGenericKeys, kGenericFields, std::size(kGenericKeys)},
        {kNativeBf16Keys, kNativeBf16KeyFields, std::size(kNativeBf16Keys)},
        {kNativeF16Keys, kNativeF16KeyFields, std::size(kNativeF16Keys)},
        {kNativeInt8Keys, kNativeInt8KeyFields, std::size(kNativeInt8Keys)},
        {kNativeInt4Keys, kNativeInt4KeyFields, std::size(kNativeInt4Keys)},
        {kNativeQ4_0Keys, kNativeQ4_0KeyFields, std::size(kNativeQ4_0Keys)},
        {kNativeQ4_KKeys, kNativeQ4_KKeyFields, std::size(kNativeQ4_KKeys)},
};

constexpr size_t key_count() {
    size_t n = 0;
    for (const key_table_t &t : kTables)
        n += t.count;
    return n;
}
constexpr size_t kKeyCount = key_count();

/// Every key in the visible order, with its field.
struct key_list_t {
    native_config_key_t keys[kKeyCount];
    const native_key_field_t *fields[kKeyCount];
};

/// Each key at its index.
constexpr key_list_t make_key_list() {
    key_list_t l {};
    for (const key_table_t &t : kTables) {
        for (size_t i = 0; i < t.count; ++i) {
            const size_t at = static_cast<size_t>(t.keys[i].order);
            l.keys[at] = t.keys[i].key;
            l.fields[at] = &t.fields[i];
        }
    }
    return l;
}

/// Whether each index of the visible order, 0 to the last key, holds one
/// key.
constexpr bool orders_once() {
    for (size_t at = 0; at < kKeyCount; ++at) {
        int keys = 0;
        for (const key_table_t &t : kTables)
            for (size_t i = 0; i < t.count; ++i)
                if (t.keys[i].order == static_cast<int>(at)) ++keys;
        if (keys != 1) return false;
    }
    return true;
}
static_assert(orders_once(), "each index of the visible order holds one key");

constexpr key_list_t kKeyList = make_key_list();

const char *const kScheduleNames[] = {"auto", "slice", "row_groups", "blocks"};
const char *const kTraversalNames[] = {"m_inner", "n_inner"};
const char *const kKcSplitNames[] = {"budget", "equal"};

/// "32/16" (any order, any subset) as a width mask.
bool parse_cw(std::string_view s, uint8_t &mask) {
    mask = 0;
    for (;;) {
        const size_t slash = s.find('/');
        int64_t w = 0;
        if (!native_text_int64(native_text_trim(s.substr(0, slash)), w))
            return false;
        if (w == 16)
            mask = static_cast<uint8_t>(mask | kNativeInt8Cw16);
        else if (w == 32)
            mask = static_cast<uint8_t>(mask | kNativeInt8Cw32);
        else
            return false;
        if (slash == std::string_view::npos) return true;
        s.remove_prefix(slash + 1);
    }
}

template <typename E, size_t N>
bool parse_enum(std::string_view s, const char *const (&names)[N], E &v) {
    for (size_t i = 0; i < N; ++i) {
        if (native_text_iequals(s, names[i])) {
            v = static_cast<E>(i);
            return true;
        }
    }
    return false;
}

template <typename E, size_t N>
bool enum_ok(E v, const char *const (&)[N]) {
    return static_cast<size_t>(v) < N;
}

template <typename E, size_t N>
const char *enum_name(E v, const char *const (&names)[N]) {
    return enum_ok(v, names) ? names[static_cast<size_t>(v)] : "?";
}

template <typename T>
bool parse_value(std::string_view s, T &v) {
    if constexpr (std::is_same_v<T, bool>) {
        return native_text_bool(s, v);
    } else if constexpr (std::is_same_v<T, uint8_t>) {
        return parse_cw(s, v);
    } else if constexpr (std::is_same_v<T, native_schedule_t>) {
        return parse_enum(s, kScheduleNames, v);
    } else if constexpr (std::is_same_v<T, native_traversal_t>) {
        return parse_enum(s, kTraversalNames, v);
    } else if constexpr (std::is_same_v<T, native_kc_split_t>) {
        return parse_enum(s, kKcSplitNames, v);
    } else if constexpr (std::is_same_v<T, int>) {
        int64_t x = 0;
        if (!native_text_int64(s, x) || x < std::numeric_limits<int>::min()
                || x > std::numeric_limits<int>::max())
            return false;
        v = static_cast<int>(x);
        return true;
    } else {
        return native_text_int64(s, v);
    }
}

template <typename T>
std::string format_value(const T &v) {
    if constexpr (std::is_same_v<T, bool>) {
        return v ? "1" : "0";
    } else if constexpr (std::is_same_v<T, uint8_t>) {
        std::string s;
        for (const int w : {32, 16}) {
            const int bit = w == 32 ? kNativeInt8Cw32 : kNativeInt8Cw16;
            if ((v & bit) == 0) continue;
            if (!s.empty()) s += '/';
            s += std::to_string(w);
        }
        return s;
    } else if constexpr (std::is_same_v<T, native_schedule_t>) {
        return enum_name(v, kScheduleNames);
    } else if constexpr (std::is_same_v<T, native_traversal_t>) {
        return enum_name(v, kTraversalNames);
    } else if constexpr (std::is_same_v<T, native_kc_split_t>) {
        return enum_name(v, kKcSplitNames);
    } else {
        return std::to_string(v);
    }
}

std::string range_text(const native_config_key_t &key, int64_t v) {
    std::string s = std::string(key.name) + "=" + std::to_string(v)
            + " is not one of ";
    if (key.pow2)
        s += "the powers of two in ";
    else if (key.step > 1)
        s += "the multiples of " + std::to_string(key.step) + " in ";
    return s + std::to_string(key.min) + " .. " + std::to_string(key.max);
}

template <typename T>
bool check_value(const native_config_key_t &key, const T &v, std::string &why) {
    if constexpr (std::is_same_v<T, bool>) {
        return true;
    } else if constexpr (std::is_same_v<T, uint8_t>) {
        if ((v & kNativeInt8Cw16) != 0 && (v & ~kNativeInt8CwAll) == 0)
            return true;
        why = "int8_cw must list 16, and only 16 or 32";
        return false;
    } else if constexpr (std::is_same_v<T, native_schedule_t>) {
        if (enum_ok(v, kScheduleNames)) return true;
        why = "bad schedule";
        return false;
    } else if constexpr (std::is_same_v<T, native_traversal_t>) {
        if (enum_ok(v, kTraversalNames)) return true;
        why = "bad traversal";
        return false;
    } else if constexpr (std::is_same_v<T, native_kc_split_t>) {
        if (enum_ok(v, kKcSplitNames)) return true;
        why = "bad kc_split";
        return false;
    } else {
        const int64_t x = v;
        if (x >= key.min && x <= key.max && x % key.step == 0
                && (!key.pow2 || (x & (x - 1)) == 0))
            return true;
        why = range_text(key, x);
        return false;
    }
}

template <typename T>
bool parse_into(std::optional<T> &slot, std::string_view value) {
    T v {};
    if (!parse_value(value, v)) return false;
    slot = v;
    return true;
}

/// Parses one "key=value" into cfg; a key may appear once.
bool parse_setting(
        std::string_view token, native_config_t &cfg, std::string &why) {
    const size_t eq = token.find('=');
    if (eq == std::string_view::npos) {
        why = "'" + std::string(token) + "' is not key=value";
        return false;
    }
    const std::string_view key = native_text_trim(token.substr(0, eq));
    const std::string_view value = native_text_trim(token.substr(eq + 1));
    const key_list_t &l = kKeyList;
    size_t i = 0;
    while (i < kKeyCount && !native_text_iequals(key, l.keys[i].name))
        ++i;
    if (i == kKeyCount) {
        why = "unknown key '" + std::string(key) + "'";
        return false;
    }
    bool twice = false;
    bool parsed = true;
    std::visit([&](auto b) {
        auto &slot = native_key_slot(b, cfg);
        if (slot)
            twice = true;
        else
            parsed = parse_into(slot, value);
    }, *l.fields[i]);
    if (twice) {
        why = "key '" + std::string(l.keys[i].name) + "' given twice";
        return false;
    }
    if (!parsed) {
        why = "bad value '" + std::string(value) + "' for " + l.keys[i].name;
        return false;
    }
    return true;
}

} // namespace

const native_config_key_t *native_config_keys(size_t &count) {
    count = kKeyCount;
    return kKeyList.keys;
}

bool native_config_t::empty() const {
    const key_list_t &l = kKeyList;
    for (size_t i = 0; i < kKeyCount; ++i) {
        bool set = false;
        std::visit([&](auto b) { set = native_key_slot(b, *this).has_value(); },
                *l.fields[i]);
        if (set) return false;
    }
    return true;
}

bool native_config_t::operator==(const native_config_t &o) const {
    const key_list_t &l = kKeyList;
    for (size_t i = 0; i < kKeyCount; ++i) {
        bool same = true;
        std::visit([&](auto b) {
            same = native_key_slot(b, *this) == native_key_slot(b, o);
        }, *l.fields[i]);
        if (!same) return false;
    }
    return true;
}

bool parse_native_config(
        std::string_view text, native_config_t &cfg, std::string &why) {
    cfg = native_config_t {};
    text = native_text_trim(text);
    if (text.empty()) return true;
    for (;;) {
        const size_t comma = text.find(',');
        if (!parse_setting(native_text_trim(text.substr(0, comma)), cfg, why))
            return false;
        if (comma == std::string_view::npos) break;
        text.remove_prefix(comma + 1);
    }
    return check_native_config(cfg, why);
}

std::string format_native_config(const native_config_t &cfg) {
    std::string out;
    const key_list_t &l = kKeyList;
    for (size_t i = 0; i < kKeyCount; ++i) {
        std::visit([&](auto b) {
            const auto &v = native_key_slot(b, cfg);
            if (!v) return;
            if (!out.empty()) out += ',';
            out += l.keys[i].name;
            out += '=';
            out += format_value(*v);
        }, *l.fields[i]);
    }
    return out;
}

void merge_native_config(
        native_config_t &base, const native_config_t &overlay) {
    const key_list_t &l = kKeyList;
    for (size_t i = 0; i < kKeyCount; ++i) {
        std::visit([&](auto b) {
            const auto &v = native_key_slot(b, overlay);
            if (v) native_key_slot(b, base) = v;
        }, *l.fields[i]);
    }
    if (overlay.schedule || overlay.col_groups) {
        base.schedule = overlay.schedule;
        base.col_groups = overlay.col_groups;
    }
    if (overlay.nb || overlay.unit_tiles) {
        base.nb = overlay.nb;
        base.unit_tiles = overlay.unit_tiles;
    }
}

bool check_native_config(const native_config_t &cfg, std::string &why) {
    const key_list_t &l = kKeyList;
    for (size_t i = 0; i < kKeyCount; ++i) {
        bool ok = true;
        std::visit([&](auto b) {
            const auto &v = native_key_slot(b, cfg);
            if (v) ok = check_value(l.keys[i], *v, why);
        }, *l.fields[i]);
        if (!ok) return false;
    }
    if (cfg.schedule && cfg.col_groups) {
        if (*cfg.schedule == native_schedule_t::slice && *cfg.col_groups > 0) {
            why = "schedule=slice with col_groups > 0";
            return false;
        }
        if (*cfg.schedule == native_schedule_t::row_groups
                && *cfg.col_groups == 0) {
            why = "schedule=row_groups with col_groups=0";
            return false;
        }
        if (*cfg.schedule == native_schedule_t::blocks) {
            why = "schedule=blocks with col_groups";
            return false;
        }
    }
    return true;
}

heuristic_params_t apply_native_config(
        heuristic_params_t params, const native_config_t &cfg) {
    const key_list_t &l = kKeyList;
    for (size_t i = 0; i < kKeyCount; ++i) {
        std::visit([&](auto b) {
            const auto &v = native_key_slot(b, cfg);
            if (v) native_key_value(b, params) = *v;
        }, *l.fields[i]);
    }
    return params;
}

native_config_t native_config_for_scheme(const native_config_t &cfg,
        native_int8_scheme_t scheme, std::string *dropped) {
    native_config_t out = cfg;
    const key_list_t &l = kKeyList;
    for (size_t i = 0; i < kKeyCount; ++i) {
        if (l.keys[i].applies_to(scheme)) continue;
        std::visit([&](auto b) {
            auto &v = native_key_slot(b, out);
            if (!v) return;
            v.reset();
            if (dropped == nullptr) return;
            if (!dropped->empty()) *dropped += ',';
            *dropped += l.keys[i].name;
        }, *l.fields[i]);
    }
    return out;
}

} // namespace native
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
