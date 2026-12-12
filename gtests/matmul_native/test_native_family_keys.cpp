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

// The key tables of the family modules (families/<type>/<type>_keys.hpp):
// a table's keys at their extreme legal values, each alone and all at once,
// change no plan of another family, and they change plans of their own.
// The INT8 tile's fields, which every plan carries and only the plans of
// the INT8 tile read, are not compared in the plans of the float families
// under the INT8 keys; the INT4 tile reads the INT8 tile's keys (int4 builds
// on int8).  The machines take the example caches with L3 domains of 8
// cores or a wide one, each with and without an L3: both values of every
// machine condition the rules read (a further one doubles the list).  The
// cases plan every route a listed weight can take on the build.  The tests
// are of the NativeConfigSchema suite, which the PR CI's tuner step runs.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "lowoha_operators/matmul/matmul_native/brgemm/families/bf16/bf16_keys.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/families/f16/f16_keys.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/families/ggml/q4_0/q4_0_keys.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/families/ggml/q4_k/q4_k_keys.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/families/int4/int4_keys.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_keys.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_uarch.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/native_kernel_registry.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_config.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_machine.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_planner.hpp"
#include "lowoha_operators/matmul/matmul_native/common/cost_model.hpp"
#include "lowoha_operators/matmul/matmul_native/native_layout_policy.hpp"
#include "matmul_native/families/native_int8_fields.hpp"

namespace {

namespace nat = zendnnl::lowoha::matmul::native;
using zendnnl::memory::data_type_t;

/// A family module's key table.
struct key_table_t {
    const char *family;
    const nat::native_key_entry_t *keys;
    size_t count;
};

/// The key table of every family module that has one (f32 has none).
const key_table_t kKeyTables[] = {
        {"bf16", nat::kNativeBf16Keys, std::size(nat::kNativeBf16Keys)},
        {"f16", nat::kNativeF16Keys, std::size(nat::kNativeF16Keys)},
        {"int8", nat::kNativeInt8Keys, std::size(nat::kNativeInt8Keys)},
        {"int4", nat::kNativeInt4Keys, std::size(nat::kNativeInt4Keys)},
        {"q4_0", nat::kNativeQ4_0Keys, std::size(nat::kNativeQ4_0Keys)},
        {"q4_k", nat::kNativeQ4_KKeys, std::size(nat::kNativeQ4_KKeys)},
};

/// Whether the keys of family keys may change a plan of family plans: its
/// own, or one of a family that builds on it (int4 and the GGML formats'
/// families on int8).
bool may_change(const std::string &keys, const std::string &plans) {
    return keys == plans || (keys == "int8" && plans == "int4")
            || (keys == "int8" && plans == "q4_0")
            || (keys == "int8" && plans == "q8_0")
            || (keys == "int8" && plans == "q4_k");
}

/// A weight of a family: its type, the INT8 scheme, the group size along K
/// of an s4 weight (0: one group over K), the source of an INT8 call (none: a
/// bf16 source the call quantizes) and the GGML format of a weight the unpack
/// normalized.  The problem of an s8 weight carries no group size
/// (make_native_problem sets one for the formats of group scales only).
struct weight_t {
    const char *family;
    const char *name;
    data_type_t wei;
    nat::native_int8_scheme_t scheme;
    int group;
    data_type_t src = data_type_t::none;
    nat::native_ggml_t ggml = nat::native_ggml_t::none;
};

constexpr nat::native_int8_scheme_t kPerChannel
        = nat::native_int8_scheme_t::per_channel;
constexpr nat::native_int8_scheme_t kPerGroup
        = nat::native_int8_scheme_t::per_group;

const weight_t kWeights[] = {
        {"bf16", "bf16", data_type_t::bf16, kPerChannel, 0},
        {"f32", "f32", data_type_t::f32, kPerChannel, 0},
        {"f16", "f16", data_type_t::f16, kPerChannel, 0},
        {"int8", "s8 per channel", data_type_t::s8, kPerChannel, 0},
        {"int8", "s8 per channel, u8 source", data_type_t::s8, kPerChannel, 0,
                data_type_t::u8},
        {"int8", "s8 per group", data_type_t::s8, kPerGroup, 0},
        {"int4", "s4 groups of 128", data_type_t::s4, kPerGroup, 128},
        {"int4", "s4 one group", data_type_t::s4, kPerGroup, 0},
        {"q4_0", "Q4_0", data_type_t::s4, kPerGroup, 32, data_type_t::none,
                nat::native_ggml_t::q4_0},
        {"q8_0", "Q8_0", data_type_t::s8, kPerGroup, 0, data_type_t::none,
                nat::native_ggml_t::q8_0},
        {"q4_k", "Q4_K", data_type_t::s4, kPerGroup, 32, data_type_t::none,
                nat::native_ggml_t::q4_k},
};

/// The example machine's caches with L3 domains of domain cores; l3 false:
/// no L3; wide_dot: a CPU of the flag int8_wide_dot.
nat::UarchParams machine(int domain, bool l3, bool wide_dot = false) {
    nat::UarchParams u;
    u.l1d_bytes = 48 << 10;
    u.l2_bytes = 1 << 20;
    u.l3_domain_bytes = l3 ? 32 << 20 : 0;
    u.l3_detected = l3;
    u.family_l3_cores = 1;
    u.l3_domain_cores = domain;
    u.flags = wide_dot ? nat::native_flag_bit(nat::kNativeInt8WideDotFlag.id)
                       : 0;
    return u;
}

// Both values of every condition of native_machine_t: the width of the L3
// domain, with and without an L3, and the INT8 dot products of
// int8_wide_dot on either domain.
const nat::UarchParams kMachines[] = {machine(8, true),
        machine(2 * nat::kNativeWideDomainCores, true), machine(8, false),
        machine(2 * nat::kNativeWideDomainCores, false), machine(8, true, true),
        machine(2 * nat::kNativeWideDomainCores, true, true)};

nat::native_problem_t problem(
        const weight_t &w, int M, int N, int K, int threads) {
    const bool quantized = w.wei == data_type_t::s8 || w.wei == data_type_t::s4;
    nat::native_problem_t p;
    p.M = M;
    p.N = N;
    p.K = K;
    p.pack_nr = nat::kNativeLayoutPackNr;
    p.threads = threads;
    p.src_dt = w.src != data_type_t::none ? w.src
            : quantized                   ? data_type_t::bf16
                                          : w.wei;
    p.wei_dt = w.wei;
    p.dst_dt = quantized ? data_type_t::bf16 : w.wei;
    p.dynamic_quant = quantized && p.src_dt == data_type_t::bf16;
    p.int8_scheme = w.scheme;
    if (w.wei == data_type_t::s4) {
        p.wei_group_size = w.group > 0 ? w.group : K;
        p.wei_scale_bytes = 4;
    }
    p.ggml = w.ggml;
    return p;
}

/// Every field of plan q the planner decides and its verdict for p; the
/// INT8 tile's fields with tile.
std::string plan_text(const nat::native_plan_t &q,
        const nat::native_problem_t &p, bool tile) {
    std::ostringstream os;
    os << "nr=" << q.nr << " mr=" << q.mr << " mb=" << q.mb
       << " m_blocks=" << q.m_blocks << " n_tiles=" << q.n_tiles
       << " kc=" << q.kc << " kind=" << nat::native_family(q.kind).name
       << " route=" << static_cast<int>(q.route) << " threads=" << q.threads
       << " col_groups=" << q.col_groups << " unit_tiles=" << q.unit_tiles
       << " domain_threads=" << q.domain_threads << " row_unit=" << q.row_unit
       << " traversal=" << static_cast<int>(q.traversal)
       << " sb_blocks=" << q.sb_blocks << " scratch=" << q.scratch_floats
       << " copy_block=" << q.copy_block << " copy_par_min=" << q.copy_par_min
       << " gemv=" << q.gemv << " gemv_blocks=" << q.gemv_blocks
       << " gemv_one_thread_pct=" << q.gemv_one_thread_pct;
    if (tile) os << " int8=" << native_brgemm_test::int8_fields_text(q.int8);
    const char *why = nat::validate_native_plan(q, p);
    os << " valid=" << (why == nullptr ? "1" : why);
    return os.str();
}

/// A problem on a machine and its built-in plan, with and without the INT8
/// tile's fields.
struct case_t {
    const weight_t *w;
    nat::native_problem_t p;
    int machine;
    std::string plan, plan_rows;
    nat::native_route_t route;
};

const std::vector<case_t> &cases() {
    static const std::vector<case_t> out = [] {
        std::vector<case_t> v;
        const nat::heuristic_params_t hp {};
        for (int m = 0; m < static_cast<int>(std::size(kMachines)); ++m)
            for (const weight_t &w : kWeights)
                for (int M : {1, 4, 32, 256, 2048, 8192})
                    for (int N : {256, 2048, 12288})
                        for (int K : {512, 4096})
                            for (int threads : {1, 16, 24, 64}) {
                                case_t c {&w, problem(w, M, N, K, threads), m,
                                        {}, {}, {}};
                                const nat::native_plan_t q
                                        = nat::heuristic_plan(
                                                c.p, kMachines[m], hp);
                                c.plan = plan_text(q, c.p, true);
                                c.plan_rows = plan_text(q, c.p, false);
                                c.route = q.route;
                                v.push_back(c);
                            }
        return v;
    }();
    return out;
}

/// The extreme legal values of key k: the least and the largest value of an
/// integer key (multiples of its step, powers of two of a pow2 key), both
/// values of a boolean one, the narrowest and the widest list of INT8
/// widths; none of a type not listed here.
std::vector<std::string> extremes(const nat::native_config_key_t &k) {
    switch (k.type) {
        case nat::native_key_type_t::int32:
        case nat::native_key_type_t::int64: {
            int64_t lo = k.min, hi = k.min + (k.max - k.min) / k.step * k.step;
            if (k.pow2) {
                lo = 1;
                while (lo < k.min)
                    lo *= 2;
                hi = lo;
                while (hi * 2 <= k.max)
                    hi *= 2;
            }
            return {std::to_string(lo), std::to_string(hi)};
        }
        case nat::native_key_type_t::boolean: return {"0", "1"};
        case nat::native_key_type_t::cw_list: return {"16", "32/16"};
        default: return {};
    }
}

/// The configs of table t: each key alone at each of its extremes, then
/// every key at its first and at its last extreme.
std::vector<std::string> configs(const key_table_t &t) {
    std::vector<std::string> out;
    std::string first, last;
    for (size_t i = 0; i < t.count; ++i) {
        const nat::native_config_key_t &k = t.keys[i].key;
        const std::vector<std::string> v = extremes(k);
        if (v.empty()) {
            ADD_FAILURE() << k.name << " of the " << t.family
                          << " table: no extremes for its type";
            continue;
        }
        for (const std::string &x : v)
            out.push_back(std::string(k.name) + "=" + x);
        first += (first.empty() ? "" : ",") + std::string(k.name) + "="
                + v.front();
        last += (last.empty() ? "" : ",") + std::string(k.name) + "="
                + v.back();
    }
    if (t.count > 1) {
        out.push_back(first);
        out.push_back(last);
    }
    return out;
}

nat::heuristic_params_t params(const std::string &text) {
    nat::native_config_t cfg;
    std::string why;
    EXPECT_TRUE(nat::parse_native_config(text, cfg, why))
            << text << ": " << why;
    return nat::apply_native_config(nat::heuristic_params_t {}, cfg);
}

/// The cases of family plans whose plan some config of cfgs (of the keys of
/// table t) changes; the first changes listed as failures with report.
size_t changed(const key_table_t &t, const std::vector<std::string> &cfgs,
        const std::string &plans, bool report) {
    constexpr size_t kListed = 20;
    const bool rows
            = std::string(t.family) == "int8" && !may_change(t.family, plans);
    std::vector<nat::heuristic_params_t> hps;
    for (const std::string &cfg : cfgs)
        hps.push_back(params(cfg));
    size_t count = 0;
    for (const case_t &c : cases()) {
        if (plans != c.w->family) continue;
        for (size_t i = 0; i < hps.size(); ++i) {
            const std::string after = plan_text(
                    nat::heuristic_plan(c.p, kMachines[c.machine], hps[i]), c.p,
                    !rows);
            const std::string &before = rows ? c.plan_rows : c.plan;
            if (after == before) continue;
            if (report && count < kListed)
                ADD_FAILURE()
                        << cfgs[i] << " (" << t.family
                        << " keys) changes the plan of " << c.w->name
                        << " M=" << c.p.M << " N=" << c.p.N << " K=" << c.p.K
                        << " threads=" << c.p.threads << " on machine "
                        << c.machine << "\n  built-in: " << before
                        << "\n  with the keys: " << after;
            ++count;
            break;
        }
    }
    return count;
}

std::vector<std::string> families() {
    std::vector<std::string> out;
    for (const weight_t &w : kWeights)
        if (std::find(out.begin(), out.end(), w.family) == out.end())
            out.push_back(w.family);
    return out;
}

TEST(NativeConfigSchema, FamilyKeysChangeNoPlanOfAnotherFamily) {
    // The cases plan every route of a family the registry has; an f16
    // weight takes F16_PH where the registry has it
    // (native_problem_t::route).
    const nat::native_kernel_registry_t &registry
            = nat::native_kernel_registry();
    std::set<nat::native_route_t> planned;
    for (const case_t &c : cases())
        planned.insert(c.route);
    for (const nat::native_route_desc_t &r : nat::kNativeRoutes) {
        if (!registry.has(r.family)) continue;
        if (r.id == nat::native_route_t::f16
                && registry.has(nat::native_kernel_kind_t::f16_ph))
            continue;
        EXPECT_EQ(planned.count(r.id), 1u)
                << "no case plans route " << static_cast<int>(r.id)
                << " (family " << nat::native_family(r.family).name
                << "): list its weight in kWeights";
    }
    for (const key_table_t &t : kKeyTables)
        for (const std::string &plans : families()) {
            if (may_change(t.family, plans)) continue;
            EXPECT_EQ(changed(t, configs(t), plans, true), 0u)
                    << "cases of " << plans << " whose plan the keys of the "
                    << t.family << " table change";
        }
}

TEST(NativeConfigSchema, FamilyKeysChangePlansOfTheirFamily) {
    // Each key alone changes a plan of its family or of one that builds on
    // it, but those whose rule no case reaches: f16_wide_min_m is read by
    // the F16_PH plans only, which a registry without the F16_PH kernels
    // makes none of; cm_int8_l1_pct's rule needs a core that streams slower
    // than its share of the domain's link (native_plan_core_streams), which
    // the example caches do not model; cm_int4_min_m (and the GGML s4
    // formats' cm_q4_0_min_m and cm_q4_k_min_m) at either extreme
    // turns off a rule (int4_model_plan) whose M blocks the cost model
    // takes for no case of the grid.  int8_dq_fuse's extremes, the rule
    // (-1) and the shared mode (2), are the rule's plans: its other modes
    // change them.
    const bool f16_ph = nat::native_kernel_registry().has(
            nat::native_kernel_kind_t::f16_ph);
    const std::set<std::string> no_case = {"cm_int8_l1_pct", "cm_int4_min_m",
            "cm_q4_0_min_m", "cm_q4_k_min_m"};
    for (const key_table_t &t : kKeyTables)
        for (size_t i = 0; i < t.count; ++i) {
            const nat::native_config_key_t &k = t.keys[i].key;
            const std::string name = k.name;
            if (no_case.count(name) != 0
                    || (name == "f16_wide_min_m" && !f16_ph))
                continue;
            std::vector<std::string> cfgs;
            for (const std::string &x : extremes(k))
                cfgs.push_back(name + "=" + x);
            if (name == "int8_dq_fuse")
                for (const char *x : {"0", "1"})
                    cfgs.push_back(name + "=" + x);
            size_t count = 0;
            for (const std::string &plans : families())
                if (may_change(t.family, plans))
                    count += changed(t, cfgs, plans, false);
            EXPECT_GT(count, 0u) << name << " of the " << t.family
                                 << " table changes no plan of its family";
        }
}

} // namespace
