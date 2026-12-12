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

// Plans group matmul ALGO 4 (N-tile flat parallel) calls without running them,
// through the library's planner, config and tuning file, and prints each call's
// plan line and a hash of its unit queue.  One case per line on stdin, as
// key=value tokens separated by spaces:
//
//   fmt=<bf16|f16|s8|s4> act=<none|silu|gelu|swiglu_oai> E=<experts> H=<hidden>
//   I=<intermediate> topk=<k> threads=<t> rows=<r0:r1:...> (one count per expert)
//   [api=routed|grouped] [tokens=<T>, default sum(rows)/topk rounded up] [group=<K group size;
//   s4 default 128>] [l2_kib=<L2 KiB, default 1024>] [l3_cores=<cores per L3, default 8>]
//   [u8=0|1] [cfg=<ZENDNNL_GRP_MATMUL_NTILE_FLAT_PARALLEL_CONFIG text>]
//   [file=<tuning file>]
//
// Output per case: the plan line ([GRP_MATMUL.NTILE_FLAT_PARALLEL.PLAN] ...), then
// `UNITS n=<units> hash=<16 hex>` over the queue's units (run, runs, col, width) in
// order, or `UNSUPPORTED <why>` when this CPU has no kernel for the case (the tile
// plans come from the format's kernels).  Machine facts come from the case, not from
// this host: the L2 budget is l2_kib (256 KiB under 64) times l2_frac (auto: 0.8), and
// u8= stands for the machine's u8 source choice (a config's u8_src setting does not
// change it).  A file='s hardware block is matched against this host, as the library
// matches it.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/engine/scratch.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/formats/formats.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/ntile_flat_parallel_config.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/pack/nr32_pack.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/planner/gmm_planner.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/planner/gmm_problem.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/tile/nr32_tile.hpp"

namespace mm = zendnnl::lowoha::matmul;
namespace nfp = zendnnl::lowoha::matmul::ntile_flat_parallel;
namespace nr32 = zendnnl::lowoha::matmul::ntile_flat_parallel::nr32;
namespace pl = zendnnl::lowoha::matmul::ntile_flat_parallel::planner;

namespace {

std::map<std::string, std::string> tokens_of(const std::string &line) {
    std::map<std::string, std::string> kv;
    std::istringstream in(line);
    std::string tok;
    while (in >> tok) {
        const size_t eq = tok.find('=');
        if (eq != std::string::npos) kv[tok.substr(0, eq)] = tok.substr(eq + 1);
    }
    return kv;
}

int as_int(const std::map<std::string, std::string> &kv, const char *k,
        const int dflt) {
    const auto it = kv.find(k);
    return it == kv.end() ? dflt : std::stoi(it->second);
}

std::vector<int> rows_of(const std::string &s) {
    std::vector<int> rows;
    std::stringstream in(s);
    std::string part;
    while (std::getline(in, part, ':'))
        rows.push_back(std::stoi(part));
    return rows;
}

uint64_t fnv(uint64_t h, const int v) {
    for (int b = 0; b < 4; ++b) {
        h ^= static_cast<uint64_t>(
                (static_cast<uint32_t>(v) >> (8 * b)) & 0xff);
        h *= 0x100000001b3ULL;
    }
    return h;
}

/// One case; false (with `why`) when it cannot be planned here.
bool plan_case(const std::map<std::string, std::string> &kv,
        nfp::detail::scratch_t &S, std::string &why) {
    const std::string fmt = kv.count("fmt") ? kv.at("fmt") : "";
    int fi = -1;
    for (int i = 0; i < nr32::kFormatCount; ++i)
        if (fmt == nr32::kFormats[i].name) fi = i;
    if (fi < 0) {
        why = "unknown fmt '" + fmt + "'";
        return false;
    }
    const nr32::format_desc &f = nr32::kFormats[fi];
    const std::string act = kv.count("act") ? kv.at("act") : "silu";
    const nr32::epilogue ep = act == "silu" ? nr32::epilogue::silu_split
            : act == "gelu"                 ? nr32::epilogue::gelu_split
            : act == "swiglu_oai"           ? nr32::epilogue::swiglu_pairs
                                            : nr32::epilogue::plain;
    const nfp::api_kind api = kv.count("api") && kv.at("api") == "grouped"
            ? nfp::api_kind::grouped
            : nfp::api_kind::routed;
    const int E = as_int(kv, "E", 0), H = as_int(kv, "H", 0),
              I = as_int(kv, "I", 0), topk = as_int(kv, "topk", 1),
              threads = as_int(kv, "threads", 1);
    const std::vector<int> rows
            = rows_of(kv.count("rows") ? kv.at("rows") : std::string());
    if (E <= 0 || H <= 0 || I <= 0 || static_cast<int>(rows.size()) != E) {
        why = "E, H, I and one row count per expert are needed";
        return false;
    }
    int group = as_int(kv, "group", f.always_grouped ? 128 : 0);

    nr32::weight_desc w13, w2;
    w13.fmt = w2.fmt = &f;
    w13.K = H;
    w13.N = nr32::gated(ep) ? 2 * I : I;
    w13.ldb = H;
    w2.K = I;
    w2.N = H;
    w2.ldb = I;
    w13.group_size = w2.group_size = group;
    if (!nr32::packable(w13) || !nr32::packable(w2)) {
        why = "not packable (K a multiple of the group size?)";
        return false;
    }
    const nr32::pack_layout l13 = nr32::layout_of(w13);
    const nr32::pack_layout l2 = nr32::layout_of(w2);
    const nfp::plan_knobs &pk = nfp::plan_knobs_for(f, api);
    const int64_t l2_bytes
            = static_cast<int64_t>(as_int(kv, "l2_kib", 1024)) * 1024;
    const int64_t plan_bytes = l2_bytes < (64 << 10) ? (256 << 10) : l2_bytes;
    const int64_t budget = pk.l2_frac <= 0
            ? plan_bytes * 4 / 5
            : std::max<int64_t>(
                      static_cast<int64_t>(plan_bytes * pk.l2_frac), 1);
    const nr32::plan_budget b {budget, pk.subtile_rows};
    const bool u8 = as_int(kv, "u8", 0) != 0 && f.u8_src;
    nr32::tile_plan p13, p2;
    if (!nr32::make_plan(l13, ep, u8, p13, false, b)
            || !nr32::make_plan(l2, nr32::epilogue::plain, u8, p2, false, b)) {
        why = "no kernel on this CPU";
        return false;
    }

    pl::gmm_problem_t p;
    p.format = fi;
    p.api = api;
    p.ep = ep;
    p.fused = true;
    p.experts = E;
    p.k13 = H;
    p.n13 = w13.N;
    p.k2 = I;
    p.n2 = H;
    p.threads = threads;
    p.topk = topk;
    pl::set_rows(p, rows.data(), E);
    p.tokens = as_int(
            kv, "tokens", (p.rows + std::max(topk, 1) - 1) / std::max(topk, 1));
    const nfp::call_settings s = nfp::call_settings_for(p);
    pl::gmm_machine_t m;
    m.l3_cores = as_int(kv, "l3_cores", 8);
    const pl::gmm_call_plan_t cp = pl::plan_call(p, s, budget, m);
    S.offset.assign(static_cast<size_t>(E) + 1, 0);
    for (int e = 0; e < E; ++e)
        S.offset[e + 1] = S.offset[e] + rows[e];
    const nfp::planner::queue_t q
            = pl::plan_queue(S, rows.data(), E, p, cp, p13, H, &p2, I,
                    static_cast<size_t>(f.src_bytes()), f.elem_bits / 8.0f);
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int u = 0; u < q.n_units; ++u) {
        h = fnv(h, S.queue[u].run);
        h = fnv(h, S.queue[u].runs);
        h = fnv(h, S.queue[u].col);
        h = fnv(h, S.queue[u].width);
    }
    std::printf("%s\nUNITS n=%d hash=%016llx\n",
            pl::plan_line(p, cp, q, s.k).c_str(), q.n_units,
            static_cast<unsigned long long>(h));
    return true;
}

} // namespace

int main() {
    nfp::detail::scratch_t S;
    std::string line, cfg = "\x01", file = "\x01";
    while (std::getline(std::cin, line)) {
        if (line.empty() || line[0] == '#') continue;
        const std::map<std::string, std::string> kv = tokens_of(line);
        const std::string c = kv.count("cfg") ? kv.at("cfg") : "";
        const std::string fl = kv.count("file") ? kv.at("file") : "";
        if (c != cfg || fl != file) {
            cfg = c;
            file = fl;
            mm::test_api::set_ntile_flat_parallel_tuning(
                    cfg.empty() ? nullptr : cfg.c_str(),
                    file.empty() ? nullptr : file.c_str());
            for (const std::string &w :
                    mm::test_api::ntile_flat_parallel_config_warnings())
                std::printf("WARNING %s\n", w.c_str());
        }
        std::string why;
        try {
            if (!plan_case(kv, S, why))
                std::printf("UNSUPPORTED %s\n", why.c_str());
        } catch (const std::exception &e) {
            std::printf("UNSUPPORTED %s\n", e.what());
        }
        std::fflush(stdout);
    }
    return 0;
}
