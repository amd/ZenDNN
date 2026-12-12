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

/// N-tile flat parallel's settings.  Their defaults follow group matmul's
/// machine view (grp_matmul_machine.hpp), and
/// `ZENDNNL_GRP_MATMUL_NTILE_FLAT_PARALLEL_CONFIG`, read once at the first
/// N-tile flat parallel call, overrides any of them: clauses
/// `[filters:]key=value,...` separated by `;`, as the native BRGEMM's config
/// takes them.  For each setting, the first clause whose filters hold and that
/// sets it applies.  Filters: `phase=decode|prompt`, `dtype=` a format's name
/// (its row's `name`, formats/: bf16, f16, s8 or s4 today) and
/// `api=routed|grouped`, and the shape filters of a call's problem
/// (planner/gmm_problem.hpp), each a value or a range `lo-hi`: `e` (experts),
/// `active` (experts with rows), `topk`, `h` (W13's K), `i` (the intermediate
/// size), `tokens`, `max_rows` (rows of the busiest expert) and `threads`,
/// and `act=none|silu|gelu|swiglu_oai`.  A weight's plans read the plan
/// settings, so those take neither a phase nor a shape filter, and the
/// process limits take no filter at all.  A bad clause is dropped with one
/// warning.

#ifndef ZENDNNL_GROUP_MATMUL_NTILE_FLAT_PARALLEL_CONFIG_HPP
#define ZENDNNL_GROUP_MATMUL_NTILE_FLAT_PARALLEL_CONFIG_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "lowoha_operators/matmul/group_matmul/common/grp_matmul_constants.hpp"
#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/planner/gmm_types.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace ntile_flat_parallel {

namespace planner {
struct gmm_problem_t;
} // namespace planner

/// What a call's unit queue reads.
struct call_knobs {
    /// Units per thread a decode call's queue aims for.
    int units = 2;
    /// Units per thread a prompt call cuts each projection into.
    int prompt_units = 6;
    /// Rows above which a call's units sweep L2-sized column chunks.
    int sweep_rows = kDecodeMaxM;
    unit_order order = unit_order::automatic;
    /// Whether a sweeping call's queue alternates its heaviest and lightest
    /// experts' units.
    bool heavy_light = true;
    /// Weight MiB per thread the call asks for from which a call that does
    /// not sweep shares its units: its threads left without units take
    /// chunks of the columns of the units still running.
    double share_mib = 4.0;
    /// The most chunks a shared unit's columns are cut into, of at least
    /// `share_min_steps` kernel calls each but the last; 1 shares none.
    int share_chunks = 4;
    /// Kernel calls a shared unit's chunk takes at least, but the last.
    int share_min_steps = 2;
    /// A group's cost in the queue's balance is its rows plus this many
    /// times its weight bytes per element (the weight streamed against the
    /// rows computed).
    double cost_wei_mult = 16.0;
    /// Source rows of `K` elements a sweeping unit's L2 chunk of columns
    /// leaves room for beside its weights.
    int chunk_rows = kDecodeMaxM;
};

/// The settings a clause gave: bit i for the i-th setting of the settings
/// table (`setting_docs`).
using setting_mask = uint32_t;

/// What a weight's plans read: fixed for a (weight type, API) once read.
struct plan_knobs {
    /// The share of L2 a kernel's weights may fill; 0 keeps the machine
    /// view's budget (80%).
    double l2_frac = 0.0;
    /// Source rows the L2 budget reserves beside the weights.
    int subtile_rows = 16;
    /// DA8W8's kernels that read sources already XOR-ed with 0x80.
    switch3 u8_src = switch3::automatic;
};

/// Process-wide limits.
struct limits_t {
    /// Rows a W13 unit copies at a time when it shares a run's gather.
    int gather_rows = 16;
    /// Pauses a unit spends waiting for another thread's rows before it
    /// starts yielding the core.
    int wait_spins = 4096;
    /// A calling thread's scratch above this many bytes is freed after a
    /// call.
    size_t scratch_keep_bytes = size_t {1} << 30;
    /// Grouped call sites kept before they are all dropped.
    size_t call_sites = 1024;
    /// Prepack-extras pool fingerprints kept before they are all dropped.
    size_t warmed_pools = 4096;
};

namespace nr32 {
struct format_desc;
} // namespace nr32

/// The settings a call of `phase` on format `f` through `api` reads when no
/// clause or tuning entry with a shape filter selects it.
const call_knobs &call_knobs_for(
        grp_matmul_phase phase, const nr32::format_desc &f, api_kind api);

/// A call's settings and where they came from.  Three layers: the built-in
/// values; the tuning file's first entry whose match holds for the call,
/// applied whole (`ZENDNNL_GRP_MATMUL_NTILE_FLAT_PARALLEL_TUNING_FILE`);
/// then, setting by setting, the config's first clause that holds and sets
/// it (`ZENDNNL_GRP_MATMUL_NTILE_FLAT_PARALLEL_CONFIG`).
struct call_settings {
    call_knobs k;
    /// The settings the tuning entry gave, and those a config clause gave
    /// (which replace the entry's).
    setting_mask from_file = 0;
    setting_mask from_env = 0;
    /// The tuning entry's id, or null.
    const char *file_entry = nullptr;
};

/// The settings the call `p` reads.  Without any shape filter in the config
/// or the tuning file this is the lookup above.
call_settings call_settings_for(const planner::gmm_problem_t &p);

/// `call_settings_for(p).k`; `set`, when given, receives the settings the
/// tuning file or a clause gave.
call_knobs call_knobs_for(
        const planner::gmm_problem_t &p, setting_mask *set = nullptr);

/// `key=value` for each call setting in `set`, with its value in `k`,
/// separated by ','; "-" for none (the plan line's `cfg=`).
std::string describe_call_settings(const call_knobs &k, setting_mask set);

/// One setting of the table, as the schema dump gives it.
struct setting_doc {
    const char *name;
    /// call, plan or limit.
    const char *scope;
    double lo;
    double hi;
    bool integer;
    /// '|'-separated names of a choice, else null.
    const char *choices;
    /// The built-in value, as the config takes it.
    const char *builtin;
    /// Whether a value changes output bits (no setting does today: they
    /// move work between threads and units, never an output's sums).
    bool changes_bits;
    const char *meaning;
};

/// Every setting, in table order.
const std::vector<setting_doc> &setting_docs();

/// The config's filters, as the schema dump gives them.
const std::vector<std::string> &config_filters();

/// The schema of N-tile flat parallel's tuning, as JSON: the settings with
/// their scopes, ranges and built-in values, the filters, the formats and
/// planner families, the tuning file's format and hardware fields, this
/// machine's values of them, and the plan line's fields.  The tuner reads it
/// (the gtest NTileFlatParallelSchema.SchemaDump prints it).
std::string schema_json();

/// The settings plans of format `f` for `api` read.
const plan_knobs &plan_knobs_for(const nr32::format_desc &f, api_kind api);

const limits_t &limits();

/// The L2 bytes plans of format `f` for `api` give their weights.
int64_t l2_budget_bytes(const nr32::format_desc &f, api_kind api);

/// Whether plans of format `f` for `api` run the u8-source kernels: never
/// for a format without them, which DA8W8's s8 alone has.
bool u8_src(const nr32::format_desc &f, api_kind api);

} // namespace ntile_flat_parallel

namespace test_api {

/// Test-only: reads `text` as N-tile flat parallel's config, with no tuning
/// file (nullptr: the environment's config and tuning file, as the first
/// N-tile flat parallel call reads them).  Plans made before keep their
/// settings, so flush N-tile flat parallel first.  Not safe while N-tile flat
/// parallel calls run.
void set_ntile_flat_parallel_config(const char *text);

/// Test-only: as `set_ntile_flat_parallel_config`, with config `text` and the
/// tuning file at `file`, each nullptr or "" for none.
void set_ntile_flat_parallel_tuning(const char *text, const char *file);

/// The warnings N-tile flat parallel's config last read gave, one per dropped
/// clause.
std::vector<std::string> ntile_flat_parallel_config_warnings();

} // namespace test_api

} // namespace matmul
} // namespace lowoha
} // namespace zendnnl

#endif // ZENDNNL_GROUP_MATMUL_NTILE_FLAT_PARALLEL_CONFIG_HPP
