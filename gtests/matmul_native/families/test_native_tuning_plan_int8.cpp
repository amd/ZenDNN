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

// The INT8 tile's helpers of the plan fields (int8_tile_plan.hpp of
// families/int8): the call widths, the rows per call and the K passes of
// a tile.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <memory>
#include <ostream>
#include <sstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "lowoha_operators/matmul/matmul_native/brgemm/families/int8/int8_tile_plan.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/int8/native_int8_ukernel.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_config.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_planner.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/planner/native_tuning_file.hpp"
#include "lowoha_operators/matmul/matmul_native/common/cost_model.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_hw.hpp"
#include "lowoha_operators/matmul/matmul_native/native_layout_policy.hpp"
#include "matmul_native/native_brgemm_test_utils.hpp"
#include "matmul_native/native_tuning_plan_test_utils.hpp"

namespace {

using namespace native_brgemm_test::tuning_plan;

/// Quads per K pass of an INT8 tile cw columns wide and rows tall, max_mr
/// rows per call, under budget bytes: all of K unless the tile takes more
/// than one row call and the B slab plus one call's A rows exceed the
/// budget; then the fewest equal passes that fit.
int pass_quads_by_definition(
        int k_quads, int cw, int rows, int max_mr, int64_t budget) {
    const int64_t quad_bytes = static_cast<int64_t>(4) * (cw + max_mr);
    if (rows <= max_mr || k_quads * quad_bytes <= budget) return k_quads;
    const int64_t per = std::max<int64_t>(1, budget / quad_bytes);
    const int64_t passes = (k_quads + per - 1) / per;
    return static_cast<int>((k_quads + passes - 1) / passes);
}

TEST(NativeTuningPlan, Int8TileHelpers) {
    report_t report;
    for (int l2_kib : {256, 512, 1000, 1024, 2048}) {
        nat::UarchParams uarch = nat::detect_uarch();
        uarch.l2_bytes = l2_kib * 1024;
        // Without the L1 pass rule the plan sets no pass of its own.
        const nat::native_problem_t p = make_problem(
                64, 256, 4096, nat::kNativeLayoutPackNr, 1, false, 0);
        const nat::native_plan_t q = nat::heuristic_plan(p, uarch, rules_off());
        ASSERT_EQ(q.int8.pass_quads, 0);
        EXPECT_EQ(q.int8.pass_budget, uarch.l2_bytes / 2);
        // A call is 32 columns wide when the mask allows it and 32 columns
        // are left, else 16.
        for (const uint8_t mask : {nat::kNativeInt8CwAll, nat::kNativeInt8Cw16,
                     nat::kNativeInt8Cw32}) {
            nat::native_plan_t m = q;
            m.int8.cw_mask = mask;
            for (int left = 16; left <= 256; left += 16) {
                const int cw = nat::native_int8_col_width(m, left);
                const int want
                        = (mask & nat::kNativeInt8Cw32) != 0 && left >= 32 ? 32
                                                                           : 16;
                report.check(cw == want, [&] {
                    return "mask " + std::to_string(mask) + ", "
                            + std::to_string(left)
                            + " columns left: call width " + std::to_string(cw);
                });
            }
        }
        // The rows per call of a per-channel call: int8_mr, at most the
        // kernel's rows at each width; of a per-group call, at most the
        // group kernel's.
        nat::native_problem_t pg = p;
        pg.int8_scheme = kPerGroup;
        const nat::native_plan_t g
                = nat::heuristic_plan(pg, uarch, rules_off());
        for (int nv : {1, 2}) {
            const int rows = nat::native_int8_call_rows(q, nv);
            const int want = std::min(12, nat::native_int8_ukernel_max_mr(nv));
            report.check(rows == want, [&] {
                return "nv " + std::to_string(nv) + ": rows per call "
                        + std::to_string(rows);
            });
            const int group_rows = nat::native_int8_call_rows(g, nv);
            const int group_want
                    = std::min(12, nat::native_int8_group_ukernel_max_mr(nv));
            report.check(group_rows == group_want, [&] {
                return "nv " + std::to_string(nv) + ": per-group rows per call "
                        + std::to_string(group_rows);
            });
        }
        // K quads up to the int32-exact bound of the INT8 layout.
        for (int k_quads : {1, 2, 3, 63, 64, 255, 256, 1000, 1024, 1025, 1724,
                     1725, 2048, 4096, 8192, 16449})
            for (int cw : {16, 32})
                for (int max_mr : {6, 12})
                    for (int rows = 1; rows <= 192;
                            rows += rows < 26 ? 1 : 11) {
                        const int got = nat::native_int8_pass_quads(
                                q, k_quads, cw, rows, max_mr);
                        const int want = pass_quads_by_definition(
                                k_quads, cw, rows, max_mr, q.int8.pass_budget);
                        report.check(got == want, [&] {
                            std::ostringstream os;
                            os << "K pass quads, L2 " << l2_kib
                               << " KiB k_quads " << k_quads << " cw " << cw
                               << " rows " << rows << " max_mr " << max_mr
                               << ": " << got << ", by definition " << want;
                            return os.str();
                        });
                    }
        // A pinned pass is kept, at most all of K.
        nat::native_plan_t pinned = q;
        for (int pin : {1, 7, 256, 1024, 20000}) {
            pinned.int8.pass_quads = pin;
            for (int k_quads : {1, 255, 1024, 16449}) {
                const int got = nat::native_int8_pass_quads(
                        pinned, k_quads, 32, 192, 12);
                report.check(got == std::min(pin, k_quads), [&] {
                    return "pinned " + std::to_string(pin) + " of "
                            + std::to_string(k_quads)
                            + " quads: " + std::to_string(got);
                });
            }
        }
    }
    report.finish();
}

} // namespace
