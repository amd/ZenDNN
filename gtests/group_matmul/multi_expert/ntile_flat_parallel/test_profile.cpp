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

/**
 * @file test_profile.cpp
 * @brief Tests for N-tile flat parallel's phase profile.
 *
 * Synthetic thread times go through the profile as a call's would: the
 * classes they fall in, the calls a class leaves out as warm-up, the tail a
 * thread waits for the team and the shares of the reduce come out in the
 * file the profile writes, which a later write replaces whole and a failed
 * one leaves as it was.
 */

#include <gtest/gtest.h>

#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#include <sys/wait.h>
#endif

#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/engine/profile.hpp"

namespace {

namespace nfp = zendnnl::lowoha::matmul::ntile_flat_parallel;
namespace pl = nfp::planner;
namespace prof = nfp::detail::prof;

/// A routed decode call of `experts` experts, a shape no other test's calls
/// have, so that its classes are the test's own.
pl::gmm_problem_t problem(const int experts) {
    pl::gmm_problem_t p;
    p.ep = nfp::nr32::epilogue::silu_split;
    p.fused = true;
    p.experts = experts;
    p.k13 = 64;
    p.n13 = 128;
    p.k2 = 64;
    p.n2 = 96;
    p.threads = 2;
    p.tokens = 8;
    p.topk = 2;
    p.rows = 16;
    p.max_rows = 4;
    p.active = 6;
    return p;
}

/// The profile's lines in `path` of calls of `experts` experts.
std::vector<std::string> lines_of(const std::string &path, const int experts) {
    const std::string key = " E=" + std::to_string(experts) + " ";
    std::vector<std::string> out;
    std::ifstream in(path);
    for (std::string line; std::getline(in, line);)
        if (line.find(key) != std::string::npos) out.push_back(line);
    return out;
}

/// The line of `lines` that holds `key`, empty without one.
std::string line_with(
        const std::vector<std::string> &lines, const std::string &key) {
    for (const auto &line : lines)
        if (line.find(key) != std::string::npos) return line;
    return "";
}

} // namespace

TEST(NTileFlatParallelProfile, ClassesTailsAndWrites) {
    // The profile's classes last the process: each run of the test
    // (--gtest_repeat) takes a shape of its own.
    static int s_runs = 0;
    const int experts = 977 + s_runs++;
    const pl::gmm_problem_t p = problem(experts);
    // Two threads with a reduce: their units end at 100 and 300 ns, their
    // shares of the reduce at 1000 and 3000 ns; the first waited 200 ns at
    // the reduce's barrier.
    prof::thread_times two[2];
    two[0].ns[prof::w13] = 50;
    two[0].ns[prof::tail] = 200;
    two[0].ns[prof::reduce] = 400;
    two[0].units_end = 100;
    two[0].reduce_end = 1000;
    two[1].ns[prof::w13] = 250;
    two[1].ns[prof::reduce] = 2000;
    two[1].units_end = 300;
    two[1].reduce_end = 3000;
    // One thread, without a reduce.
    prof::thread_times one[1];
    one[0].ns[prof::w13] = 500;
    one[0].units_end = 600;
    for (int k = 0; k < 3 + 5; ++k) {
        prof::record(p, false, two, 2, 1000, 5000);
        prof::record(p, false, one, 1, 2000, 7000);
    }

    const std::string path = ::testing::TempDir() + "nfp_profile."
            + std::to_string(std::random_device {}()) + ".txt";
    ASSERT_TRUE(prof::write_profile(path));
    std::vector<std::string> lines = lines_of(path, experts);
    ASSERT_EQ(lines.size(), 2u);
    // A class leaves its first 3 calls out. The second thread is the last
    // done, so the first waits 2000 ns after its share of the reduce besides
    // the 200 ns before it.
    const std::string reduced
            = line_with(lines, " weighted_reduce=yes threads=2 ");
    EXPECT_NE(reduced.find(" act=silu w2_cols=96 "), std::string::npos)
            << reduced;
    EXPECT_NE(reduced.find(" tokens=5-8 calls=5 "), std::string::npos)
            << reduced;
    EXPECT_NE(reduced.find(" wall_us=5.00 plan_us=1.00 "), std::string::npos)
            << reduced;
    EXPECT_NE(reduced.find(" w13=0.25/0.15 "), std::string::npos) << reduced;
    EXPECT_NE(
            reduced.find(" tail=2.20/1.10 reduce=2.00/1.20"), std::string::npos)
            << reduced;
    // A thread alone waits for no one.
    const std::string alone
            = line_with(lines, " weighted_reduce=no threads=1 ");
    EXPECT_NE(alone.find(" calls=5 "), std::string::npos) << alone;
    EXPECT_NE(alone.find(" tail=0.00/0.00 reduce=0.00/0.00"), std::string::npos)
            << alone;

    // A later write replaces the file whole; one that cannot be made writes
    // nothing.
    prof::record(p, false, one, 1, 2000, 7000);
    ASSERT_TRUE(prof::write_profile(path));
    lines = lines_of(path, experts);
    EXPECT_NE(line_with(lines, " threads=1 ").find(" calls=6 "),
            std::string::npos);
    EXPECT_FALSE(std::ifstream(path + ".tmp").good());
    const std::string missing
            = ::testing::TempDir() + "nfp_no_such_dir/profile.txt";
    EXPECT_FALSE(prof::write_profile(missing));
    EXPECT_FALSE(std::ifstream(missing).good());
    std::remove(path.c_str());
}

#ifndef _WIN32
TEST(NTileFlatParallelProfile, AForkedChildProfilesItsOwnCalls) {
    static int s_runs = 0;
    const int experts = 1977 + s_runs++;
    const pl::gmm_problem_t p = problem(experts);
    prof::thread_times one[1];
    one[0].ns[prof::w13] = 500;
    one[0].units_end = 600;
    for (int k = 0; k < 3 + 5; ++k)
        prof::record(p, false, one, 1, 2000, 7000);

    const std::string path = ::testing::TempDir() + "nfp_profile_child."
            + std::to_string(std::random_device {}()) + ".txt";
    const pid_t child = fork();
    ASSERT_GE(child, 0);
    if (child == 0) {
        // The child's book starts empty: 3 warm-up calls, then 2.
        for (int k = 0; k < 3 + 2; ++k)
            prof::record(p, false, one, 1, 2000, 7000);
        _exit(prof::write_profile(path) ? 0 : 1);
    }
    int status = 0;
    ASSERT_EQ(waitpid(child, &status, 0), child);
    ASSERT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    const std::vector<std::string> lines = lines_of(path, experts);
    ASSERT_EQ(lines.size(), 1u);
    EXPECT_NE(lines[0].find(" calls=2 "), std::string::npos) << lines[0];
    std::remove(path.c_str());
}
#endif
