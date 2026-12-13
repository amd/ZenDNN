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
 *******************************************************************************/

#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/engine/profile.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>

#ifndef _WIN32
#include <pthread.h>
#include <unistd.h>
#else
#include <process.h>
#endif

#include "lowoha_operators/matmul/group_matmul/multi_expert/ntile_flat_parallel/formats/formats.hpp"

namespace zendnnl {
namespace lowoha {
namespace matmul {
namespace ntile_flat_parallel {
namespace detail {
namespace prof {
namespace {

constexpr const char *kEnv = "ZENDNNL_GRP_MATMUL_NTILE_FLAT_PARALLEL_PROFILE";
constexpr const char *kNames[kPhases] = {"quant", "quant_wait", "gather", "w13",
        "requant", "ready_wait", "w2", "claim", "tail", "reduce"};

/// A class's first calls are left out: they fault in its packs and scratch
/// and start the team's threads.
constexpr uint64_t kWarmupCalls = 3;

/// Into a file, the book is written again every kSnapshotCalls calls, so a
/// process that ends without its exit handlers (an engine process a signal
/// stops) leaves the profile of its calls so far.
constexpr uint64_t kSnapshotCalls = 1000;

/// A class's sums over its calls: per phase, the slowest thread's time and
/// the team's mean; and the experts with rows and the rows, which with the
/// shape give the weight bytes a call streams.
struct totals {
    uint64_t seen = 0;
    uint64_t calls = 0;
    double wall = 0, plan = 0;
    double active = 0, rows = 0;
    double max[kPhases] = {}, mean[kPhases] = {};
};

/// Calls of 1, 2-4, 5-8, ... tokens fall in one class.
std::string token_range(const int t) {
    if (t <= 1) return "1";
    int hi = 4;
    while (hi < t)
        hi *= 2;
    return std::to_string(hi == 4 ? 2 : hi / 2 + 1) + "-" + std::to_string(hi);
}

/// The class of a call of `p` that ran on `team` threads, with a weighted
/// reduce or without: `w2_cols` is W2's output columns, `none` when the call
/// runs W13 only.
std::string class_of(const planner::gmm_problem_t &p, const bool prompt,
        const int team, const bool reduces) {
    const int f = p.format;
    const char *fmt
            = f >= 0 && f < nr32::kFormatCount ? nr32::kFormats[f].name : "?";
    return std::string("api=")
            + (p.api == api_kind::grouped ? "grouped" : "routed")
            + " fmt=" + fmt + " phase=" + (prompt ? "prompt" : "decode")
            + " E=" + std::to_string(p.experts)
            + " topk=" + std::to_string(p.topk) + " h=" + std::to_string(p.k13)
            + " i=" + std::to_string(planner::intermediate(p))
            + " act=" + planner::act_name(p.ep) + " w2_cols="
            + (p.fused ? std::to_string(p.n2) : std::string("none"))
            + " weighted_reduce=" + (reduces ? "yes" : "no") + " threads="
            + std::to_string(team) + " tokens=" + token_range(p.tokens);
}

struct book {
    std::mutex m;
    std::map<std::string, totals> classes;
    uint64_t recorded = 0;
    bool warned = false;
};

book &the_book();

#ifndef _WIN32
/// The book's lock is held across a fork: the child finds the book as no
/// thread was changing it.
void lock_for_fork() {
    the_book().m.lock();
}

void unlock_after_fork() {
    the_book().m.unlock();
}

/// The child of a fork profiles its own calls: it starts an empty book, which
/// it writes to a file of its own pid.
void reset_after_fork() {
    book &b = the_book();
    b.classes.clear();
    b.recorded = 0;
    b.warned = false;
    b.m.unlock();
}
#endif

/// Never destroyed: an exit handler registered before the profile's can
/// still make calls after static objects are gone.
book &the_book() {
    static book *const b = [] {
        book *made = new book;
#ifndef _WIN32
        pthread_atfork(lock_for_fork, unlock_after_fork, reset_after_fork);
#endif
        return made;
    }();
    return *b;
}

/// The variable names a file (any value but "1", which prints to stderr).
bool to_file() {
    const char *v = std::getenv(kEnv);
    return v != nullptr && std::strcmp(v, "1") != 0;
}

/// Warns of `path` once per process.
void cannot_write(book &b, const std::string &path) {
    if (b.warned) return;
    std::fprintf(stderr,
            "[GRP_MATMUL.NTILE_FLAT_PARALLEL.PROFILE] cannot write %s: the "
            "profile file is left as it was\n",
            path.c_str());
    b.warned = true;
}

/// Prints `b`'s classes, one line each, to `out`.
void print_book(const book &b, FILE *out) {
    for (const auto &[key, t] : b.classes) {
        if (t.calls == 0) continue;
        const double n = static_cast<double>(t.calls);
        std::fprintf(out,
                "[GRP_MATMUL.NTILE_FLAT_PARALLEL.PROFILE] %s calls=%llu "
                "active=%.2f rows=%.2f wall_us=%.2f plan_us=%.2f",
                key.c_str(), static_cast<unsigned long long>(t.calls),
                t.active / n, t.rows / n, t.wall / n / 1e3, t.plan / n / 1e3);
        for (int i = 0; i < kPhases; ++i) {
            std::fprintf(out, " %s=%.2f/%.2f", kNames[i], t.max[i] / n / 1e3,
                    t.mean[i] / n / 1e3);
        }
        std::fprintf(out, "\n");
    }
}

/// Writes `b` to `path` through `<path>.tmp`, which replaces it only once
/// written whole, so a process killed mid-write, or a write that fails, keeps
/// the last whole profile: false, `path` left as it was, when it cannot.
bool write_file(book &b, const std::string &path) {
    const std::string tmp = path + ".tmp";
    FILE *f = std::fopen(tmp.c_str(), "w");
    if (f == nullptr) {
        cannot_write(b, tmp);
        return false;
    }
    print_book(b, f);
    const bool written = std::fflush(f) == 0 && std::ferror(f) == 0;
    if (std::fclose(f) != 0 || !written) {
        std::remove(tmp.c_str());
        cannot_write(b, tmp);
        return false;
    }
#ifdef _WIN32
    std::remove(path.c_str());
#endif
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        cannot_write(b, path);
        return false;
    }
    return true;
}

/// Writes `b`, whose lock the caller holds: to stderr with the variable at 1,
/// else to `<value>.<pid>.txt` (write_file), and to stderr at exit should the
/// file fail.
void write_book(book &b, const bool at_exit) {
    if (b.classes.empty()) return;
    if (!to_file()) {
        print_book(b, stderr);
        std::fflush(stderr);
        return;
    }
#ifndef _WIN32
    const long pid = static_cast<long>(getpid());
#else
    const long pid = static_cast<long>(_getpid());
#endif
    const std::string path = std::string(std::getenv(kEnv)) + "."
            + std::to_string(pid) + ".txt";
    if (!write_file(b, path) && at_exit) {
        print_book(b, stderr);
        std::fflush(stderr);
    }
}

void print_all() {
    book &b = the_book();
    std::lock_guard<std::mutex> lock(b.m);
    write_book(b, /*at_exit=*/true);
}

} // namespace

bool on() {
    static const bool s_on = [] {
        const char *v = std::getenv(kEnv);
        if (v == nullptr || *v == '\0' || std::strcmp(v, "0") == 0)
            return false;
        std::atexit(print_all);
        return true;
    }();
    return s_on;
}

uint64_t now_ns() {
    return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now().time_since_epoch())
                    .count());
}

bool write_profile(const std::string &path) {
    book &b = the_book();
    std::lock_guard<std::mutex> lock(b.m);
    return write_file(b, path);
}

void record(const planner::gmm_problem_t &p, const bool prompt,
        const thread_times *t, const int team, const uint64_t plan_ns,
        const uint64_t wall_ns) {
    if (team <= 0) return;
    // A call's work ends with its last thread's units or, with a reduce, its
    // last share of the reduce; a thread done earlier waits for that one at
    // the region's end.
    uint64_t units_done = 0, reduce_done = 0;
    for (int i = 0; i < team; ++i) {
        units_done = std::max(units_done, t[i].units_end);
        reduce_done = std::max(reduce_done, t[i].reduce_end);
    }
    double max[kPhases] = {}, sum[kPhases] = {};
    for (int i = 0; i < team; ++i) {
        uint64_t ns[kPhases] = {};
        std::copy(t[i].ns, t[i].ns + kPhases, ns);
        if (t[i].reduce_end > 0) {
            ns[tail] += reduce_done - t[i].reduce_end;
        } else if (t[i].units_end > 0) {
            ns[tail] += units_done - t[i].units_end;
        }
        for (int k = 0; k < kPhases; ++k) {
            max[k] = std::max(max[k], static_cast<double>(ns[k]));
            sum[k] += static_cast<double>(ns[k]);
        }
    }
    book &b = the_book();
    std::lock_guard<std::mutex> lock(b.m);
    totals &c = b.classes[class_of(p, prompt, team, reduce_done > 0)];
    if (++c.seen <= kWarmupCalls) return;
    c.calls += 1;
    c.wall += static_cast<double>(wall_ns);
    c.plan += static_cast<double>(plan_ns);
    c.active += p.active;
    c.rows += p.rows;
    for (int k = 0; k < kPhases; ++k) {
        c.max[k] += max[k];
        c.mean[k] += sum[k] / team;
    }
    static const bool s_to_file = to_file();
    if (s_to_file && ++b.recorded % kSnapshotCalls == 0)
        write_book(b, /*at_exit=*/false);
}

} // namespace prof
} // namespace detail
} // namespace ntile_flat_parallel
} // namespace matmul
} // namespace lowoha
} // namespace zendnnl
