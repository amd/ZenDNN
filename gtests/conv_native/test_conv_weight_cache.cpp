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

// The native convolution's weight cache modes: a constant filter packed for
// each call (0), kept out of place (1), or rewritten in place in its own
// buffer (2), and the corner cases of an image in place: calls of every
// mode and capacity reading it, a buffer reloaded, damaged, read inside,
// reused or copied, read by calls of other dims, of a smaller buffer, of no
// packed layout or of the native layout, its header's origin changed, the
// other algorithms on it and the raw filter they keep (bounded), prepacks
// of it, a cached filter it overlaps, concurrent calls, a rewrite among raw
// reads, read-only buffers and raw filters that start with the magic's
// bytes; and oneDNN's runs: two threads running one convolution at once,
// one thread's runs of several shapes, and a run from an exit handler.

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <future>
#include <set>
#include <thread>
#include <vector>

#include "conv_test_utils.hpp"
#include "lowoha_operators/conv/conv_native/common/conv_native_format.hpp"
#include "lowoha_operators/conv/conv_native/common/conv_native_inplace.hpp"
#include "lowoha_operators/conv/conv_native/native_conv.hpp"
#include "lowoha_operators/conv/lowoha_conv.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_hw.hpp"

#if !defined(_WIN32)
#include <unistd.h>
#include <sys/mman.h>
#endif

using namespace conv_test;
using zendnnl::error_handling::status_t;
namespace nat = zendnnl::lowoha::conv::native;
namespace lc = zendnnl::lowoha::conv;

namespace {

bool native_isa(const conv_case &c) {
    const auto &hw = zendnnl::lowoha::matmul::native::native_hw();
    return hw.base_isa
            && (c.int8() ? hw.uarch.avx512vnni : hw.uarch.avx512bf16);
}

/// The call of c over d, its filter at filter in a buffer of capacity bytes
/// (0: the filter's own), at weight cache type wct, on algo. A call on the
/// native algorithm that succeeds must be one the native convolution ran.
status_t run_at(const conv_case &c, conv_data &d, const void *filter,
        size_t capacity, int32_t wct, bool weights_const = true,
        conv_algo_t algo = conv_algo_t::native_direct) {
    reset_output(c, d);
    conv_params p = make_params(c, d, algo);
    p.weight_cache_type = wct;
    p.wei_buffer_capacity_bytes = capacity;
    const uint64_t runs = nat::native_conv_runs();
    const status_t s = lc::conv_direct(d.input.data(), filter,
            c.bias_dt == data_type_t::none ? nullptr : d.bias.data(),
            d.output.data(), weights_const, p);
    if (algo == conv_algo_t::native_direct && s == status_t::success) {
        EXPECT_EQ(nat::native_conv_runs(), runs + 1)
                << "the native convolution handed the call on";
    }
    return s;
}

#if ZENDNNL_DEPENDS_ONEDNN
/// The calling thread's oneDNN convolution counters (each thread's own):
/// calls oneDNN ran, and calls it refused, which the reference ran.
struct onednn_counts_t {
    uint64_t runs = lc::conv_onednn_runs();
    uint64_t refusals = lc::conv_onednn_refusals();
};
#endif

/// The packed filter's bytes for c (conv_native_packed_bytes).
size_t packed_bytes(const conv_case &c, conv_data &d) {
    const conv_params p = make_params(c, d, conv_algo_t::native_direct);
    return lc::conv_native_packed_bytes(p);
}

/// A 64-byte aligned buffer of bytes bytes (at least the filter's), the raw
/// filter of d at its start, the rest 0xcd.
bytes_t padded(const conv_data &d, size_t bytes) {
    bytes_t b(std::max(bytes, d.filter.size()), 0xcd);
    std::memcpy(b.data(), d.filter.data(), d.filter.size());
    return b;
}

bool holds_magic(const void *p) {
    uint32_t m;
    std::memcpy(&m, p, sizeof(m));
    return m == nat::kConvPackMagic;
}

/// The output of c over d's raw filter, packed for the call.
bytes_t reference_output(const conv_case &c, conv_data &d) {
    EXPECT_EQ(run_at(c, d, d.filter.data(), 0, 0, false), status_t::success);
    return d.output;
}

/// INT8 and BF16 cases of each filter layout and of a 1x1 filter, and
/// ResNet50's stem.
std::vector<conv_case> cases() {
    std::vector<conv_case> out;
    for (const conv_weight_layout_t layout : {conv_weight_layout_t::oihw,
                 conv_weight_layout_t::ohwi, conv_weight_layout_t::hwio}) {
        conv_case c;
        c.layout = layout;
        c.seed = 11 + static_cast<uint32_t>(layout);
        out.push_back(c);
        conv_case b = c;
        b.src = data_type_t::bf16;
        b.dst = data_type_t::bf16;
        b.seed += 50;
        out.push_back(b);
    }
    conv_case one;
    one.kh = one.kw = 1;
    one.pt = one.pl = one.pb = one.pr = 0;
    one.ic = 64;
    one.oc = 96;
    one.fusion = fusion_t::sum_relu;
    one.seed = 31;
    out.push_back(one);
    conv_case stem;
    stem.kh = stem.kw = 7;
    stem.sh = stem.sw = 2;
    stem.pt = stem.pl = stem.pb = stem.pr = 3;
    stem.ic = 3;
    stem.oc = 64;
    stem.ih = stem.iw = 20;
    stem.seed = 37;
    out.push_back(stem);
    return out;
}

/// n bytes at src copied into store, 8 bytes past a 64-byte boundary, where
/// no rewrite writes an image: no record of an earlier test's image, whose
/// address the allocator reused, is there.
const uint8_t *off_record(bytes_t &store, const uint8_t *src, size_t n) {
    store.assign(n + 8, 0);
    std::memcpy(store.data() + 8, src, n);
    return store.data() + 8;
}

/// An INT8 1x1 case of ic input and oc output channels.
conv_case one_by_one(int64_t ic, int64_t oc, uint32_t seed) {
    conv_case c;
    c.kh = c.kw = 1;
    c.pt = c.pl = c.pb = c.pr = 0;
    c.ic = ic;
    c.oc = oc;
    c.seed = seed;
    return c;
}

/// Whether the native convolution takes c's calls.
bool native_takes(const conv_case &c, conv_data &d) {
    const std::string line = lc::conv_native_plan_line(
            make_params(c, d, conv_algo_t::native_direct));
    return line.find("declined") == std::string::npos;
}

} // namespace

// Mode 2 rewrites a filter whose buffer holds its packed layout, once; the
// image then serves every call on the buffer, of every mode, whether or not
// the call states the buffer's bytes, with the bits of the raw filter's.
TEST(ConvWeightCache, InPlaceRewritesTheBufferOnceAndServesEveryMode) {
    for (const conv_case &c : cases()) {
        SCOPED_TRACE(c.name());
        if (!native_isa(c)) continue;
        conv_data d = make_data(c);
        const bytes_t want = reference_output(c, d);
        const size_t packed = packed_bytes(c, d);
        ASSERT_GT(packed, d.filter.size());
        bytes_t buf = padded(d, packed);
        const uint64_t rewrites = nat::conv_inplace_rewrites();
        ASSERT_EQ(run_at(c, d, buf.data(), buf.size(), 2), status_t::success);
        EXPECT_EQ(d.output, want);
        EXPECT_TRUE(holds_magic(buf.data()));
        EXPECT_EQ(nat::conv_inplace_rewrites(), rewrites + 1);
        for (const int32_t wct : {2, 1, 0}) {
            for (const size_t capacity : {buf.size(), size_t {0}}) {
                SCOPED_TRACE(wct);
                SCOPED_TRACE(capacity);
                ASSERT_EQ(run_at(c, d, buf.data(), capacity, wct),
                        status_t::success);
                EXPECT_EQ(d.output, want);
                ASSERT_EQ(run_at(c, d, buf.data(), capacity, wct, false),
                        status_t::success);
                EXPECT_EQ(d.output, want);
            }
        }
        EXPECT_EQ(nat::conv_inplace_rewrites(), rewrites + 1);
    }
}

// Nothing is written over a buffer that does not hold the layout, at a mode
// below 2, for a filter that is not constant, or at an unaligned address:
// those calls pack out of place, with the same bits.
TEST(ConvWeightCache, NoRewriteWithoutTheBytesTheModeOrAConstantFilter) {
    conv_case c;
    c.seed = 41;
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    conv_data d = make_data(c);
    const bytes_t want = reference_output(c, d);
    const size_t packed = packed_bytes(c, d);
    struct setting_t {
        size_t capacity;
        int32_t wct;
        bool weights_const;
    };
    for (const setting_t s : {setting_t {0, 2, true},
                 setting_t {packed - 1, 2, true}, setting_t {packed, 1, true},
                 setting_t {packed, 0, true}, setting_t {packed, 2, false},
                 setting_t {packed, -1, true}}) {
        SCOPED_TRACE(s.capacity);
        SCOPED_TRACE(s.wct);
        bytes_t buf = padded(d, packed);
        const bytes_t before = buf;
        ASSERT_EQ(run_at(c, d, buf.data(), s.capacity, s.wct, s.weights_const),
                status_t::success);
        EXPECT_EQ(d.output, want);
        EXPECT_EQ(buf, before);
    }
    // An unaligned buffer.
    bytes_t big(packed + 64 + 16, 0xcd);
    uint8_t *at = big.data() + 16;
    std::memcpy(at, d.filter.data(), d.filter.size());
    const bytes_t before = big;
    ASSERT_EQ(run_at(c, d, at, packed, 2), status_t::success);
    EXPECT_EQ(d.output, want);
    EXPECT_EQ(big, before);
}

// ZENDNNL_CONV_WEIGHT_CACHE caps every call's mode: 1, true or 0 keep the
// buffer as it is, 2 or an unrecognized value (the default) rewrite it, and
// the global cache switch keeps it as well.
TEST(ConvWeightCache, TheEnvironmentCapsTheMode) {
    conv_case c;
    c.seed = 43;
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    testing::FLAGS_gtest_death_test_style = "threadsafe";
    struct setting_t {
        const char *name, *value;
        bool rewritten;
    };
    for (const setting_t s :
            {setting_t {"ZENDNNL_CONV_WEIGHT_CACHE", "1", false},
                    setting_t {"ZENDNNL_CONV_WEIGHT_CACHE", "true", false},
                    setting_t {"ZENDNNL_CONV_WEIGHT_CACHE", "0", false},
                    setting_t {"ZENDNNL_CONV_WEIGHT_CACHE", "2", true},
                    setting_t {"ZENDNNL_CONV_WEIGHT_CACHE", "seven", true},
                    setting_t {"ZENDNNL_CACHE_OFF", "1", false}}) {
        SCOPED_TRACE(s.name);
        SCOPED_TRACE(s.value);
        env_scope_t env(s.name, s.value);
        EXPECT_EXIT(
                {
                    conv_data d = make_data(c);
                    bool ok = run_at(c, d, d.filter.data(), 0, 0, false)
                            == status_t::success;
                    const bytes_t want = d.output;
                    bytes_t buf = padded(d, packed_bytes(c, d));
                    const bytes_t before = buf;
                    ok = ok
                            && run_at(c, d, buf.data(), buf.size(), 2)
                                    == status_t::success;
                    ok = ok && d.output == want
                            && (buf != before) == s.rewritten;
                    std::exit(ok ? 0 : 1);
                },
                ::testing::ExitedWithCode(0), "");
    }
}

// A buffer given its raw filter again, the same or new weights, is packed
// again: the calls read the weights it holds.
TEST(ConvWeightCache, AReloadedBufferIsPackedAgain) {
    conv_case c;
    c.seed = 47;
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    conv_data d = make_data(c);
    const bytes_t want = reference_output(c, d);
    bytes_t buf = padded(d, packed_bytes(c, d));
    ASSERT_EQ(run_at(c, d, buf.data(), buf.size(), 2), status_t::success);
    const uint64_t rewrites = nat::conv_inplace_rewrites();
    // The same weights.
    std::memcpy(buf.data(), d.filter.data(), d.filter.size());
    ASSERT_EQ(run_at(c, d, buf.data(), buf.size(), 2), status_t::success);
    EXPECT_EQ(d.output, want);
    EXPECT_EQ(nat::conv_inplace_rewrites(), rewrites + 1);
    // New weights, at a mode that does not rewrite.
    conv_case c2 = c;
    c2.seed = 48;
    conv_data d2 = make_data(c2);
    const bytes_t want2 = reference_output(c2, d2);
    std::memcpy(buf.data(), d2.filter.data(), d2.filter.size());
    ASSERT_EQ(run_at(c2, d2, buf.data(), buf.size(), 1), status_t::success);
    EXPECT_EQ(d2.output, want2);
    ASSERT_EQ(run_at(c2, d2, buf.data(), buf.size(), 2), status_t::success);
    EXPECT_EQ(d2.output, want2);
}

// An image whose checked lines were overwritten is read by no call.
TEST(ConvWeightCache, ADamagedImageFailsItsCalls) {
    conv_case c;
    c.seed = 53;
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    conv_data d = make_data(c);
    bytes_t buf = padded(d, packed_bytes(c, d));
    ASSERT_EQ(run_at(c, d, buf.data(), buf.size(), 2), status_t::success);
    const size_t image = packed_bytes(c, d);
    for (const size_t at : {size_t {nat::kConvPackHeaderBytes}, image - 1}) {
        SCOPED_TRACE(at);
        bytes_t damaged = buf;
        damaged[at] = static_cast<uint8_t>(damaged[at] ^ 0x5a);
        for (const int32_t wct : {2, 1, 0}) {
            EXPECT_EQ(run_at(c, d, damaged.data(), damaged.size(), wct),
                    status_t::failure);
            EXPECT_EQ(run_at(c, d, damaged.data(), damaged.size(), wct, true,
                              conv_algo_t::reference),
                    status_t::failure);
        }
    }
}

// A raw filter that starts inside an image, or runs into one, is not read:
// its bytes are the image's.
TEST(ConvWeightCache, AFilterInsideAnImageIsNotRead) {
    conv_case c;
    c.seed = 59;
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    conv_data d = make_data(c);
    const size_t packed = packed_bytes(c, d);
    // The image at byte 1024 of a buffer, room on both sides.
    bytes_t big(1024 + packed + 4096, 0xcd);
    uint8_t *image = big.data() + 1024;
    std::memcpy(image, d.filter.data(), d.filter.size());
    ASSERT_EQ(run_at(c, d, image, packed, 2), status_t::success);
    ASSERT_TRUE(holds_magic(image));
    // A 1x1 filter of 512 bytes inside it, and one from below into it.
    conv_case pointwise;
    pointwise.kh = pointwise.kw = 1;
    pointwise.pt = pointwise.pl = pointwise.pb = pointwise.pr = 0;
    pointwise.ic = 16;
    pointwise.oc = 64;
    pointwise.seed = 60;
    conv_data ds = make_data(pointwise);
    for (uint8_t *at : {image + 256, image - 512}) {
        for (const int32_t wct : {1, 0}) {
            EXPECT_EQ(run_at(pointwise, ds, at, 0, wct), status_t::failure);
        }
        EXPECT_EQ(run_at(pointwise, ds, at, 0, 1, true, conv_algo_t::reference),
                status_t::failure);
    }
}

// A record whose image the buffer no longer holds (written over, or its
// memory reused) is forgotten: a raw filter there is read as such.
TEST(ConvWeightCache, AStaleRecordIsForgotten) {
    conv_case c;
    c.seed = 61;
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    conv_data d = make_data(c);
    bytes_t buf = padded(d, packed_bytes(c, d));
    ASSERT_EQ(run_at(c, d, buf.data(), buf.size(), 2), status_t::success);
    conv_case pointwise;
    pointwise.kh = pointwise.kw = 1;
    pointwise.pt = pointwise.pl = pointwise.pb = pointwise.pr = 0;
    pointwise.ic = 16;
    pointwise.oc = 64;
    pointwise.seed = 62;
    conv_data ds = make_data(pointwise);
    const bytes_t want = reference_output(pointwise, ds);
    std::fill(buf.begin(), buf.end(), uint8_t {0x3c});
    uint8_t *at = buf.data() + 256;
    std::memcpy(at, ds.filter.data(), ds.filter.size());
    ASSERT_EQ(run_at(pointwise, ds, at, 0, 1), status_t::success);
    EXPECT_EQ(ds.output, want);
}

// The other algorithms read the raw filter rebuilt out of an image, the
// image staying as it is.
TEST(ConvWeightCache, OtherAlgorithmsReadTheRebuiltFilter) {
#if ZENDNNL_DEPENDS_ONEDNN
    int onednn_ran = 0;
#endif
    for (const conv_case &c : cases()) {
        SCOPED_TRACE(c.name());
        if (!native_isa(c)) continue;
        conv_data d = make_data(c);
        bytes_t buf = padded(d, packed_bytes(c, d));
        ASSERT_EQ(run_at(c, d, buf.data(), buf.size(), 2), status_t::success);
        const bytes_t image = buf;
        for (const conv_algo_t algo :
                {conv_algo_t::reference, conv_algo_t::onednn}) {
#if !ZENDNNL_DEPENDS_ONEDNN
            if (algo == conv_algo_t::onednn) continue;
#endif
            SCOPED_TRACE(static_cast<int>(algo));
            for (const int32_t wct : {2, 1}) {
#if ZENDNNL_DEPENDS_ONEDNN
                const onednn_counts_t before {};
#endif
                ASSERT_EQ(run_at(c, d, buf.data(), buf.size(), wct, true, algo),
                        status_t::success);
                EXPECT_EQ(check_output(c, d), "");
#if ZENDNNL_DEPENDS_ONEDNN
                const onednn_counts_t after {};
                if (algo == conv_algo_t::onednn
                        && after.refusals == before.refusals) {
                    EXPECT_EQ(after.runs, before.runs + 1);
                    ++onednn_ran;
                }
#endif
            }
            EXPECT_EQ(buf, image);
        }
    }
#if ZENDNNL_DEPENDS_ONEDNN
    if (onednn_ran == 0) GTEST_SKIP() << "oneDNN ran none of the calls";
#endif
}

// Calls on the same raw filter at once rewrite it once, each with the bits
// of the raw filter's; calls reading a raw filter while another rewrites
// it read its raw bytes or its image, never a mix.
TEST(ConvWeightCache, ConcurrentCallsRewriteOnceAndReadWhole) {
    conv_case c;
    c.seed = 67;
    c.threads = 1;
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    conv_data d = make_data(c);
    const bytes_t want = reference_output(c, d);
    constexpr int kThreads = 8;
    for (int round = 0; round < 8; ++round) {
        SCOPED_TRACE(round);
        bytes_t buf = padded(d, packed_bytes(c, d));
        const uint64_t rewrites = nat::conv_inplace_rewrites();
        std::vector<conv_data> outs(kThreads, d);
        std::atomic<int> ready {0}, bad {0};
        std::vector<std::thread> threads;
        for (int t = 0; t < kThreads; ++t) {
            threads.emplace_back([&, t] {
                ready.fetch_add(1);
                while (ready.load() < kThreads) {}
                // Half rewrite at mode 2; the rest read the raw bytes on the
                // reference algorithm or out of place.
                const int32_t wct = t % 2 == 0 ? 2 : 1;
                const conv_algo_t algo = t % 4 == 1
                        ? conv_algo_t::reference
                        : conv_algo_t::native_direct;
                if (run_at(c, outs[t], buf.data(), buf.size(), wct, true, algo)
                        != status_t::success)
                    bad.fetch_add(1);
                else if (algo == conv_algo_t::native_direct
                                ? outs[t].output != want
                                : !check_output(c, outs[t]).empty())
                    bad.fetch_add(1);
            });
        }
        for (std::thread &th : threads)
            th.join();
        EXPECT_EQ(bad.load(), 0);
        EXPECT_EQ(nat::conv_inplace_rewrites(), rewrites + 1);
        EXPECT_TRUE(holds_magic(buf.data()));
    }
}

// A clear of the caches leaves an image, which serves its calls as before.
TEST(ConvWeightCache, AClearKeepsTheImage) {
    conv_case c;
    c.seed = 71;
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    conv_data d = make_data(c);
    const bytes_t want = reference_output(c, d);
    bytes_t buf = padded(d, packed_bytes(c, d));
    ASSERT_EQ(run_at(c, d, buf.data(), buf.size(), 2), status_t::success);
    const uint64_t rewrites = nat::conv_inplace_rewrites();
    lc::clear_conv_native_weight_caches();
    for (const size_t capacity : {buf.size(), size_t {0}}) {
        ASSERT_EQ(run_at(c, d, buf.data(), capacity, 1), status_t::success);
        EXPECT_EQ(d.output, want);
    }
    EXPECT_EQ(nat::conv_inplace_rewrites(), rewrites);
}

// A filter conv_native_prepack packed, passed in a raw layout, is read as
// the packed filter it is, and not written; a call that states no capacity,
// which cannot read it past the raw filter's bytes, fails.
TEST(ConvWeightCache, APrepackedFilterInARawLayoutIsReadAsPacked) {
    conv_case c;
    c.seed = 73;
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    conv_data d = make_data(c);
    const bytes_t want = reference_output(c, d);
    conv_params p = make_params(c, d, conv_algo_t::native_direct);
    bytes_t packed(lc::conv_native_packed_bytes(p));
    ASSERT_EQ(lc::conv_native_prepack(d.filter.data(), packed.data(), p),
            status_t::success);
    const bytes_t before = packed;
    for (const int32_t wct : {2, 1, 0}) {
        SCOPED_TRACE(wct);
        ASSERT_EQ(run_at(c, d, packed.data(), packed.size(), wct),
                status_t::success);
        EXPECT_EQ(d.output, want);
        EXPECT_EQ(run_at(c, d, packed.data(), 0, wct), status_t::failure);
        EXPECT_EQ(run_at(c, d, packed.data(), 0, wct, true,
                          conv_algo_t::reference),
                status_t::failure);
    }
    EXPECT_EQ(packed, before);
}

// An image copied where no rewrite wrote one (a clone, saved weights
// reloaded) is a packed filter that a call stating no capacity cannot read
// past its raw bytes: the call fails, on the native and the reference
// algorithm, also for a filter of 64 bytes, which holds just the header.
TEST(ConvWeightCache, AnImageCopiedElsewhereFailsACallOfNoCapacity) {
    conv_case wide;
    wide.seed = 127;
    const conv_case narrow = one_by_one(8, 8, 128);
    for (const bool is_narrow : {false, true}) {
        const conv_case &c = is_narrow ? narrow : wide;
        SCOPED_TRACE(c.name());
        if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
        conv_data d = make_data(c);
        if (!native_takes(c, d))
            GTEST_SKIP() << "the native convolution declines";
        if (is_narrow) {
            ASSERT_EQ(d.filter.size(), size_t(nat::kConvPackHeaderBytes));
        }
        bytes_t buf = padded(d, packed_bytes(c, d));
        ASSERT_EQ(run_at(c, d, buf.data(), buf.size(), 2), status_t::success);
        ASSERT_TRUE(holds_magic(buf.data()));
        bytes_t store;
        const uint8_t *copy = off_record(store, buf.data(), buf.size());
        for (const int32_t wct : {2, 1, 0}) {
            SCOPED_TRACE(wct);
            EXPECT_EQ(run_at(c, d, copy, 0, wct), status_t::failure);
            EXPECT_EQ(run_at(c, d, copy, 0, wct, true, conv_algo_t::reference),
                    status_t::failure);
        }
    }
}

// A filter cached out of place, then rewritten in place, reads its image.
TEST(ConvWeightCache, AFilterCachedOutOfPlaceIsRewrittenLater) {
    conv_case c;
    c.seed = 79;
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    conv_data d = make_data(c);
    const bytes_t want = reference_output(c, d);
    bytes_t buf = padded(d, packed_bytes(c, d));
    ASSERT_EQ(run_at(c, d, buf.data(), buf.size(), 1), status_t::success);
    EXPECT_FALSE(holds_magic(buf.data()));
    ASSERT_EQ(run_at(c, d, buf.data(), buf.size(), 2), status_t::success);
    EXPECT_TRUE(holds_magic(buf.data()));
    for (const int32_t wct : {1, 2}) {
        ASSERT_EQ(run_at(c, d, buf.data(), buf.size(), wct), status_t::success);
        EXPECT_EQ(d.output, want);
    }
}

// A record of an image that a call's buffer shows only past its raw filter,
// in the capacity it states, is forgotten: those bytes are the call's, and
// its filter is packed in place over them.
TEST(ConvWeightCache, AnImageSeenOnlyInTheCapacityIsForgotten) {
    conv_case c;
    c.seed = 89;
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    conv_data d = make_data(c);
    const size_t packed = packed_bytes(c, d);
    conv_case pointwise;
    pointwise.kh = pointwise.kw = 1;
    pointwise.pt = pointwise.pl = pointwise.pb = pointwise.pr = 0;
    pointwise.ic = 16;
    pointwise.oc = 64;
    pointwise.seed = 90;
    conv_data dp = make_data(pointwise);
    const size_t pointwise_packed = packed_bytes(pointwise, dp);
    // The image right past the pointwise raw filter, which its capacity
    // runs into.
    const size_t below = (dp.filter.size() + 63) / 64 * 64;
    ASSERT_GT(pointwise_packed, below);
    bytes_t big(below + packed + 4096, 0xcd);
    uint8_t *image = big.data() + below;
    std::memcpy(image, d.filter.data(), d.filter.size());
    ASSERT_EQ(run_at(c, d, image, packed, 2), status_t::success);
    ASSERT_TRUE(holds_magic(image));
    std::memcpy(big.data(), dp.filter.data(), dp.filter.size());
    const bytes_t want = reference_output(pointwise, dp);
    const uint64_t rewrites = nat::conv_inplace_rewrites();
    ASSERT_EQ(run_at(pointwise, dp, big.data(), pointwise_packed, 2),
            status_t::success);
    EXPECT_EQ(dp.output, want);
    EXPECT_TRUE(holds_magic(big.data()));
    EXPECT_EQ(nat::conv_inplace_rewrites(), rewrites + 1);
}

// A call that states a buffer smaller than an image checks the image as a
// call that states its capacity does: one whose last line changed, or, of a
// small filter, a byte the raw filter's bytes cover, fails both.
TEST(ConvWeightCache, ASmallerBufferFindsADamagedImage) {
    conv_case wide;
    wide.seed = 91;
    // A 1x1 filter of 4 input channels: an image of 576 bytes over 256 raw
    // ones, the first line after the header among them.
    conv_case narrow;
    narrow.kh = narrow.kw = 1;
    narrow.pt = narrow.pl = narrow.pb = narrow.pr = 0;
    narrow.ic = 4;
    narrow.oc = 64;
    narrow.seed = 92;
    for (const bool is_narrow : {false, true}) {
        const conv_case &c = is_narrow ? narrow : wide;
        SCOPED_TRACE(c.name());
        if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
        conv_data d = make_data(c);
        const size_t image = packed_bytes(c, d);
        bytes_t buf = padded(d, image);
        ASSERT_EQ(run_at(c, d, buf.data(), buf.size(), 2), status_t::success);
        for (const size_t capacity : {size_t {0}, buf.size()})
            ASSERT_EQ(run_at(c, d, buf.data(), capacity, 1), status_t::success);
        const size_t at = is_narrow ? nat::kConvPackHeaderBytes : image - 1;
        ASSERT_TRUE(!is_narrow || at < d.filter.size());
        buf[at] = static_cast<uint8_t>(buf[at] ^ 0x5a);
        for (const size_t capacity : {size_t {0}, buf.size()}) {
            SCOPED_TRACE(capacity);
            EXPECT_EQ(run_at(c, d, buf.data(), capacity, 1), status_t::failure);
            EXPECT_EQ(run_at(c, d, buf.data(), capacity, 1, true,
                              conv_algo_t::reference),
                    status_t::failure);
        }
    }
}

// An image whose header changed (its version or dims), so that it names no
// packed filter of the call, fails every call on its buffer, at every
// capacity. A copy of it elsewhere, where no rewrite wrote an image, is read
// as the raw filter its bytes are, as any raw filter that starts with the
// magic's bytes.
TEST(ConvWeightCache, ADamagedHeaderFailsItsCalls) {
    conv_case c;
    c.seed = 93;
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    conv_data d = make_data(c);
    // The header's version, and the low byte of its input channels.
    for (const size_t at : {size_t {4}, size_t {16}}) {
        SCOPED_TRACE(at);
        bytes_t buf = padded(d, packed_bytes(c, d));
        ASSERT_EQ(run_at(c, d, buf.data(), buf.size(), 2), status_t::success);
        buf[at] = static_cast<uint8_t>(buf[at] ^ 0x01);
        ASSERT_TRUE(holds_magic(buf.data()));
        bytes_t store;
        const uint8_t *copy = off_record(store, buf.data(), buf.size());
        for (const size_t capacity : {size_t {0}, buf.size()}) {
            for (const int32_t wct : {2, 1, 0}) {
                EXPECT_EQ(run_at(c, d, buf.data(), capacity, wct),
                        status_t::failure);
                EXPECT_EQ(run_at(c, d, buf.data(), capacity, wct, true,
                                  conv_algo_t::reference),
                        status_t::failure);
            }
        }
        ASSERT_EQ(run_at(c, d, copy, 0, 0, true, conv_algo_t::reference),
                status_t::success);
        const bytes_t want = d.output;
        ASSERT_EQ(run_at(c, d, copy, 0, 0), status_t::success);
        EXPECT_EQ(compare_outputs(c, d.output, want), "");
    }
}

// A raw filter whose first weights are the magic's bytes, where no rewrite
// wrote an image, is a raw filter, at every capacity and mode, on the native
// and the reference algorithm.
TEST(ConvWeightCache, ARawFilterThatStartsWithTheMagicIsRaw) {
    conv_case c;
    c.seed = 123;
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    conv_data d = make_data(c);
    const uint32_t magic = nat::kConvPackMagic;
    std::memcpy(d.filter.data(), &magic, sizeof(magic));
    bytes_t store;
    const uint8_t *raw = off_record(store, d.filter.data(), d.filter.size());
    ASSERT_TRUE(holds_magic(raw));
    ASSERT_EQ(run_at(c, d, raw, 0, 0, false, conv_algo_t::reference),
            status_t::success);
    const bytes_t want = d.output;
    const size_t image = packed_bytes(c, d);
    for (const size_t capacity : {size_t {0}, image}) {
        SCOPED_TRACE(capacity);
        for (const int32_t wct : {0, 1, 2}) {
            SCOPED_TRACE(wct);
            const bytes_t buf = padded(d, capacity);
            bytes_t at;
            const uint8_t *p = off_record(at, buf.data(), buf.size());
            ASSERT_EQ(run_at(c, d, p, capacity, wct), status_t::success);
            EXPECT_EQ(compare_outputs(c, d.output, want), "");
            ASSERT_EQ(run_at(c, d, p, capacity, wct, true,
                              conv_algo_t::reference),
                    status_t::success);
            EXPECT_EQ(compare_outputs(c, d.output, want), "");
        }
    }
}

// A raw filter whose first weights are the magic's bytes is packed out of
// place, its 64-byte aligned buffer left as it is: a call reading it while
// its image was written would take those bytes for a published image's.
// Calls on it at once all read the raw filter. (A call on the bytes without
// the magic first: the buffer is that call's, so that a record of another
// test's image at its address goes.)
TEST(ConvWeightCache, ARawFilterThatStartsWithTheMagicIsNotRewritten) {
    conv_case c;
    c.seed = 131;
    c.threads = 1;
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    conv_data d = make_data(c);
    const uint32_t magic = nat::kConvPackMagic;
    std::memcpy(d.filter.data(), &magic, sizeof(magic));
    bytes_t store;
    const uint8_t *raw = off_record(store, d.filter.data(), d.filter.size());
    ASSERT_EQ(run_at(c, d, raw, 0, 0, false, conv_algo_t::reference),
            status_t::success);
    const bytes_t want = d.output;
    constexpr int kThreads = 8;
    for (int round = 0; round < 4; ++round) {
        SCOPED_TRACE(round);
        bytes_t buf = padded(d, packed_bytes(c, d));
        buf[0] = static_cast<uint8_t>(buf[0] ^ 0xff);
        ASSERT_EQ(run_at(c, d, buf.data(), buf.size(), 1, false),
                status_t::success);
        buf[0] = static_cast<uint8_t>(buf[0] ^ 0xff);
        ASSERT_TRUE(holds_magic(buf.data()));
        const bytes_t before = buf;
        std::vector<conv_data> outs(kThreads, d);
        std::atomic<int> ready {0}, bad {0};
        std::vector<std::thread> threads;
        for (int t = 0; t < kThreads; ++t) {
            threads.emplace_back([&, t] {
                ready.fetch_add(1);
                while (ready.load() < kThreads) {}
                if (run_at(c, outs[t], buf.data(), buf.size(), 2)
                                != status_t::success
                        || !compare_outputs(c, outs[t].output, want).empty())
                    bad.fetch_add(1);
            });
        }
        for (std::thread &th : threads)
            th.join();
        EXPECT_EQ(bad.load(), 0);
        EXPECT_EQ(buf, before);
    }
}

// Raw weights reloaded into a buffer and packed in place again, whose image
// has the digest of the one before (only channels the digest's lines do not
// cover changed), are what the other algorithms read next: the raw filter
// kept for the image before is not.
TEST(ConvWeightCache, AReloadOfTheSameDigestRebuildsTheFilter) {
    conv_case c;
    c.kh = c.kw = 1;
    c.pt = c.pl = c.pb = c.pr = 0;
    c.ic = 4;
    c.oc = 64;
    c.seed = 95;
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    conv_data d = make_data(c);
    conv_data d2 = d;
    // Output channel 20: neither the first line after the header (channels 0
    // to 15) nor the last (the column sums of channels 48 to 63).
    for (int64_t ic = 0; ic < c.ic; ++ic) {
        uint8_t &w = d2.filter[static_cast<size_t>(20 * c.ic + ic)];
        w = static_cast<uint8_t>(static_cast<int8_t>(w) == 7 ? 9 : 7);
    }
    const bytes_t want2 = reference_output(c, d2);
    bytes_t buf = padded(d, packed_bytes(c, d));
    ASSERT_EQ(run_at(c, d, buf.data(), buf.size(), 2), status_t::success);
    nat::conv_pack_header_t before;
    std::memcpy(&before, buf.data(), sizeof(before));
    ASSERT_EQ(run_at(c, d, buf.data(), buf.size(), 1, true,
                      conv_algo_t::reference),
            status_t::success);
    EXPECT_EQ(check_output(c, d), "");
    std::memcpy(buf.data(), d2.filter.data(), d2.filter.size());
    ASSERT_EQ(run_at(c, d2, buf.data(), buf.size(), 2), status_t::success);
    nat::conv_pack_header_t after;
    std::memcpy(&after, buf.data(), sizeof(after));
    ASSERT_EQ(after.digest, before.digest);
    ASSERT_EQ(run_at(c, d2, buf.data(), buf.size(), 1, true,
                      conv_algo_t::reference),
            status_t::success);
    EXPECT_EQ(d2.output, want2);
}

// Clears of the oneDNN caches while a call reads a raw filter kept for one
// of two images of one shape and other weights, the calls going from one
// image to the other: every call gives its own filter's bits, though a
// filter kept after a clear may take the address of one it freed.
TEST(ConvWeightCache, AClearAmongCallsReadingKeptFilters) {
#if !ZENDNNL_DEPENDS_ONEDNN
    GTEST_SKIP() << "no oneDNN";
#else
    conv_case c;
    c.seed = 97;
    c.threads = 1;
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    conv_case c2 = c;
    c2.seed = 98;
    conv_data d = make_data(c);
    conv_data d2 = make_data(c2);
    bytes_t buf = padded(d, packed_bytes(c, d));
    bytes_t buf2 = padded(d2, packed_bytes(c2, d2));
    ASSERT_EQ(run_at(c, d, buf.data(), buf.size(), 2), status_t::success);
    ASSERT_EQ(run_at(c2, d2, buf2.data(), buf2.size(), 2), status_t::success);
    std::atomic<bool> stop {false};
    std::thread clearer([&] {
        while (!stop.load())
            lc::clear_conv_onednn_weight_caches();
    });
    const onednn_counts_t before {};
    int bad = 0;
    for (int i = 0; i < 400; ++i) {
        const bool second = i % 2 == 1;
        const conv_case &cc = second ? c2 : c;
        conv_data &dd = second ? d2 : d;
        bytes_t &b = second ? buf2 : buf;
        if (run_at(cc, dd, b.data(), b.size(), 1, true, conv_algo_t::onednn)
                        != status_t::success
                || !check_output(cc, dd).empty())
            ++bad;
    }
    const onednn_counts_t after {};
    stop.store(true);
    clearer.join();
    EXPECT_EQ(bad, 0);
    if (after.refusals != before.refusals)
        GTEST_SKIP() << "oneDNN refused the calls";
    EXPECT_EQ(after.runs, before.runs + 400);
#endif
}

// A rewrite due while other calls keep reading the raw filter goes ahead of
// the reads that start after it, which read its image.
TEST(ConvWeightCache, ARewriteGoesAheadOfLaterRawReads) {
    conv_case c;
    c.seed = 97;
    c.threads = 1;
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    conv_data d = make_data(c);
    bytes_t buf = padded(d, packed_bytes(c, d));
    constexpr int kReaders = 3;
    std::atomic<bool> stop {false};
    std::atomic<int> started {0}, bad {0};
    std::vector<std::thread> readers;
    for (int t = 0; t < kReaders; ++t) {
        readers.emplace_back([&] {
            conv_data mine = d;
            started.fetch_add(1);
            while (!stop.load()) {
                if (run_at(c, mine, buf.data(), 0, 1, true,
                            conv_algo_t::reference)
                                != status_t::success
                        || !check_output(c, mine).empty())
                    bad.fetch_add(1);
            }
        });
    }
    while (started.load() < kReaders) {}
    conv_data mine = d;
    auto rewrite = std::async(std::launch::async,
            [&] { return run_at(c, mine, buf.data(), buf.size(), 2); });
    const bool done = rewrite.wait_for(std::chrono::seconds(60))
            == std::future_status::ready;
    stop.store(true);
    for (std::thread &th : readers)
        th.join();
    ASSERT_TRUE(done);
    EXPECT_EQ(rewrite.get(), status_t::success);
    EXPECT_TRUE(holds_magic(buf.data()));
    EXPECT_EQ(bad.load(), 0);
}

// The other algorithms' calls on an image read the raw filter rebuilt out
// of it once and kept, for a constant filter at weight cache type 1 or 2;
// a rewrite of the buffer retires the copy, and a clear of the oneDNN
// caches frees it.
TEST(ConvWeightCache, OtherAlgorithmsKeepTheRebuiltFilter) {
    conv_case c;
    c.seed = 101;
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    conv_data d = make_data(c);
    lc::clear_conv_onednn_weight_caches();
    bytes_t buf = padded(d, packed_bytes(c, d));
    ASSERT_EQ(run_at(c, d, buf.data(), buf.size(), 2), status_t::success);
    EXPECT_EQ(nat::conv_cached_unpacks(), 0u);
    for (const int32_t wct : {0, 1, 2}) {
        for (const bool constant : {false, true}) {
            SCOPED_TRACE(wct * 2 + constant);
            ASSERT_EQ(run_at(c, d, buf.data(), buf.size(), wct, constant,
                              conv_algo_t::reference),
                    status_t::success);
            EXPECT_EQ(check_output(c, d), "");
        }
    }
    EXPECT_EQ(nat::conv_cached_unpacks(), 1u);
    // Raw weights over the buffer, packed in place again.
    std::memcpy(buf.data(), d.filter.data(), d.filter.size());
    ASSERT_EQ(run_at(c, d, buf.data(), buf.size(), 2), status_t::success);
    EXPECT_EQ(nat::conv_cached_unpacks(), 0u);
    ASSERT_EQ(run_at(c, d, buf.data(), buf.size(), 1, true,
                      conv_algo_t::reference),
            status_t::success);
    EXPECT_EQ(check_output(c, d), "");
    EXPECT_EQ(nat::conv_cached_unpacks(), 1u);
    lc::clear_conv_onednn_weight_caches();
    EXPECT_EQ(nat::conv_cached_unpacks(), 0u);
}

// Two threads running oneDNN convolutions of one shape at once over constant
// filters of other weights, as the other algorithms run the calls the native
// one hands back: each gives its own filter's bits on oneDNN, each run of the
// cached primitive passing its thread's scratchpad. (The clear first: an
// address another test freed may hold other weights here.)
TEST(ConvWeightCache, TwoThreadsRunOneOneDnnPrimitive) {
#if !ZENDNNL_DEPENDS_ONEDNN
    GTEST_SKIP() << "no oneDNN";
#else
    lc::clear_conv_onednn_weight_caches();
    conv_case c;
    c.seed = 99;
    c.threads = 1;
    conv_case c2 = c;
    c2.seed = 100;
    const conv_data d = make_data(c);
    const conv_data d2 = make_data(c2);
    std::atomic<int> bad {0};
    std::atomic<uint64_t> ran {0}, refused {0};
    const auto calls = [&](const conv_case &cc, const conv_data &dd) {
        conv_data mine = dd;
        const onednn_counts_t before {};
        for (int i = 0; i < 200; ++i) {
            if (run_at(cc, mine, mine.filter.data(), 0, 1, true,
                        conv_algo_t::onednn)
                            != status_t::success
                    || !check_output(cc, mine).empty())
                bad.fetch_add(1);
        }
        const onednn_counts_t after {};
        ran.fetch_add(after.runs - before.runs);
        refused.fetch_add(after.refusals - before.refusals);
    };
    std::thread t1(calls, std::cref(c), std::cref(d));
    std::thread t2(calls, std::cref(c2), std::cref(d2));
    t1.join();
    t2.join();
    EXPECT_EQ(bad.load(), 0);
    if (refused.load() != 0) GTEST_SKIP() << "oneDNN refused the calls";
    EXPECT_EQ(ran.load(), 400u);
#endif
}

// oneDNN runs of shapes whose scratchpads differ, on one thread, in turn,
// in the other order and after a clear, give their filters' bits: the
// thread's scratchpad grows to the largest, keeps it for the smaller ones,
// is freed by the clear and grows back.
TEST(ConvWeightCache, OneDnnRunsShareTheThreadsScratchpad) {
#if !ZENDNNL_DEPENDS_ONEDNN
    GTEST_SKIP() << "no oneDNN";
#else
    std::vector<conv_case> cs = cases();
    // Each case alone after a clear: the bytes of its scratchpad.
    std::set<size_t> sizes;
    for (const conv_case &c : cs) {
        lc::clear_conv_onednn_weight_caches();
        ASSERT_EQ(lc::conv_onednn_thread_scratchpad_bytes(), 0u);
        conv_data d = make_data(c);
        ASSERT_EQ(
                run_at(c, d, d.filter.data(), 0, 0, false, conv_algo_t::onednn),
                status_t::success);
        if (const size_t b = lc::conv_onednn_thread_scratchpad_bytes())
            sizes.insert(b);
    }
    if (sizes.size() < 2)
        GTEST_SKIP() << "the cases' scratchpads do not differ";
    const size_t largest = *sizes.rbegin();
    lc::clear_conv_onednn_weight_caches();
    uint64_t ran = 0;
    for (int pass = 0; pass < 3; ++pass) {
        SCOPED_TRACE(pass);
        for (const conv_case &c : cs) {
            SCOPED_TRACE(c.name());
            conv_data d = make_data(c);
            const onednn_counts_t before {};
            ASSERT_EQ(run_at(c, d, d.filter.data(), 0, 0, false,
                              conv_algo_t::onednn),
                    status_t::success);
            EXPECT_EQ(check_output(c, d), "");
            const onednn_counts_t after {};
            // A run oneDNN failed is handed to the reference and counts in
            // neither.
            if (after.refusals == before.refusals) {
                EXPECT_EQ(after.runs, before.runs + 1);
            }
            ran += after.runs - before.runs;
        }
        EXPECT_EQ(lc::conv_onednn_thread_scratchpad_bytes(), largest);
        std::reverse(cs.begin(), cs.end());
        if (pass == 1) {
            lc::clear_conv_onednn_weight_caches();
            EXPECT_EQ(lc::conv_onednn_thread_scratchpad_bytes(), 0u);
        }
    }
    if (ran == 0) GTEST_SKIP() << "oneDNN refused the calls";
#endif
}

// A raw filter rebuilt while a clear waits for a call still reading a kept
// one is not kept: the clear leaves no copy, and the calls after it keep
// theirs again.
TEST(ConvWeightCache, ARebuildWhileAClearWaitsIsNotKept) {
    lc::clear_conv_onednn_weight_caches();
    conv_case c;
    c.seed = 147;
    c.threads = 1;
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    conv_case c2 = c;
    c2.seed = 148;
    conv_data d = make_data(c);
    conv_data d2 = make_data(c2);
    bytes_t a = padded(d, packed_bytes(c, d));
    bytes_t b = padded(d2, packed_bytes(c2, d2));
    ASSERT_EQ(run_at(c, d, a.data(), a.size(), 2), status_t::success);
    ASSERT_EQ(run_at(c2, d2, b.data(), b.size(), 2), status_t::success);
    ASSERT_EQ(run_at(c, d, a.data(), a.size(), 1, true, conv_algo_t::reference),
            status_t::success);
    ASSERT_EQ(nat::conv_cached_unpacks(), 1u);
    nat::conv_pack_geom_t g;
    ASSERT_TRUE(nat::conv_pack_geom(
            nat::conv_family_t::int8, c.ic, c.oc, c.kh, c.kw, g));
    nat::conv_packed_view_t view;
    ASSERT_EQ(nat::conv_image_at(a.data(), a.size(), g, c.layout, view),
            nat::conv_image_t::image);
    // A call still reading a's kept filter, which the clear waits for.
    std::shared_ptr<const void> reading
            = nat::conv_cached_unpack(a.data(), view, c.layout, 1);
    ASSERT_NE(reading, nullptr);
    std::thread clear([] { lc::clear_conv_onednn_weight_caches(); });
    const auto start = std::chrono::steady_clock::now();
    while (nat::conv_cached_unpacks() != 0
            && std::chrono::steady_clock::now() - start
                    < std::chrono::seconds(10))
        std::this_thread::yield();
    EXPECT_EQ(nat::conv_cached_unpacks(), 0u);
    EXPECT_EQ(
            run_at(c2, d2, b.data(), b.size(), 1, true, conv_algo_t::reference),
            status_t::success);
    EXPECT_EQ(check_output(c2, d2), "");
    EXPECT_EQ(nat::conv_cached_unpacks(), 0u);
    reading.reset();
    clear.join();
    EXPECT_EQ(nat::conv_cached_unpacks(), 0u);
    ASSERT_EQ(
            run_at(c2, d2, b.data(), b.size(), 1, true, conv_algo_t::reference),
            status_t::success);
    EXPECT_EQ(nat::conv_cached_unpacks(), 1u);
    lc::clear_conv_onednn_weight_caches();
}

// At one address, the raw filter rebuilt out of an image and kept for
// oneDNN and a caller's constant filter of other weights (one freed there
// before the rebuild, say) keep their own oneDNN reorders: each call gives
// its own filter's bits.
TEST(ConvWeightCache, ARebuiltFilterAndACallersFilterKeepTheirReorders) {
#if !ZENDNNL_DEPENDS_ONEDNN
    GTEST_SKIP() << "no oneDNN";
#else
    lc::clear_conv_onednn_weight_caches();
    conv_case c;
    c.seed = 141;
    c.threads = 1;
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    conv_data d = make_data(c);
    conv_case other = c;
    other.seed = 142;
    conv_data od = make_data(other);
    bytes_t buf = padded(d, packed_bytes(c, d));
    ASSERT_EQ(run_at(c, d, buf.data(), buf.size(), 2), status_t::success);
    ASSERT_TRUE(holds_magic(buf.data()));
    const onednn_counts_t before {};
    ASSERT_EQ(
            run_at(c, d, buf.data(), buf.size(), 1, true, conv_algo_t::onednn),
            status_t::success);
    if (onednn_counts_t {}.runs != before.runs + 1)
        GTEST_SKIP() << "oneDNN refused the call";
    EXPECT_EQ(check_output(c, d), "");
    nat::conv_pack_geom_t g;
    ASSERT_TRUE(nat::conv_pack_geom(
            nat::conv_family_t::int8, c.ic, c.oc, c.kh, c.kw, g));
    nat::conv_packed_view_t view;
    ASSERT_EQ(nat::conv_image_at(buf.data(), buf.size(), g, c.layout, view),
            nat::conv_image_t::image);
    // The kept copy's address, which stays the cache's until the clear: a
    // copy held past it would have the clear wait for it.
    uint8_t *at = nullptr;
    {
        const auto kept
                = nat::conv_cached_unpack(buf.data(), view, c.layout, 1);
        ASSERT_NE(kept, nullptr);
        at = static_cast<uint8_t *>(const_cast<void *>(kept.get()));
    }
    const bytes_t rebuilt(at, at + d.filter.size());
    ASSERT_EQ(rebuilt, d.filter);
    std::memcpy(at, od.filter.data(), od.filter.size());
    ASSERT_EQ(run_at(other, od, at, 0, 1, true, conv_algo_t::onednn),
            status_t::success);
    EXPECT_EQ(check_output(other, od), "");
    std::memcpy(at, rebuilt.data(), rebuilt.size());
    ASSERT_EQ(
            run_at(c, d, buf.data(), buf.size(), 1, true, conv_algo_t::onednn),
            status_t::success);
    EXPECT_EQ(check_output(c, d), "");
    lc::clear_conv_onednn_weight_caches();
#endif
}

#if ZENDNNL_DEPENDS_ONEDNN
namespace {

/// The case the exit handler runs on oneDNN.
conv_case g_exit_case;

/// g_exit_case on oneDNN and the clear, from an exit handler: exits with 1
/// on a failure, 2 when oneDNN did not run the call.
void onednn_at_exit() {
    conv_data d = make_data(g_exit_case);
    const uint64_t runs = lc::conv_onednn_runs();
    if (run_at(g_exit_case, d, d.filter.data(), 0, 0, false,
                conv_algo_t::onednn)
                    != status_t::success
            || !check_output(g_exit_case, d).empty())
        std::_Exit(1);
    if (lc::conv_onednn_runs() != runs + 1) std::_Exit(2);
    lc::clear_conv_onednn_weight_caches();
}

} // namespace
#endif

// A oneDNN convolution from an exit handler, once the thread's end freed
// the thread's scratchpad, passes a scratchpad of its own: the case runs
// on oneDNN first, its primitive taking a scratchpad, then from the handler.
TEST(ConvWeightCache, OneDnnRunsFromAnExitHandler) {
#if !ZENDNNL_DEPENDS_ONEDNN
    GTEST_SKIP() << "no oneDNN";
#else
    bool found = false;
    for (const conv_case &c : cases()) {
        lc::clear_conv_onednn_weight_caches();
        conv_data d = make_data(c);
        const onednn_counts_t before {};
        if (run_at(c, d, d.filter.data(), 0, 0, false, conv_algo_t::onednn)
                        == status_t::success
                && onednn_counts_t {}.runs == before.runs + 1
                && lc::conv_onednn_thread_scratchpad_bytes() > 0) {
            g_exit_case = c;
            found = true;
            break;
        }
    }
    if (!found) GTEST_SKIP() << "no case takes a oneDNN scratchpad";
    testing::FLAGS_gtest_death_test_style = "threadsafe";
    EXPECT_EXIT(
            {
                std::atexit(onednn_at_exit);
                std::exit(0);
            },
            ::testing::ExitedWithCode(0), "");
#endif
}

// A call that states a smaller buffer on another filter's image, its header
// as written or changed, fails, on the native and the reference algorithm:
// bytes that start with the magic are no raw filter of the call.
TEST(ConvWeightCache, ASmallerBufferOfOtherDimsOnAnImageFails) {
    const conv_case c = one_by_one(4, 64, 101);
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    conv_data d = make_data(c);
    bytes_t buf = padded(d, packed_bytes(c, d));
    ASSERT_EQ(run_at(c, d, buf.data(), buf.size(), 2), status_t::success);
    ASSERT_TRUE(holds_magic(buf.data()));
    const conv_case other = one_by_one(4, 32, 102);
    conv_data od = make_data(other);
    for (const bool changed : {false, true}) {
        SCOPED_TRACE(changed);
        if (changed) buf[4] = static_cast<uint8_t>(buf[4] ^ 1);
        EXPECT_EQ(run_at(other, od, buf.data(), 0, 1), status_t::failure);
        EXPECT_EQ(run_at(other, od, buf.data(), 0, 1, true,
                          conv_algo_t::reference),
                status_t::failure);
    }
}

// A raw filter of under 64 bytes, which could not hold its image's header,
// is packed out of place, its buffer left as it is.
TEST(ConvWeightCache, AFilterOfUnder64BytesIsNotRewritten) {
    for (const conv_case &c : {one_by_one(1, 4, 103), one_by_one(4, 8, 104)}) {
        SCOPED_TRACE(c.name());
        if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
        conv_data d = make_data(c);
        ASSERT_LT(d.filter.size(), size_t(nat::kConvPackHeaderBytes));
        if (!native_takes(c, d))
            GTEST_SKIP() << "the native convolution declines";
        const bytes_t want = reference_output(c, d);
        bytes_t buf = padded(d, packed_bytes(c, d));
        const bytes_t before = buf;
        const uint64_t rewrites = nat::conv_inplace_rewrites();
        ASSERT_EQ(run_at(c, d, buf.data(), buf.size(), 2), status_t::success);
        EXPECT_EQ(d.output, want);
        EXPECT_EQ(buf, before);
        EXPECT_EQ(nat::conv_inplace_rewrites(), rewrites);
    }
}

// A raw filter of under 64 bytes whose weights start with the magic's and
// the version's bytes holds no header: it is raw at capacity 0, for a call
// with no cache on the reference algorithm as on the native one, which
// gives the reference's output.
TEST(ConvWeightCache, AShortRawFilterThatStartsWithTheMagicIsRaw) {
    const conv_case c = one_by_one(1, 8, 135);
    conv_data d = make_data(c);
    ASSERT_EQ(d.filter.size(), 8u);
    const uint32_t head[2] = {nat::kConvPackMagic, nat::kConvPackVersion};
    std::memcpy(d.filter.data(), head, sizeof(head));
    bytes_t store;
    const uint8_t *raw = off_record(store, d.filter.data(), d.filter.size());
    ASSERT_TRUE(holds_magic(raw));
    ASSERT_EQ(run_at(c, d, raw, 0, 0, false, conv_algo_t::reference),
            status_t::success);
    const bytes_t want = d.output;
    if (!native_isa(c) || !native_takes(c, d)) return;
    for (const int32_t wct : {0, 1, 2}) {
        SCOPED_TRACE(wct);
        ASSERT_EQ(run_at(c, d, raw, 0, wct), status_t::success);
        EXPECT_EQ(compare_outputs(c, d.output, want), "");
    }
}

// conv_native_prepack of a buffer a call rewrote in place packs the raw
// filter it held, at the buffer's capacity and at none; prepacks while a
// call rewrites the buffer give the raw filter's pack too, never a mix.
TEST(ConvWeightCache, APrepackOfARewrittenBufferIsTheRawFilters) {
    conv_case c;
    c.seed = 109;
    c.threads = 1;
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    conv_data d = make_data(c);
    const bytes_t want = reference_output(c, d);
    conv_case nc = c;
    nc.layout = conv_weight_layout_t::native;
    const conv_params p = make_params(c, d, conv_algo_t::native_direct);
    const size_t image = lc::conv_native_packed_bytes(p);
    // The output of a pack, a native-layout filter.
    const auto output_of = [&](bytes_t &pack, conv_data &dd) {
        EXPECT_EQ(
                run_at(nc, dd, pack.data(), pack.size(), 0), status_t::success);
        return dd.output;
    };
    bytes_t buf = padded(d, image);
    ASSERT_EQ(run_at(c, d, buf.data(), buf.size(), 2), status_t::success);
    ASSERT_TRUE(holds_magic(buf.data()));
    for (const size_t capacity : {buf.size(), size_t {0}}) {
        SCOPED_TRACE(capacity);
        conv_params q = p;
        q.wei_buffer_capacity_bytes = capacity;
        bytes_t got(image);
        ASSERT_EQ(lc::conv_native_prepack(buf.data(), got.data(), q),
                status_t::success);
        EXPECT_EQ(output_of(got, d), want);
    }
    for (int round = 0; round < 8; ++round) {
        SCOPED_TRACE(round);
        bytes_t b = padded(d, image);
        std::atomic<bool> go {false}, done {false};
        std::atomic<int> bad {0};
        std::vector<std::thread> packers;
        for (int t = 0; t < 3; ++t) {
            packers.emplace_back([&] {
                conv_params q = p;
                q.wei_buffer_capacity_bytes = b.size();
                conv_data mine = d;
                while (!go.load()) {}
                do {
                    bytes_t got(image);
                    if (lc::conv_native_prepack(b.data(), got.data(), q)
                                    != status_t::success
                            || output_of(got, mine) != want)
                        bad.fetch_add(1);
                } while (!done.load());
            });
        }
        conv_data mine = d;
        go.store(true);
        EXPECT_EQ(run_at(c, mine, b.data(), b.size(), 2), status_t::success);
        done.store(true);
        for (std::thread &t : packers)
            t.join();
        EXPECT_EQ(bad.load(), 0);
    }
}

// A filter cached out of place whose bytes a rewrite of a buffer inside them
// overwrites (the two overlap) loses its copy: its next call reads its bytes
// as they are, an image in them, and fails.
TEST(ConvWeightCache, ARewriteInsideACachedFilterDropsItsCopy) {
    conv_case big;
    big.ic = big.oc = 64;
    big.seed = 113;
    if (!native_isa(big)) GTEST_SKIP() << "no AVX512-VNNI";
    conv_data db = make_data(big);
    bytes_t buf = db.filter;
    ASSERT_EQ(run_at(big, db, buf.data(), 0, 1), status_t::success);
    EXPECT_EQ(check_output(big, db), "");
    const conv_case inner = one_by_one(4, 64, 114);
    conv_data ds = make_data(inner);
    const size_t capacity = packed_bytes(inner, ds);
    constexpr size_t kAt = 4096;
    ASSERT_LE(kAt + capacity, buf.size());
    ASSERT_EQ(run_at(inner, ds, buf.data() + kAt, capacity, 2),
            status_t::success);
    ASSERT_TRUE(holds_magic(buf.data() + kAt));
    EXPECT_EQ(run_at(big, db, buf.data(), 0, 1), status_t::failure);
}

// A depthwise call on a buffer that a dense call over the same bytes rewrote
// in place fails: it reads no packed filter. On the raw filter it gives the
// dense call's output.
TEST(ConvWeightCache, ADepthwiseCallOnAnImageFails) {
    conv_case c = one_by_one(1, 64, 115);
    c.layout = conv_weight_layout_t::hwio;
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    conv_data d = make_data(c);
    if (!native_takes(c, d)) GTEST_SKIP() << "the native convolution declines";
    const auto depthwise = [&](const void *filter) {
        reset_output(c, d);
        conv_params p = make_params(c, d, conv_algo_t::reference);
        p.depthwise.groups = 1;
        p.depthwise.is_depthwise = true;
        p.depthwise.depth_multiplier = 64;
        p.weight_cache_type = 1;
        return lc::conv_direct(d.input.data(), filter,
                c.bias_dt == data_type_t::none ? nullptr : d.bias.data(),
                d.output.data(), true, p);
    };
    ASSERT_EQ(depthwise(d.filter.data()), status_t::success);
    EXPECT_EQ(check_output(c, d), "");
    bytes_t buf = padded(d, packed_bytes(c, d));
    ASSERT_EQ(run_at(c, d, buf.data(), buf.size(), 2), status_t::success);
    ASSERT_TRUE(holds_magic(buf.data()));
    EXPECT_EQ(depthwise(buf.data()), status_t::failure);
}

// A call that describes a rewritten buffer in another raw layout than its
// image was packed from fails, at every capacity and mode, on the native and
// the reference algorithm, as does a prepack in that layout: the two layouts
// read the raw bytes as other weights. A call of the native layout, the
// image's own calls, and a call of a layout of the same element order (OHWI
// of this 1x1 filter), read it.
TEST(ConvWeightCache, ACallOfAnotherLayoutOnAnImageFails) {
    conv_case c = one_by_one(4, 32, 149);
    c.layout = conv_weight_layout_t::oihw;
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    conv_data d = make_data(c);
    if (!native_takes(c, d)) GTEST_SKIP() << "the native convolution declines";
    const bytes_t want = reference_output(c, d);
    conv_case other = c;
    other.layout = conv_weight_layout_t::hwio;
    conv_data od = make_data(other);
    bytes_t buf = padded(d, packed_bytes(c, d));
    ASSERT_EQ(run_at(c, d, buf.data(), buf.size(), 2), status_t::success);
    ASSERT_TRUE(holds_magic(buf.data()));
    for (const size_t capacity : {buf.size(), size_t {0}}) {
        SCOPED_TRACE(capacity);
        for (const int32_t wct : {0, 1, 2}) {
            SCOPED_TRACE(wct);
            EXPECT_EQ(run_at(other, od, buf.data(), capacity, wct),
                    status_t::failure);
        }
        EXPECT_EQ(run_at(other, od, buf.data(), capacity, 1, true,
                          conv_algo_t::reference),
                status_t::failure);
        conv_params p = make_params(other, od, conv_algo_t::native_direct);
        p.wei_buffer_capacity_bytes = capacity;
        bytes_t packed(lc::conv_native_packed_bytes(p));
        EXPECT_EQ(lc::conv_native_prepack(buf.data(), packed.data(), p),
                status_t::failure);
    }
    conv_case nc = c;
    nc.layout = conv_weight_layout_t::native;
    ASSERT_EQ(run_at(nc, d, buf.data(), buf.size(), 0), status_t::success);
    EXPECT_EQ(d.output, want);
    conv_case same = c;
    same.layout = conv_weight_layout_t::ohwi;
    for (const size_t capacity : {buf.size(), size_t {0}}) {
        SCOPED_TRACE(capacity);
        for (const conv_case &own : {c, same}) {
            ASSERT_EQ(
                    run_at(own, d, buf.data(), capacity, 1), status_t::success);
            EXPECT_EQ(d.output, want);
        }
    }
}

// A call of a one-byte filter on another filter's image at capacity 0
// fails, as a call of other dims does: its byte is the magic's first. The
// image keeps its record, so that its own calls of no capacity read it.
TEST(ConvWeightCache, AOneByteCallOnAnImageFailsAndKeepsTheRecord) {
    conv_case c;
    c.seed = 139;
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    conv_data d = make_data(c);
    const bytes_t want = reference_output(c, d);
    bytes_t buf = padded(d, packed_bytes(c, d));
    ASSERT_EQ(run_at(c, d, buf.data(), buf.size(), 2), status_t::success);
    ASSERT_TRUE(holds_magic(buf.data()));
    const conv_case tiny = one_by_one(1, 1, 140);
    conv_data dt = make_data(tiny);
    ASSERT_EQ(dt.filter.size(), 1u);
    EXPECT_EQ(run_at(tiny, dt, buf.data(), 0, 0, false, conv_algo_t::reference),
            status_t::failure);
    for (const int32_t wct : {0, 1, 2}) {
        SCOPED_TRACE(wct);
        ASSERT_EQ(run_at(c, d, buf.data(), 0, wct), status_t::success);
        EXPECT_EQ(d.output, want);
    }
}

// An image whose header's origin changed fails, whatever capacity a call
// states: only a prepacked filter's header (origin and digest 0) is read
// without a digest, as a prepacked filter.
TEST(ConvWeightCache, AnImageWhoseOriginChangedFails) {
    conv_case c;
    c.seed = 117;
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    conv_data d = make_data(c);
    bytes_t buf = padded(d, packed_bytes(c, d));
    ASSERT_EQ(run_at(c, d, buf.data(), buf.size(), 2), status_t::success);
    nat::conv_pack_header_t h;
    std::memcpy(&h, buf.data(), sizeof(h));
    ASSERT_EQ(h.origin, nat::conv_inplace_origin(c.layout));
    for (const uint32_t origin : {0u, 3u}) {
        SCOPED_TRACE(origin);
        nat::conv_pack_header_t changed = h;
        changed.origin = origin;
        std::memcpy(buf.data(), &changed, sizeof(changed));
        for (const size_t capacity : {buf.size(), size_t {0}})
            EXPECT_EQ(run_at(c, d, buf.data(), capacity, 1), status_t::failure);
    }
    // An origin changed to another layout's, which the digest covers: the
    // calls of that layout, and of the native one, fail too.
    conv_case other = c;
    other.layout = c.layout == conv_weight_layout_t::oihw
            ? conv_weight_layout_t::ohwi
            : conv_weight_layout_t::oihw;
    conv_case nc = c;
    nc.layout = conv_weight_layout_t::native;
    nat::conv_pack_header_t moved = h;
    moved.origin = nat::conv_inplace_origin(other.layout);
    std::memcpy(buf.data(), &moved, sizeof(moved));
    EXPECT_EQ(run_at(other, d, buf.data(), buf.size(), 1), status_t::failure);
    EXPECT_EQ(run_at(nc, d, buf.data(), buf.size(), 0), status_t::failure);
    nat::conv_pack_header_t prepacked = h;
    prepacked.origin = 0;
    prepacked.digest = 0;
    std::memcpy(buf.data(), &prepacked, sizeof(prepacked));
    ASSERT_EQ(run_at(c, d, buf.data(), buf.size(), 1), status_t::success);
    EXPECT_EQ(check_output(c, d), "");
}

// The other algorithms keep up to 1024 raw filters rebuilt out of images;
// past them a call rebuilds its own, with its filter's bits.
TEST(ConvWeightCache, KeptRebuiltFiltersAreBounded) {
    lc::clear_conv_onednn_weight_caches();
    conv_case c = one_by_one(8, 32, 119);
    c.ih = c.iw = 2;
    c.threads = 1;
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    conv_data d = make_data(c);
    constexpr int kKept = 1024;
    std::vector<bytes_t> bufs;
    bufs.reserve(kKept + 2);
    for (int i = 0; i < kKept + 2; ++i) {
        bufs.push_back(padded(d, packed_bytes(c, d)));
        bytes_t &b = bufs.back();
        ASSERT_EQ(run_at(c, d, b.data(), b.size(), 2), status_t::success);
        ASSERT_EQ(run_at(c, d, b.data(), b.size(), 2, true,
                          conv_algo_t::reference),
                status_t::success);
        ASSERT_EQ(check_output(c, d), "");
    }
    EXPECT_EQ(nat::conv_cached_unpacks(), static_cast<size_t>(kKept));
    lc::clear_conv_onednn_weight_caches();
    EXPECT_EQ(nat::conv_cached_unpacks(), 0u);
}

// A natively packed filter (weight_layout native) that a call wrote in place
// is checked by its digest; a prepacked one by its header.
TEST(ConvWeightCache, ANativeLayoutImageIsCheckedByItsDigest) {
    conv_case c;
    c.seed = 121;
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    conv_data d = make_data(c);
    conv_case nc = c;
    nc.layout = conv_weight_layout_t::native;
    const conv_params p = make_params(c, d, conv_algo_t::native_direct);
    bytes_t pre(lc::conv_native_packed_bytes(p));
    ASSERT_EQ(lc::conv_native_prepack(d.filter.data(), pre.data(), p),
            status_t::success);
    ASSERT_EQ(run_at(nc, d, pre.data(), 0, 0), status_t::success);
    EXPECT_EQ(check_output(c, d), "");
    bytes_t buf = padded(d, packed_bytes(c, d));
    ASSERT_EQ(run_at(c, d, buf.data(), buf.size(), 2), status_t::success);
    ASSERT_EQ(run_at(nc, d, buf.data(), 0, 0), status_t::success);
    EXPECT_EQ(check_output(c, d), "");
    buf[nat::kConvPackHeaderBytes]
            = static_cast<uint8_t>(buf[nat::kConvPackHeaderBytes] ^ 0x5a);
    EXPECT_EQ(run_at(nc, d, buf.data(), 0, 0), status_t::failure);
}

// An image whose header was changed to other dims of the same packed size
// fails a call of those dims at the buffer's capacity: the image's digest
// covers its header's fields that name the filter, so the weights packed
// for the old dims are not read as the call's.
TEST(ConvWeightCache, AHeaderChangedToOtherDimsOfItsSizeFails) {
    const conv_case c = one_by_one(4, 32, 143);
    const conv_case narrower = one_by_one(3, 32, 144);
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    conv_data d = make_data(c);
    conv_data dn = make_data(narrower);
    if (!native_takes(c, d) || !native_takes(narrower, dn))
        GTEST_SKIP() << "the native convolution declines";
    const size_t image = packed_bytes(c, d);
    if (packed_bytes(narrower, dn) != image)
        GTEST_SKIP() << "the dims pack to other sizes";
    bytes_t buf = padded(d, image);
    ASSERT_EQ(run_at(c, d, buf.data(), buf.size(), 2), status_t::success);
    ASSERT_TRUE(holds_magic(buf.data()));
    nat::conv_pack_header_t h;
    std::memcpy(&h, buf.data(), sizeof(h));
    ASSERT_EQ(h.ic, 4);
    h.ic = 3;
    std::memcpy(buf.data(), &h, sizeof(h));
    EXPECT_EQ(
            run_at(narrower, dn, buf.data(), buf.size(), 1), status_t::failure);
    EXPECT_EQ(run_at(narrower, dn, buf.data(), buf.size(), 1, true,
                      conv_algo_t::reference),
            status_t::failure);
}

#if !defined(_WIN32)
// A call that states a smaller buffer than an image at its address reads no
// byte past its raw filter until the image's record holds in those bytes:
// here the header's origin and digest cleared, the rest of the image in a
// page that cannot be read.
TEST(ConvWeightCache, ASmallerBufferReadsOnlyItsBytesUntilTheRecordHolds) {
    const conv_case c = one_by_one(8, 8, 107);
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    conv_data d = make_data(c);
    if (!native_takes(c, d)) GTEST_SKIP() << "the native convolution declines";
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const size_t raw = d.filter.size();
    const size_t image = packed_bytes(c, d);
    ASSERT_EQ(raw % 64, 0u);
    ASSERT_GT(image, raw);
    if (image > page + raw) GTEST_SKIP() << "the image needs a third page";
    void *base = mmap(nullptr, 2 * page, PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(base, MAP_FAILED);
    uint8_t *at = static_cast<uint8_t *>(base) + page - raw;
    std::memcpy(at, d.filter.data(), raw);
    ASSERT_EQ(run_at(c, d, at, image, 2), status_t::success);
    ASSERT_TRUE(holds_magic(at));
    nat::conv_pack_header_t h;
    std::memcpy(&h, at, sizeof(h));
    h.origin = 0;
    h.digest = 0;
    std::memcpy(at, &h, sizeof(h));
    ASSERT_EQ(
            mprotect(static_cast<uint8_t *>(base) + page, page, PROT_NONE), 0);
    EXPECT_EQ(run_at(c, d, at, 0, 1), status_t::failure);
    EXPECT_EQ(run_at(c, d, at, 0, 1, true, conv_algo_t::reference),
            status_t::failure);
    munmap(base, 2 * page);
}

// A call of larger dims on another filter's image, of no capacity, fails
// without reading past the image's buffer: the out-of-place cache samples a
// filter's words only for a key it holds. (The image ends at a page that
// cannot be read.)
TEST(ConvWeightCache, ACallOfLargerDimsOnAnImageReadsOnlyItsBuffer) {
    const conv_case c = one_by_one(4, 64, 145);
    const conv_case big = one_by_one(64, 64, 146);
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    conv_data d = make_data(c);
    conv_data db = make_data(big);
    if (!native_takes(c, d)) GTEST_SKIP() << "the native convolution declines";
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const size_t image = packed_bytes(c, d);
    ASSERT_EQ(image % 64, 0u);
    ASSERT_LE(image, page);
    ASSERT_GT(db.filter.size(), image);
    void *base = mmap(nullptr, 2 * page, PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(base, MAP_FAILED);
    uint8_t *at = static_cast<uint8_t *>(base) + page - image;
    std::memcpy(at, d.filter.data(), d.filter.size());
    ASSERT_EQ(run_at(c, d, at, image, 2), status_t::success);
    ASSERT_TRUE(holds_magic(at));
    ASSERT_EQ(
            mprotect(static_cast<uint8_t *>(base) + page, page, PROT_NONE), 0);
    for (const int32_t wct : {1, 2}) {
        SCOPED_TRACE(wct);
        EXPECT_EQ(run_at(big, db, at, 0, wct), status_t::failure);
    }
    EXPECT_EQ(run_at(big, db, at, 0, 1, true, conv_algo_t::reference),
            status_t::failure);
    munmap(base, 2 * page);
}

// At weight cache type 1, a read-only buffer is never written.
TEST(ConvWeightCache, AReadOnlyBufferAtTypeOneIsNotWritten) {
    conv_case c;
    c.seed = 83;
    if (!native_isa(c)) GTEST_SKIP() << "no AVX512-VNNI";
    conv_data d = make_data(c);
    const bytes_t want = reference_output(c, d);
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const size_t bytes = (packed_bytes(c, d) + page - 1) / page * page;
    void *p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(p, MAP_FAILED);
    std::memcpy(p, d.filter.data(), d.filter.size());
    ASSERT_EQ(mprotect(p, bytes, PROT_READ), 0);
    for (const int32_t wct : {1, 0}) {
        EXPECT_EQ(run_at(c, d, p, bytes, wct), status_t::success);
        EXPECT_EQ(d.output, want);
    }
    munmap(p, bytes);
}
#endif
