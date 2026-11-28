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

// The block descriptions of the layout's formats (native_block.hpp) and the
// pack's encode policies (native_encode.hpp) against what they describe:
// every format's blocks of today, byte for byte where their sides lie, and
// the bits the pack writes.

#include <iterator>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "lowoha_operators/matmul/matmul_native/common/native_block.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_encode.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_hw.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_pack.hpp"
#include "lowoha_operators/matmul/matmul_native/common/native_weight_view.hpp"

namespace {

namespace nat = zendnnl::lowoha::matmul::native;

const int kKs[] = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 64, 65, 1000, 4096};

// Every format has its block description at its index, of the layout's
// columns: column sums at the tail of an s8 block, weight scales from the
// call for the quantized formats, nothing else.
TEST(NativeBlock, EveryFormatHasItsBlocks) {
    EXPECT_TRUE(nat::native_blocks_agree());
    ASSERT_EQ(std::size(nat::kNativeFormatBlocks),
            std::size(nat::kNativeFormats));
    for (const nat::native_format_desc_t &f : nat::kNativeFormats) {
        const nat::native_block_desc_t &b = nat::native_block(f.id);
        EXPECT_EQ(b.id, f.id) << f.name;
        EXPECT_EQ(b.cols, nat::kNativeLayoutPackNr) << f.name;
        const nat::native_side_t *sums
                = b.side(nat::native_side_kind_t::col_sums);
        const nat::native_side_t *scales
                = b.side(nat::native_side_kind_t::scales);
        EXPECT_EQ(sums != nullptr, f.id == nat::native_format_t::s8) << f.name;
        if (sums != nullptr) {
            EXPECT_EQ(sums->at, nat::native_place_t::block_tail);
            EXPECT_EQ(nat::native_side_entry_bytes(*sums), sizeof(int32_t));
        }
        EXPECT_EQ(scales != nullptr, f.quantized()) << f.name;
        if (scales != nullptr) {
            EXPECT_EQ(scales->at, nat::native_place_t::caller) << f.name;
        }
        EXPECT_EQ(b.side(nat::native_side_kind_t::zero_points), nullptr)
                << f.name;
    }
}

// The description gives each format's blocks of today: their bytes, and
// for s8 the column sums where the view reads them.
TEST(NativeBlock, TheDescriptionsGiveTodaysBlocks) {
    for (const nat::native_format_desc_t &f : nat::kNativeFormats) {
        const nat::native_block_desc_t &b = nat::native_block(f.id);
        for (const int K : kKs) {
            EXPECT_EQ(nat::native_block_desc_bytes(b, f.geometry, K),
                    nat::native_block_bytes(
                            f.wei_dt, K, nat::kNativeLayoutPackNr))
                    << f.name << " K=" << K;
            if (b.side(nat::native_side_kind_t::col_sums) == nullptr) continue;
            std::vector<uint8_t> buffer(3
                    * nat::native_block_bytes(
                            f.wei_dt, K, nat::kNativeLayoutPackNr));
            nat::native_weight_view_t v;
            v.base = buffer.data();
            v.wei_dt = f.wei_dt;
            v.K = K;
            v.N = 3 * nat::kNativeLayoutPackNr;
            v.pack_nr = nat::kNativeLayoutPackNr;
            v.k_groups = nat::native_k_groups(f.wei_dt, K);
            v.block_bytes = nat::native_block_bytes(f.wei_dt, K, v.pack_nr);
            for (int nb = 0; nb < 3; ++nb)
                EXPECT_EQ(v.side(nat::native_side_kind_t::col_sums, nb),
                        reinterpret_cast<const uint8_t *>(v.col_sums(nb)))
                        << f.name << " K=" << K << " block " << nb;
        }
    }
}

// A side of entries per group of K at the tail takes an entry per group and
// column, after the sides before it.
TEST(NativeBlock, ATailSideOfGroupsFollowsTheOthers) {
    nat::native_block_desc_t b = nat::native_block(nat::native_format_t::s8);
    b.sides[1] = {nat::native_side_kind_t::scales, nat::native_scale_t::bf16,
            nat::native_place_t::block_tail, nat::native_side_order_t::by_group,
            32};
    const nat::native_geometry_t &g
            = nat::native_format(nat::native_format_t::s8).geometry;
    const size_t words = nat::native_block_words_bytes(b, g, 100);
    EXPECT_EQ(nat::native_block_side_offset(
                      b, g, nat::native_side_kind_t::col_sums, 100),
            words);
    EXPECT_EQ(nat::native_block_side_offset(
                      b, g, nat::native_side_kind_t::scales, 100),
            words + sizeof(int32_t) * b.cols);
    EXPECT_EQ(nat::native_block_desc_bytes(b, g, 100),
            words + sizeof(int32_t) * b.cols + 4 * 2 * b.cols);
    // In groups of 4 per column, a side holds whole quads of groups: G 3, 5
    // and 7 (K 96, 160, 224) take 4, 8 and 8 entries per column, and a side
    // after it starts past them.
    b.sides[1].order = nat::native_side_order_t::by_group_quad;
    for (const int K : {96, 128, 160, 224, 256}) {
        const size_t groups = static_cast<size_t>((K + 31) / 32);
        const size_t entries = (groups + 3) / 4 * 4;
        EXPECT_EQ(nat::native_side_entries(b.sides[1], K), entries) << K;
        EXPECT_EQ(nat::native_side_bytes(b.sides[1], K, b.cols),
                entries * 2 * b.cols)
                << K;
        nat::native_block_desc_t c = b;
        c.sides[0] = b.sides[1];
        c.sides[1] = b.sides[0];
        const size_t w = nat::native_block_words_bytes(c, g, K);
        EXPECT_EQ(nat::native_block_side_offset(
                          c, g, nat::native_side_kind_t::col_sums, K),
                w + entries * 2 * c.cols)
                << K;
        EXPECT_EQ(nat::native_block_desc_bytes(c, g, K),
                w + entries * 2 * c.cols + sizeof(int32_t) * c.cols)
                << K;
    }
}

// The side writer puts a block-tail side of the call's {G, N} table in its
// order, its entries past the groups and its columns from N on zero, where
// native_block_side_offset places it: by group, [G][cols]; in groups of 4,
// [G / 4][cols][4] of whole quads.
TEST(NativeBlock, TheSideWriterPutsTheCallsTableInItsOrder) {
    const int cols = nat::kNativeLayoutPackNr;
    for (const auto order : {nat::native_side_order_t::by_group,
                 nat::native_side_order_t::by_group_quad}) {
        const nat::native_side_t s {nat::native_side_kind_t::scales,
                nat::native_scale_t::bf16, nat::native_place_t::block_tail,
                order, 32};
        for (const int K : {32, 96, 160}) {
            const int G = (K + 31) / 32;
            const int N = cols + 5;
            std::vector<uint16_t> table(static_cast<size_t>(G) * N);
            for (size_t i = 0; i < table.size(); ++i)
                table[i] = static_cast<uint16_t>(i + 1);
            const size_t entries = nat::native_side_entries(s, K);
            for (const int nb : {0, 1}) {
                std::vector<uint16_t> out(entries * cols, 0xFFFF);
                nat::native_write_tail_side(s, K, N, cols, nb, table.data(),
                        reinterpret_cast<uint8_t *>(out.data()));
                for (size_t e = 0; e < entries; ++e)
                    for (int c = 0; c < cols; ++c) {
                        const int n = nb * cols + c;
                        const size_t at
                                = order == nat::native_side_order_t::by_group
                                ? e * cols + c
                                : (e / 4 * cols + c) * 4 + e % 4;
                        const uint16_t want = static_cast<int>(e) < G && n < N
                                ? table[e * N + n]
                                : 0;
                        EXPECT_EQ(out[at], want)
                                << "K=" << K << " block " << nb << " entry "
                                << e << " column " << c;
                    }
            }
        }
    }
}

// The block bytes the pack, the weight cache and the weight view take are
// the description's for every format, at every K (and so the layout's
// bytes): native_block_bytes follows native_block_desc_bytes.
TEST(NativeBlock, TheLayoutSizesAreTheDescriptions) {
    EXPECT_TRUE(nat::native_block_bytes_agree());
    for (const nat::native_format_desc_t &f : nat::kNativeFormats) {
        const nat::native_block_desc_t &b = nat::native_block(f.id);
        for (int K = 1; K <= 300; ++K) {
            const size_t desc = nat::native_block_desc_bytes(b, f.geometry, K);
            EXPECT_EQ(nat::native_block_bytes(
                              f.wei_dt, K, nat::kNativeLayoutPackNr),
                    desc)
                    << f.name << " K=" << K;
            EXPECT_EQ(nat::native_block_bytes(
                              b, f.geometry, K, nat::kNativeLayoutPackNr),
                    desc)
                    << f.name << " K=" << K;
            const int N = 3 * nat::kNativeLayoutPackNr - 7;
            EXPECT_EQ(nat::native_packed_bytes(
                              f.wei_dt, K, N, nat::kNativeLayoutPackNr),
                    (3 * desc + 63) / 64 * 64)
                    << f.name << " K=" << K;
        }
    }
    EXPECT_FALSE(nat::native_blocks_have_other_tail_sides());
}

// A side the blocks do not hold at their tail has no offset in them, and
// the view gives no pointer for it: the weight scales of s8 and s4, which
// the call gives.
TEST(NativeBlock, ASideOutsideTheBlockHasNoOffset) {
    for (const nat::native_format_t id :
            {nat::native_format_t::s8, nat::native_format_t::s4}) {
        const nat::native_format_desc_t &f = nat::native_format(id);
        const nat::native_block_desc_t &b = nat::native_block(id);
        EXPECT_EQ(nat::native_block_side_offset(
                          b, f.geometry, nat::native_side_kind_t::scales, 64),
                nat::kNativeNoTailSide)
                << f.name;
        EXPECT_EQ(nat::native_block_side_offset(b, f.geometry,
                          nat::native_side_kind_t::zero_points, 64),
                nat::kNativeNoTailSide)
                << f.name;
        std::vector<uint8_t> buffer(nat::native_block_bytes(
                f.wei_dt, 64, nat::kNativeLayoutPackNr));
        nat::native_weight_view_t v;
        v.base = buffer.data();
        v.wei_dt = f.wei_dt;
        v.K = 64;
        v.N = nat::kNativeLayoutPackNr;
        v.pack_nr = nat::kNativeLayoutPackNr;
        v.k_groups = nat::native_k_groups(f.wei_dt, 64);
        v.block_bytes = buffer.size();
        EXPECT_EQ(v.side(nat::native_side_kind_t::scales, 0), nullptr)
                << f.name;
        EXPECT_EQ(v.side(nat::native_side_kind_t::col_sums, 0) != nullptr,
                id == nat::native_format_t::s8)
                << f.name;
    }
}

// The encode policies write the bits of today's pack: nibbles of two planes
// plus 8, and elements as stored.
TEST(NativeEncode, ThePoliciesWriteTheLayoutsBits) {
    using nibbles = nat::native_encode<nat::native_encode_t::nibble_offset>;
    for (int lo = 0; lo < 16; ++lo)
        for (int hi = 0; hi < 16; ++hi) {
            const int w_lo = lo < 8 ? lo : lo - 16;
            const int w_hi = hi < 8 ? hi : hi - 16;
            EXPECT_EQ(nibbles::byte(static_cast<uint8_t>(lo),
                              static_cast<uint8_t>(hi)),
                    (w_lo + 8) | ((w_hi + 8) << 4))
                    << lo << " " << hi;
        }
    EXPECT_EQ(nibbles::byte(0, 0), nibbles::kByteOffset);
    // A sign-extended nibble is the same nibble.
    for (int lo = -8; lo < 8; ++lo)
        for (int hi = -8; hi < 8; ++hi)
            EXPECT_EQ(nibbles::byte(static_cast<uint8_t>(lo),
                              static_cast<uint8_t>(hi)),
                    nibbles::byte(static_cast<uint8_t>(lo & 0x0F),
                            static_cast<uint8_t>(hi & 0x0F)))
                    << lo << " " << hi;
    EXPECT_EQ(nat::native_encode<nat::native_encode_t::copy>::kOffset, 0);
    EXPECT_EQ(nat::native_encode_of<nat::native_format_t::s4>::kByteOffset,
            nibbles::kByteOffset);
    EXPECT_EQ(nat::native_encode_of<nat::native_format_t::s8>::kOffset, 0);
}

// The pack's entry with the tables of the block-tail sides writes today's
// layouts as the entry without them: no format of today holds such a side.
TEST(NativeBlock, ThePackWithSideTablesWritesTodaysLayouts) {
    if (!nat::native_hw().base_isa) GTEST_SKIP() << "no native pack here";
    const int K = 70, N = 45, pack_nr = nat::kNativeLayoutPackNr;
    std::vector<uint8_t> weight(static_cast<size_t>(K) * N * 4);
    for (size_t i = 0; i < weight.size(); ++i)
        weight[i] = static_cast<uint8_t>(i * 37 + 11);
    for (const nat::native_format_desc_t &f : nat::kNativeFormats) {
        const size_t bytes = nat::native_packed_bytes(f.wei_dt, K, N, pack_nr);
        for (const bool transB : {false, true}) {
            std::vector<uint8_t> a(bytes, 0), b(bytes, 0);
            const int ldb = transB ? K : N;
            ASSERT_EQ(nat::native_pack_weight(f.wei_dt, weight.data(), K, N,
                              ldb, pack_nr, transB, a.data(), 1),
                    zendnnl::error_handling::status_t::success);
            ASSERT_EQ(nat::native_pack_weight(f.wei_dt, weight.data(), K, N,
                              ldb, pack_nr, transB, nat::native_pack_sides_t {},
                              b.data(), 1),
                    zendnnl::error_handling::status_t::success);
            EXPECT_EQ(a, b) << f.name << " transB " << transB;
        }
    }
}

TEST(NativeBlock, NameTablesHoldEveryValue) {
    EXPECT_STREQ(nat::kNativeSideKindNames[static_cast<int>(
                         nat::native_side_kind_t::col_sums)],
            "col_sums");
    EXPECT_STREQ(nat::kNativeSideKindNames[static_cast<int>(
                         nat::native_side_kind_t::zero_points)],
            "zero_points");
    EXPECT_STREQ(nat::kNativeSideOrderNames[static_cast<int>(
                         nat::native_side_order_t::by_group_quad)],
            "by_group_quad");
}

} // namespace
