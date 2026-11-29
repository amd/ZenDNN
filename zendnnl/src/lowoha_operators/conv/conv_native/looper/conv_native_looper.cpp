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

#include "lowoha_operators/conv/conv_native/looper/conv_native_looper.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <omp.h>
#include <vector>
#include "common/zendnnl_compat.hpp"
#include "lowoha_operators/conv/conv_native/kernel/conv_native_kernels.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/bf16/bf16_brgemm_ukernel.hpp"
#include "lowoha_operators/matmul/matmul_native/brgemm/kernel/int8/native_int8_ukernel.hpp"

namespace zendnnl {
namespace lowoha {
namespace conv {
namespace native {

namespace {

int64_t ceil_div(int64_t a, int64_t b) {
    return a / b + (a % b != 0);
}

/// Storage of whole 64-byte lines: a thread's scratch never shares a cache
/// line with another thread's. Small heap objects of one size can otherwise
/// sit side by side for different threads (tcmalloc hands them out so),
/// and the tap lists every tile rewrites then bounce between cores.
template <typename T>
struct line_allocator {
    using value_type = T;
    line_allocator() = default;
    template <typename U>
    line_allocator(const line_allocator<U> &) {}
    T *allocate(size_t n) {
        const size_t bytes = (n * sizeof(T) + 63) / 64 * 64;
        void *p = zendnnl_aligned_alloc(64, bytes > 0 ? bytes : 64);
        if (p == nullptr) throw std::bad_alloc();
        return static_cast<T *>(p);
    }
    void deallocate(T *p, size_t) { zendnnl_aligned_free(p); }
    template <typename U>
    bool operator==(const line_allocator<U> &) const {
        return true;
    }
    template <typename U>
    bool operator!=(const line_allocator<U> &) const {
        return false;
    }
};

template <typename T>
using line_vector = std::vector<T, line_allocator<T>>;

struct span_t {
    int64_t lo = 0;
    int64_t hi = 0;
    bool operator==(const span_t &o) const { return lo == o.lo && hi == o.hi; }
};

/// The taps k < ext of a filter of dilation d whose input index o * s - pad
/// + k * d lies in [0, in).
span_t valid_taps(
        int64_t o, int64_t s, int64_t pad, int64_t d, int64_t ext, int64_t in) {
    const int64_t start = o * s - pad;
    int64_t lo = start >= 0 ? 0 : (-start + d - 1) / d;
    int64_t hi = start > in - 1 ? 0 : (in - 1 - start) / d + 1;
    lo = std::min(lo, ext);
    hi = std::max(lo, std::min(hi, ext));
    return {lo, hi};
}

/// Output columns [ow_lo, ow_hi), whose taps along the width are kw.
struct segment_t {
    int64_t ow_lo;
    int64_t ow_hi;
    span_t kw;
};

/// Rows [r0, r1) of p's staged input (images of ihs x iws pixels of ic_pad
/// elements): the padding and the channels past IC hold pad.
template <typename T>
void stage_rows(const conv_problem_t &p, const T *src, T *dst, int64_t ihs,
        int64_t iws, T pad, int64_t r0, int64_t r1) {
    const int64_t cp = p.ic_pad;
    // The staged columns of input columns 0 .. IW - 1.
    const int64_t x0 = std::min<int64_t>(p.pl, iws);
    const int64_t x1 = std::clamp<int64_t>(p.pl + p.iw, x0, iws);
    for (int64_t r = r0; r < r1; ++r) {
        const int64_t n = r / ihs;
        const int64_t ih = r % ihs - p.pt;
        T *row = dst + r * iws * cp;
        if (ih < 0 || ih >= p.ih) {
            std::fill(row, row + iws * cp, pad);
            continue;
        }
        std::fill(row, row + x0 * cp, pad);
        std::fill(row + x1 * cp, row + iws * cp, pad);
        const T *in = src + ((n * p.ih + ih) * p.iw + (x0 - p.pl)) * p.ic;
        T *out = row + x0 * cp;
        if (cp == p.ic) {
            std::memcpy(out, in, (x1 - x0) * cp * sizeof(T));
        } else if (sizeof(T) == 1 && p.ic == 3 && cp == 4) {
            const auto *s = reinterpret_cast<const uint8_t *>(in);
            const uint32_t hi = static_cast<uint32_t>(pad) << 24;
            for (int64_t x = 0; x < x1 - x0; ++x, s += 3) {
                const uint32_t v = s[0] | (uint32_t(s[1]) << 8)
                        | (uint32_t(s[2]) << 16) | hi;
                std::memcpy(out + x * 4, &v, 4);
            }
        } else {
            for (int64_t x = 0; x < x1 - x0; ++x) {
                std::memcpy(out + x * cp, in + x * p.ic, p.ic * sizeof(T));
                std::fill(out + x * cp + p.ic, out + (x + 1) * cp, pad);
            }
        }
    }
}

/// stage_rows of an f32 input, quantized on the way (conv_quantize_pixels).
void stage_rows_f32(const conv_problem_t &p, const float *src, uint8_t *dst,
        int64_t ihs, int64_t iws, int32_t zp, float inv, int64_t r0,
        int64_t r1) {
    const int64_t cp = p.ic_pad;
    const uint8_t pad = static_cast<uint8_t>(zp);
    const int64_t x0 = std::min<int64_t>(p.pl, iws);
    const int64_t x1 = std::clamp<int64_t>(p.pl + p.iw, x0, iws);
    for (int64_t r = r0; r < r1; ++r) {
        const int64_t n = r / ihs;
        const int64_t ih = r % ihs - p.pt;
        uint8_t *row = dst + r * iws * cp;
        if (ih < 0 || ih >= p.ih) {
            std::fill(row, row + iws * cp, pad);
            continue;
        }
        std::fill(row, row + x0 * cp, pad);
        std::fill(row + x1 * cp, row + iws * cp, pad);
        conv_quantize_pixels(
                src + ((n * p.ih + ih) * p.iw + (x0 - p.pl)) * p.ic, x1 - x0,
                static_cast<int>(p.ic), static_cast<int>(cp), row + x0 * cp,
                inv, zp, p.src_signed);
    }
}

/// n per-channel values of buff (f32 or bf16) into out; per tensor (not
/// per_channel), its one value n times.
void read_channels(const void *buff, data_type_t dt, bool per_channel,
        int64_t n, float *out) {
    const auto at = [&](int64_t i) {
        return dt == data_type_t::bf16
                ? bfloat16_t::bf16_to_f32_val(
                          static_cast<const int16_t *>(buff)[i])
                : static_cast<const float *>(buff)[i];
    };
    if (buff == nullptr) {
        std::fill(out, out + n, 1.0f);
    } else if (!per_channel) {
        std::fill(out, out + n, at(0));
    } else if (dt == data_type_t::bf16) {
        for (int64_t c = 0; c < n; ++c)
            out[c] = at(c);
    } else {
        std::memcpy(out, buff, static_cast<size_t>(n) * sizeof(float));
    }
}

/// One run of a unit: m pixels whose source rows are lda elements apart, in
/// kernel tiles of mr; its taps' sources from ap[a0], the tap list of its
/// class and its border class (-1: every tap); its outputs at elements
/// (pix0 + j) * ldd + col, or with pix_at at least 0 those of the pixels
/// from run_pix[pix_at] (-1: computed, not stored).
struct run_t {
    int m;
    int mr;
    int list;
    int64_t cls;
    int64_t a0;
    int64_t lda;
    int64_t pix0;
    int64_t pix_at;
    int64_t ldd;
    int64_t col;
};

/// The lists a thread keeps between calls: as the calling thread, the taps
/// of each row and column class; as a thread of a call, its tile scratch
/// and per-channel factors.
struct thread_lists_t {
    line_vector<span_t> khs;
    line_vector<int> row_class;
    line_vector<segment_t> segs;
    line_vector<char> full;
    line_vector<const void *> ap, bp;
    line_vector<int64_t> list_off;
    line_vector<int> list_n;
    line_vector<run_t> runs;
    line_vector<int64_t> run_pix;
    line_vector<int32_t> cls_sums;
    line_vector<float> wscale, scale, bias;
};

/// Reached through a trivially destructible pointer, freed by an owner at
/// the thread's exit: a call from an exit hook, after the thread's other
/// thread-local objects are destroyed, takes new lists.
thread_local thread_lists_t *t_lists = nullptr;

struct lists_owner_t {
    ~lists_owner_t() {
        delete t_lists;
        t_lists = nullptr;
    }
};

thread_lists_t &thread_lists() {
    static thread_local lists_owner_t owner;
    (void)owner;
    if (t_lists == nullptr) t_lists = new thread_lists_t;
    return *t_lists;
}

} // namespace

status_t conv_native_execute(const conv_problem_t &p, const conv_plan_t &plan,
        const conv_exec_args_t &a) {
    const bool int8 = p.family == conv_family_t::int8;
    const conv_pack_geom_t &g = a.w.g;
    const int64_t elem = int8 ? 1 : 2;
    const int threads = std::max(1, plan.threads);
    const bool fuse = a.fused != nullptr;

    // The source the tiles read: the input, or its staged copy.
    const uint8_t *src = static_cast<const uint8_t *>(a.src);
    int64_t sih = p.ih, siw = p.iw, ics = p.ic, spt = p.pt, spl = p.pl;
    void *stage = nullptr;
    if (plan.staged) {
        sih = conv_staged_rows(p);
        siw = conv_staged_cols(p);
        ics = p.ic_pad;
        spt = spl = 0;
        stage = conv_kept_buffer(conv_kept_t::staged_input,
                static_cast<size_t>(p.n * sih * siw * ics * elem));
        if (stage == nullptr) return status_t::failure;
        src = static_cast<const uint8_t *>(stage);
    }

    // rows: the taps along the height of each output row, and the runs of
    // output columns of the same taps along the width; a tile takes one row
    // class and one run, so all its pixels read the same taps. Kept per
    // calling thread between calls; the threads of the call read the
    // calling thread's through these references.
    thread_lists_t &caller = thread_lists();
    line_vector<span_t> &khs = caller.khs;
    line_vector<int> &row_class = caller.row_class;
    line_vector<segment_t> &segs = caller.segs;
    line_vector<char> &full = caller.full;
    khs.clear();
    segs.clear();
    row_class.assign(static_cast<size_t>(p.oh), 0);
    if (plan.mode == conv_mode_t::rows) {
        for (int64_t oh = 0; oh < p.oh; ++oh) {
            const span_t sp = plan.staged
                    ? span_t {0, p.kh}
                    : valid_taps(oh, p.sh, spt, p.dh, p.kh, sih);
            auto it = std::find(khs.begin(), khs.end(), sp);
            row_class[oh] = static_cast<int>(it - khs.begin());
            if (it == khs.end()) khs.push_back(sp);
        }
        for (int64_t ow = 0; ow < p.ow; ++ow) {
            const span_t sp = plan.staged
                    ? span_t {0, p.kw}
                    : valid_taps(ow, p.sw, spl, p.dw, p.kw, siw);
            if (!segs.empty() && segs.back().kw == sp)
                segs.back().ow_hi = ow + 1;
            else
                segs.push_back({ow, ow + 1, sp});
        }
    } else {
        khs.push_back({0, p.kh});
        segs.push_back({0, p.ow, {0, p.kw}});
    }
    const int64_t nseg = static_cast<int64_t>(segs.size());
    const int64_t ncls = static_cast<int64_t>(khs.size()) * nseg;

    // Whether each class takes every tap: int8 tiles of another class take
    // the column sums of the taps they read (class_sums, in the threads).
    full.resize(static_cast<size_t>(ncls));
    for (int64_t c = 0; c < ncls; ++c)
        full[c] = khs[c / nseg] == span_t {0, p.kh}
                && segs[c % nseg].kw == span_t {0, p.kw};

    const int64_t ocb = g.blocks;
    const int64_t G = std::max<int64_t>(1, plan.oc_blocks);
    const int64_t m_all = p.n * p.oh * p.ow;
    const int64_t m_img = conv_flat_pixels(p);
    const int64_t chunks = std::max<int64_t>(1, plan.row_chunks);
    const int64_t rg = plan.mode == conv_mode_t::rows
            ? std::clamp<int64_t>(plan.row_group, 1, p.oh)
            : 1;
    const int64_t groups = ceil_div(p.oh, rg);
    const int64_t cp = std::max<int64_t>(1, plan.chunk_pixels);
    const int64_t img_chunks = ceil_div(m_img, cp);
    const int64_t items = plan.mode == conv_mode_t::gemm
            ? ceil_div(m_all, cp)
            : (plan.mode == conv_mode_t::flat ? p.n * img_chunks
                                              : p.n * groups * chunks);
    // Columns per tile: 64 (two blocks) on the batch-reduce kernels only.
    const int nr = plan.kernel == conv_kernel_kind_t::brgemm && plan.nr == 64
            ? 64
            : 32;
    const int mr_max
            = std::clamp(plan.mr, 1, nr == 64 ? kConvMaxMrWide : kConvMaxMr);
    // Pairs of blocks, not blocks, are what the threads and chunks share at
    // nr 64, so that each tile takes two.
    const int64_t pair = nr / kConvBlockN;
    const int32_t zp_eff = a.src_zp + (p.src_signed ? 128 : 0);
    const int64_t lda = (plan.mode == conv_mode_t::rows ? p.sw : 1) * ics;
    const int64_t img_elems = sih * siw * ics;

#pragma omp parallel num_threads(threads)
    {
        const int64_t T = omp_get_num_threads();
        const int64_t tid = omp_get_thread_num();
        if (plan.staged) {
            const int64_t rows = p.n * sih;
            const int64_t r0 = rows * tid / T, r1 = rows * (tid + 1) / T;
            if (int8 && a.src_f32)
                stage_rows_f32(p, static_cast<const float *>(a.src),
                        static_cast<uint8_t *>(stage), sih, siw, a.src_zp,
                        a.src_inv_scale, r0, r1);
            else if (int8)
                stage_rows(p, static_cast<const uint8_t *>(a.src),
                        static_cast<uint8_t *>(stage), sih, siw,
                        static_cast<uint8_t>(a.src_zp), r0, r1);
            else
                stage_rows(p, static_cast<const uint16_t *>(a.src),
                        static_cast<uint16_t *>(stage), sih, siw, uint16_t {0},
                        r0, r1);
#pragma omp barrier
        }
        // The thread grid: oc_threads shares of the blocks by T / oc_threads
        // contiguous shares of the items, neighbouring threads on one region.
        int64_t tgs = std::clamp<int64_t>(plan.oc_threads, 1, T);
        if (T % tgs != 0) tgs = 1;
        const int64_t tps = T / tgs;
        const int64_t units_b = ceil_div(ocb, pair);
        const int64_t tb0 = std::min(ocb, (tid % tgs) * units_b / tgs * pair);
        const int64_t tb1
                = std::min(ocb, (tid % tgs + 1) * units_b / tgs * pair);
        const int64_t i0 = (tid / tgs) * items / tps;
        const int64_t i1 = (tid / tgs + 1) * items / tps;
        // gemm: the thread's own pixels, an equal share of all (to a pixel),
        // in chunks of cp; whole chunks of cp across the threads would leave
        // some a chunk more than others.
        const int64_t px0 = (tid / tgs) * m_all / tps;
        const int64_t px1 = (tid / tgs + 1) * m_all / tps;
        const int64_t g_items = ceil_div(px1 - px0, cp);
        // A private copy of the chain each tile's finish reads: the calling
        // thread's stack, where it lives, is written all through the call.
        alignas(64) conv_fused_epi_t fused_local {};
        if (fuse) fused_local = *a.fused;
        alignas(64) float ctile[kConvMaxMr * kConvBlockN];
        alignas(64) int32_t ptile[kConvMaxMr * kConvBlockN];
        int64_t tpix[kConvMaxMr];
        int32_t zps[kConvMaxMr];
        float sscales[kConvMaxMr];
        std::fill(zps, zps + kConvMaxMr, zp_eff);
        std::fill(sscales, sscales + kConvMaxMr, a.src_scale);
        // Kept per thread between calls. The tap list of each class: each
        // tap's segment in block 0, which a call moves to its block, and,
        // for the runs being added, the taps' element offsets from tap (0, 0)
        // of a pixel; the runs, each with its taps' sources, and the output
        // pixels of the runs whose pixels are not consecutive.
        thread_lists_t &mine = thread_lists();
        line_vector<const void *> &ap = mine.ap, &bp = mine.bp;
        line_vector<int64_t> &list_off = mine.list_off;
        line_vector<int> &list_n = mine.list_n;
        line_vector<run_t> &runs = mine.runs;
        line_vector<int64_t> &run_pix = mine.run_pix;
        // int8: the column sums of the taps of each class, for the blocks
        // [cls_b0, cls_b1) of the thread's current group.
        line_vector<int32_t> &cls_sums = mine.cls_sums;
        int64_t cls_b0 = -1, cls_b1 = -1;
        const auto class_sums = [&](int64_t cls, int64_t b, int64_t b0,
                                        int64_t b1) -> const int32_t * {
            if (cls < 0 || full[cls]) return a.w.total_sums(b);
            const int64_t nb = b1 - b0;
            if (cls_b0 != b0 || cls_b1 != b1) {
                cls_sums.assign(
                        static_cast<size_t>(ncls * nb * kConvBlockN), 0);
                for (int64_t c = 0; c < ncls; ++c) {
                    if (full[c]) continue;
                    const span_t kh = khs[c / nseg];
                    const span_t kw = segs[c % nseg].kw;
                    for (int64_t j = 0; j < nb; ++j) {
                        int32_t *d = &cls_sums[(c * nb + j) * kConvBlockN];
                        for (int64_t y = kh.lo; y < kh.hi; ++y)
                            for (int64_t x = kw.lo; x < kw.hi; ++x) {
                                if (g.fold_kw && x > kw.lo) break;
                                const int32_t *t = a.w.tap_sums(
                                        b0 + j, g.fold_kw ? y : y * p.kw + x);
                                for (int64_t n = 0; n < kConvBlockN; ++n)
                                    d[n] += t[n];
                            }
                    }
                }
                cls_b0 = b0;
                cls_b1 = b1;
            }
            return &cls_sums[(cls * nb + (b - b0)) * kConvBlockN];
        };
        const int64_t unit_b0 = tb0, unit_b1 = tb1;
        // The thread's per-channel factors, of its blocks [tb0, tb1).
        line_vector<float> &t_wscale = mine.wscale, &t_scale = mine.scale,
                           &t_bias = mine.bias;
        {
            const conv_channels_t &ch = a.ch;
            const int64_t c0 = tb0 * kConvBlockN;
            const size_t nch = static_cast<size_t>((tb1 - tb0) * kConvBlockN);
            const int64_t n = std::clamp<int64_t>(
                    p.oc - c0, 0, static_cast<int64_t>(nch));
            t_wscale.assign(nch, 0.0f);
            t_bias.assign(nch, 0.0f);
            if (int8) {
                const bool per_c = ch.wei_per_channel;
                const size_t bytes
                        = ch.wei_scale_dt == data_type_t::bf16 ? 2 : 4;
                read_channels(ch.wei_scale == nullptr || !per_c
                                ? ch.wei_scale
                                : static_cast<const char *>(ch.wei_scale)
                                        + c0 * bytes,
                        ch.wei_scale_dt, per_c, n, t_wscale.data());
                t_scale.resize(nch);
                const float s = a.src_scale * ch.inv;
                for (size_t c = 0; c < nch; ++c)
                    t_scale[c] = t_wscale[c] * s;
            }
            if (ch.bias != nullptr) {
                const size_t bytes = ch.bias_dt == data_type_t::bf16 ? 2 : 4;
                read_channels(static_cast<const char *>(ch.bias) + c0 * bytes,
                        ch.bias_dt, true, n, t_bias.data());
            }
            for (int64_t c = 0; c < n; ++c)
                t_bias[c] = (t_bias[c] - ch.shift) * ch.inv;
        }
        bp.resize(static_cast<size_t>(ncls * g.taps));
        list_off.resize(static_cast<size_t>(g.taps));
        list_n.resize(static_cast<size_t>(ncls));

        const auto fill_list
                = [&](int64_t c, span_t kh, span_t kw, int64_t row0) {
            int n = 0;
            int64_t *off = list_off.data();
            const void **seg = &bp[c * g.taps];
            for (int64_t y = kh.lo; y < kh.hi; ++y) {
                const int64_t row = (row0 + y * p.dh) * siw;
                if (g.fold_kw) {
                    off[n] = row * ics;
                    seg[n++] = a.w.tap(0, y);
                    continue;
                }
                for (int64_t x = kw.lo; x < kw.hi; ++x) {
                    off[n] = (row + x * p.dw) * ics;
                    seg[n++] = a.w.tap(0, y * p.kw + x);
                }
            }
            list_n[c] = n;
        };
        // The batch-reduce kernels with a fused chain take a range of pixels
        // in one run, which they tile; the others one tile.
        const bool long_runs
                = fuse && plan.kernel == conv_kernel_kind_t::brgemm;
        // Adds r, whose tap (0, 0) of its first pixel is at source element
        // aoff, over the taps fill_list last listed (its class's).
        const auto push_run = [&](run_t &r, int64_t aoff) {
            r.mr = conv_run_mr(r.m, mr_max);
            r.a0 = static_cast<int64_t>(runs.size()) * g.taps;
            if (ap.size() < static_cast<size_t>(r.a0 + g.taps))
                ap.resize(static_cast<size_t>(r.a0 + g.taps));
            for (int t = 0; t < list_n[r.list]; ++t)
                ap[r.a0 + t] = src + (aoff + list_off[t]) * elem;
            runs.push_back(r);
        };
        // Runs balanced over the pixels [lo, hi) of a row (or a chunk), of
        // every pixel or of tiles of up to mr_max; place sets a run's pixels
        // and returns the source element offset of tap (0, 0) of its first.
        const auto add_runs = [&](int64_t lo, int64_t hi, int64_t c,
                                      int64_t cls, auto &&place) {
            const int64_t len = hi - lo;
            const int64_t n = long_runs ? 1 : ceil_div(len, mr_max);
            for (int64_t i = 0; i < n; ++i) {
                run_t r;
                const int64_t t0 = lo + i * len / n;
                r.m = static_cast<int>(lo + (i + 1) * len / n - t0);
                r.list = static_cast<int>(c);
                r.cls = cls;
                r.lda = lda;
                r.pix0 = 0;
                r.pix_at = -1;
                r.ldd = p.oc;
                r.col = 0;
                push_run(r, place(r, t0));
            }
        };

        // The run r over nb blocks (1, or 2 at nr 64) from block b.
        const auto run_call = [&](const run_t &r, int64_t b, int nb) {
            const int ntaps = list_n[r.list];
            const void *const *as = &ap[r.a0];
            const void *const *bs = &bp[r.list * g.taps];
            const int m = r.m;
            const int width = nb * static_cast<int>(kConvBlockN);
            const int ncols = static_cast<int>(
                    std::min<int64_t>(width, p.oc - b * kConvBlockN));
            const int64_t tc = (b - tb0) * kConvBlockN;
            const float *bias = a.ch.kernel_bias ? &t_bias[tc] : nullptr;
            const int32_t *csum
                    = int8 ? class_sums(r.cls, b, unit_b0, unit_b1) : nullptr;
            const int32_t *csum2 = int8 && nb == 2
                    ? class_sums(r.cls, b + 1, unit_b0, unit_b1)
                    : nullptr;
            const int64_t *pix = r.pix_at >= 0 ? &run_pix[r.pix_at] : nullptr;
            const int64_t b_bytes = b * g.block_bytes;
            conv_tile_out_t out;
            if (fuse) {
                out.fused = &fused_local;
                out.pix = pix;
                out.pix0 = r.pix0;
                out.ldd = r.ldd;
                out.col0 = r.col + b * kConvBlockN;
                out.ncols = ncols;
            } else {
                out.C = ctile;
                out.ldc = width;
            }
            if (plan.kernel == conv_kernel_kind_t::brgemm) {
                if (int8) {
                    conv_int8_kargs_t k;
                    k.a = reinterpret_cast<const uint8_t *const *>(as);
                    k.b = reinterpret_cast<const int8_t *const *>(bs);
                    k.ntaps = ntaps;
                    k.m = m;
                    k.lda = r.lda;
                    k.b_shift = b_bytes;
                    k.k_quads = static_cast<int>(g.k_groups);
                    k.b_second = g.block_bytes;
                    k.col_sum = csum;
                    k.col_sum2 = csum2;
                    k.zp = zp_eff;
                    k.scale = &t_scale[tc];
                    k.bias = bias;
                    k.out = out;
                    select_conv_int8_kernel(r.mr, width, p.src_signed)(k);
                } else {
                    conv_bf16_kargs_t k;
                    k.a = reinterpret_cast<const uint16_t *const *>(as);
                    k.b = reinterpret_cast<const uint16_t *const *>(bs);
                    k.ntaps = ntaps;
                    k.m = m;
                    k.lda = r.lda;
                    k.b_shift = b_bytes / 2;
                    k.k_pairs = static_cast<int>(g.k_groups);
                    k.b_second = g.block_bytes / 2;
                    k.bias = bias;
                    k.out = out;
                    select_conv_bf16_kernel(r.mr, width)(k);
                }
            } else if (ntaps == 0) {
                for (int i = 0; i < m; ++i)
                    for (int64_t n = 0; n < kConvBlockN; ++n)
                        ctile[i * kConvBlockN + n] = bias ? bias[n] : 0.0f;
            } else if (int8) {
                matmul::native::native_int8_ukernel_args_t k;
                k.lda = static_cast<int>(lda);
                k.b_second = 64;
                k.b_stride = static_cast<int>(kConvGroupBytes);
                k.k_quads = static_cast<int>(g.k_groups);
                k.col_sum = csum;
                k.zp = zps;
                k.src_scale = sscales;
                k.wei_scale = &t_wscale[tc];
                k.bias = bias;
                k.C = ctile;
                k.ldc = kConvBlockN;
                k.partial = ntaps > 1 ? ptile : nullptr;
                const auto fn = matmul::native::select_native_int8_ukernel(
                        matmul::native::native_format_t::s8, m, 2,
                        p.src_signed);
                for (int t = 0; t < ntaps; ++t) {
                    k.A = static_cast<const uint8_t *>(as[t]);
                    k.B = static_cast<const int8_t *>(bs[t]) + b_bytes;
                    k.first_pass = t == 0;
                    k.last_pass = t == ntaps - 1;
                    fn(k);
                }
            } else {
                const auto fn
                        = matmul::native::select_bf16_brgemm_tall_kernel(m, 32);
                const int K = static_cast<int>(g.k_tap);
                for (int t = 0; t < ntaps; ++t)
                    fn(static_cast<const uint16_t *>(as[t]),
                            static_cast<int>(lda),
                            static_cast<const uint16_t *>(bs[t]) + b_bytes / 2,
                            static_cast<int>(kConvBlockN * 2), ctile,
                            kConvBlockN, K, K, t == 0 ? 0.0f : 1.0f,
                            t == ntaps - 1 ? bias : nullptr,
                            matmul::native::fused_postop_t::none, nullptr, 0);
            }
            if (!fuse) {
                if (pix == nullptr) {
                    for (int j = 0; j < m; ++j)
                        tpix[j] = r.pix0 + j;
                    pix = tpix;
                }
                conv_epilogue_tile(
                        *a.epi, ctile, out.ldc, m, pix, b * kConvBlockN, ncols);
            }
        };

        const bool gemm = plan.mode == conv_mode_t::gemm;
        const int64_t r0 = gemm ? 0 : i0;
        const int64_t r1 = gemm ? g_items : i1;
        for (int64_t b0 = tb0; b0 < tb1; b0 += G)
            for (int64_t r = r0; r < r1; ++r) {
                const int64_t b1 = std::min(tb1, b0 + G);
                runs.clear();
                run_pix.clear();
                if (gemm) {
                    fill_list(0, {0, 1}, {0, 1}, 0);
                    const int64_t p0 = px0 + r * cp;
                    const int64_t p1 = std::min(px1, p0 + cp);
                    add_runs(p0, p1, 0, -1, [&](run_t &u, int64_t t0) {
                        u.pix0 = t0;
                        return t0 * ics;
                    });
                } else if (plan.mode == conv_mode_t::flat) {
                    const int64_t img = r / img_chunks;
                    const int64_t p0 = (r % img_chunks) * cp;
                    const int64_t p1 = std::min(m_img, p0 + cp);
                    fill_list(0, {0, p.kh}, {0, p.kw}, 0);
                    add_runs(p0, p1, 0, -1, [&](run_t &u, int64_t t0) {
                        u.pix_at = static_cast<int64_t>(run_pix.size());
                        for (int j = 0; j < u.m; ++j) {
                            const int64_t q = t0 + j;
                            const int64_t oh = q / siw, ow = q % siw;
                            run_pix.push_back(ow < p.ow
                                            ? (img * p.oh + oh) * p.ow + ow
                                            : -1);
                        }
                        return img * img_elems + t0 * ics;
                    });
                } else {
                    const int64_t img = r / (groups * chunks);
                    const int64_t rem = r % (groups * chunks);
                    const int64_t grp = rem / chunks;
                    const int64_t chunk = rem % chunks;
                    const int64_t oh_lo = grp * p.oh / groups;
                    const int64_t oh_hi = (grp + 1) * p.oh / groups;
                    const int64_t ow_a = chunk * p.ow / chunks;
                    const int64_t ow_b = (chunk + 1) * p.ow / chunks;
                    for (int64_t si = 0; si < nseg; ++si) {
                        const int64_t lo = std::max(segs[si].ow_lo, ow_a);
                        const int64_t hi = std::min(segs[si].ow_hi, ow_b);
                        if (lo >= hi) continue;
                        if (long_runs
                                && hi - lo < std::min<int64_t>(
                                           oh_hi - oh_lo, mr_max)) {
                            // Each column down the group's rows of one class.
                            for (int64_t oh = oh_lo; oh < oh_hi;) {
                                const int rc = row_class[oh];
                                int64_t oe = oh + 1;
                                while (oe < oh_hi && row_class[oe] == rc)
                                    ++oe;
                                const int64_t c = rc * nseg + si;
                                fill_list(c, khs[rc], segs[si].kw,
                                        oh * p.sh - spt);
                                for (int64_t ow = lo; ow < hi; ++ow) {
                                    run_t u;
                                    u.m = static_cast<int>(oe - oh);
                                    u.list = static_cast<int>(c);
                                    u.cls = c;
                                    u.lda = p.sh * siw * ics;
                                    u.pix0 = img * p.oh + oh;
                                    u.pix_at = -1;
                                    u.ldd = p.ow * p.oc;
                                    u.col = ow * p.oc;
                                    push_run(u,
                                            img * img_elems
                                                    + (ow * p.sw - spl) * ics);
                                }
                                oh = oe;
                            }
                            continue;
                        }
                        for (int64_t oh = oh_lo; oh < oh_hi; ++oh) {
                            const int rc = row_class[oh];
                            const int64_t c = rc * nseg + si;
                            fill_list(c, khs[rc], segs[si].kw, oh * p.sh - spt);
                            add_runs(lo, hi, c, c, [&](run_t &u, int64_t t0) {
                                u.pix0 = (img * p.oh + oh) * p.ow + t0;
                                return img * img_elems
                                        + (t0 * p.sw - spl) * ics;
                            });
                        }
                    }
                }
                // Blocks in runs of nr columns: pairs at nr 64, the last
                // block of an odd count alone.
                const auto nb_at = [&](int64_t b) {
                    return pair == 2 && b + 1 < b1 ? 2 : 1;
                };
                if (plan.tiles_outer) {
                    for (const run_t &u : runs)
                        for (int64_t b = b0; b < b1; b += nb_at(b))
                            run_call(u, b, nb_at(b));
                } else {
                    for (int64_t b = b0; b < b1; b += nb_at(b))
                        for (const run_t &u : runs)
                            run_call(u, b, nb_at(b));
                }
            }
    }
    return status_t::success;
}

} // namespace native
} // namespace conv
} // namespace lowoha
} // namespace zendnnl
