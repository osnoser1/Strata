// src/kernels/cpu/iq_avx512.cpp - plan v0.3 P6: the i-quant expert rows in 512-bit lanes, several tokens at once.
//
// ggml-cpu's x86 dot products for these formats are AVX2 and single-token: every token re-decodes the weights
// and a sign is applied with five instructions per 32 values.  Here 64 values are decoded once (8 or 16 grid
// lookups, one 64-bit sign mask, one vector of scales) and every token applies them with a masked subtract, a
// `maddubs` and a `madd`.  The arithmetic is ggml's (ggml-cpu/quants.c, the `_generic` references): integer sums
// per block, times d_x * d_y * the format's constant - only the order of the float additions differs.
//
// Formats: IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ3_S (21), IQ2_S (22).  IQ1_M stays on ggml-cpu (no shipped
// model has IQ1_M expert rows: the 'Coder IQ1_M' pack's gate/up are IQ2_S / IQ3_XXS / IQ3_S).
#include "strata/kernels/cpu/iq_avx512.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::kernels::cpu {
namespace {

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }
inline uint32_t u32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint16_t u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint64_t u64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }

// E-2: the IQ3 grids by one AVX-512 gather (the same words, the same results) - measured 3-5% SLOWER than the scalar
// lookups on a Ryzen 5 7600 (Zen 4 gathers are microcoded), so opt-in: STRATA_IQ_GATHER=1
// 0.2.5: DEFAULT on where gathers are fast (Intel server and HEDT cores with AVX-512: cpu_gather_fast), off on Zen 4 (microcoded);
// STRATA_IQ_GATHER=1 / 0 force it either way.  The same words are loaded, so the results are bit for bit the scalar decode's.
const bool gather = [] {
    const char* v = std::getenv("STRATA_IQ_GATHER");
    return v != nullptr && v[0] != '\0' ? std::atoi(v) != 0 : cpu_gather_fast();
}();
// FmtX (the VPOPCNTDQ sign masks) for the 2+ token gate/up rows was measured on a Ryzen 9 9950X only, so it is the default
// on a Zen 5 desktop (cpu_zen5_desktop); other CPUs keep the previous code, the same bits.
const bool zen5 = cpu_zen5_desktop();
// the grid lookups by one 64-bit gather of eight entries (IQ2_XXS / IQ2_XS / IQ2_S): `idx` = eight 32-bit indices
inline __m512i gather64(__m256i idx, const void* grid) { return _mm512_i32gather_epi64(idx, grid, 8); }
// E-2: software prefetch distance in bytes (STRATA_IQ_PREFETCH; 0 = off): -2-3% gate/up time on IQ3_S decode
// (the rows are read at ~30 GB/s by 6 cores, near what DDR5 with 4 KB pages gives: the pool is memory-bound)
const int prefetch_ahead = [] {
    const char* v = std::getenv("STRATA_IQ_PREFETCH");
    return v ? std::atoi(v) : 2048;
}();

// lanes 0-7 -> s0, 8-15 -> s1, 16-23 -> s2, 24-31 -> s3 (int16 lanes of a maddubs result: two values each)
inline __m512i scales4(int s0, int s1, int s2, int s3) {
    const __m512i idx = _mm512_set_epi16(3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1,
                                         0, 0, 0, 0, 0, 0, 0, 0);
    const uint64_t packed = (uint64_t) (uint16_t) s0 | ((uint64_t) (uint16_t) s1 << 16) |
                            ((uint64_t) (uint16_t) s2 << 32) | ((uint64_t) (uint16_t) s3 << 48);
    return _mm512_permutexvar_epi16(idx, _mm512_set1_epi64((long long) packed));
}

// Fast 2-scale broadcast (lanes 0-15 -> sa, lanes 16-31 -> sb): avoids GPR packing + vpermw for IQ2_XXS/IQ3_XXS/IQ3_S/IQ4_XS.
inline __m512i scales2(int sa, int sb) {
    return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi16((short) sa)),
                              _mm256_set1_epi16((short) sb), 1);
}

// ---- per format: 64 values (chunk j of a 256-value block) -> grid magnitudes, sign mask, scales
template <int TY> struct Fmt;

template <> struct Fmt<16> {   // IQ2_XXS: d, qs[32] u16
    static constexpr int bytes = 66;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
        const uint32_t a0 = u32(q), a1 = u32(q + 4), b0 = u32(q + 8), b1 = u32(q + 12);
        g = gather ? gather64(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long) ((uint64_t) a0 | ((uint64_t) b0 << 32)))), iq2xxs_grid)
                   : _mm512_set_epi64((long long) iq2xxs_grid[b0 >> 24], (long long) iq2xxs_grid[(b0 >> 16) & 255],
                             (long long) iq2xxs_grid[(b0 >> 8) & 255], (long long) iq2xxs_grid[b0 & 255],
                             (long long) iq2xxs_grid[a0 >> 24], (long long) iq2xxs_grid[(a0 >> 16) & 255],
                             (long long) iq2xxs_grid[(a0 >> 8) & 255], (long long) iq2xxs_grid[a0 & 255]);
        const uint64_t s = (uint64_t) ksigns_iq2xs[a1 & 127] | ((uint64_t) ksigns_iq2xs[(a1 >> 7) & 127] << 8) |
                           ((uint64_t) ksigns_iq2xs[(a1 >> 14) & 127] << 16) | ((uint64_t) ksigns_iq2xs[(a1 >> 21) & 127] << 24) |
                           ((uint64_t) ksigns_iq2xs[b1 & 127] << 32) | ((uint64_t) ksigns_iq2xs[(b1 >> 7) & 127] << 40) |
                           ((uint64_t) ksigns_iq2xs[(b1 >> 14) & 127] << 48) | ((uint64_t) ksigns_iq2xs[(b1 >> 21) & 127] << 56);
        m = _cvtu64_mask64(s);
        const int sa = 2 * (int) (a1 >> 28) + 1, sb = 2 * (int) (b1 >> 28) + 1;
        sc = scales2(sa, sb);
    }
};

template <> struct Fmt<17> {   // IQ2_XS: d, qs[32] u16 (9-bit grid index + 7-bit sign index), scales[8]
    static constexpr int bytes = 74;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
        uint16_t v[8];
        std::memcpy(v, q, 16);
        g = gather ? gather64(_mm256_and_si256(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) q)), _mm256_set1_epi32(511)), iq2xs_grid)
                   : _mm512_set_epi64((long long) iq2xs_grid[v[7] & 511], (long long) iq2xs_grid[v[6] & 511],
                             (long long) iq2xs_grid[v[5] & 511], (long long) iq2xs_grid[v[4] & 511],
                             (long long) iq2xs_grid[v[3] & 511], (long long) iq2xs_grid[v[2] & 511],
                             (long long) iq2xs_grid[v[1] & 511], (long long) iq2xs_grid[v[0] & 511]);
        uint64_t s = 0;
        for (int l = 0; l < 8; ++l) s |= (uint64_t) ksigns_iq2xs[v[l] >> 9] << (8 * l);
        m = _cvtu64_mask64(s);
        const uint8_t s0 = b[66 + 2 * j], s1 = b[66 + 2 * j + 1];
        sc = scales4(2 * (s0 & 15) + 1, 2 * (s0 >> 4) + 1, 2 * (s1 & 15) + 1, 2 * (s1 >> 4) + 1);
    }
};

template <> struct Fmt<22> {   // IQ2_S: d, qs[64] (32 grid bytes, 32 sign bytes), qh[8], scales[8]
    static constexpr int bytes = 82;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* qs = b + 2 + 8 * j;
        const uint8_t h0 = b[66 + 2 * j], h1 = b[66 + 2 * j + 1];
        if (gather) {   // the 10-bit indices: the byte plus two high bits from qh (h0 for lanes 0-3, h1 for 4-7), one 64-bit gather
            const __m256i hi = _mm256_and_si256(_mm256_sllv_epi32(_mm256_setr_epi32(h0, h0, h0, h0, h1, h1, h1, h1),
                                                                   _mm256_setr_epi32(8, 6, 4, 2, 8, 6, 4, 2)), _mm256_set1_epi32(0x300));
            g = gather64(_mm256_or_si256(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) qs)), hi), iq2s_grid);
        } else
        g = _mm512_set_epi64((long long) iq2s_grid[qs[7] | ((h1 << 2) & 0x300)], (long long) iq2s_grid[qs[6] | ((h1 << 4) & 0x300)],
                             (long long) iq2s_grid[qs[5] | ((h1 << 6) & 0x300)], (long long) iq2s_grid[qs[4] | ((h1 << 8) & 0x300)],
                             (long long) iq2s_grid[qs[3] | ((h0 << 2) & 0x300)], (long long) iq2s_grid[qs[2] | ((h0 << 4) & 0x300)],
                             (long long) iq2s_grid[qs[1] | ((h0 << 6) & 0x300)], (long long) iq2s_grid[qs[0] | ((h0 << 8) & 0x300)]);
        m = _cvtu64_mask64(u64(b + 2 + 32 + 8 * j));
        const uint8_t s0 = b[74 + 2 * j], s1 = b[74 + 2 * j + 1];
        sc = scales4(2 * (s0 & 15) + 1, 2 * (s0 >> 4) + 1, 2 * (s1 & 15) + 1, 2 * (s1 >> 4) + 1);
    }
};

template <> struct Fmt<18> {   // IQ3_XXS: d, qs[64] grid bytes, 8 x u32 (4 x 7-bit sign index + 4-bit scale)
    static constexpr int bytes = 98;
    static constexpr float K = 0.25f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
        // E-2: one gather of the 16 grid words (the scalar lookups assembled with set_epi32 cost ~30 uops)
        g = gather ? _mm512_i32gather_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) q)), iq3xxs_grid, 4)
                   : _mm512_set_epi32((int) iq3xxs_grid[q[15]], (int) iq3xxs_grid[q[14]], (int) iq3xxs_grid[q[13]], (int) iq3xxs_grid[q[12]],
                             (int) iq3xxs_grid[q[11]], (int) iq3xxs_grid[q[10]], (int) iq3xxs_grid[q[9]], (int) iq3xxs_grid[q[8]],
                             (int) iq3xxs_grid[q[7]], (int) iq3xxs_grid[q[6]], (int) iq3xxs_grid[q[5]], (int) iq3xxs_grid[q[4]],
                             (int) iq3xxs_grid[q[3]], (int) iq3xxs_grid[q[2]], (int) iq3xxs_grid[q[1]], (int) iq3xxs_grid[q[0]]);
        const uint32_t a = u32(b + 2 + 64 + 8 * j), c = u32(b + 2 + 64 + 8 * j + 4);
        const uint64_t s = (uint64_t) ksigns_iq2xs[a & 127] | ((uint64_t) ksigns_iq2xs[(a >> 7) & 127] << 8) |
                           ((uint64_t) ksigns_iq2xs[(a >> 14) & 127] << 16) | ((uint64_t) ksigns_iq2xs[(a >> 21) & 127] << 24) |
                           ((uint64_t) ksigns_iq2xs[c & 127] << 32) | ((uint64_t) ksigns_iq2xs[(c >> 7) & 127] << 40) |
                           ((uint64_t) ksigns_iq2xs[(c >> 14) & 127] << 48) | ((uint64_t) ksigns_iq2xs[(c >> 21) & 127] << 56);
        m = _cvtu64_mask64(s);
        const int sa = 2 * (int) (a >> 28) + 1, sb = 2 * (int) (c >> 28) + 1;
        sc = scales2(sa, sb);
    }
};

template <> struct Fmt<21> {   // IQ3_S: d, qs[64], qh[8], signs[32], scales[4]
    static constexpr int bytes = 110;
    static constexpr float K = 1.0f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
        const uint32_t h0 = b[66 + 2 * j], h1 = b[66 + 2 * j + 1];
        if (gather) {   // E-2: the 9-bit indices (the high bit from qh under a mask), one gather
            __m512i idx = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) q));
            idx = _mm512_mask_add_epi32(idx, (__mmask16) (h0 | (h1 << 8)), idx, _mm512_set1_epi32(256));
            g = _mm512_i32gather_epi32(idx, iq3s_grid, 4);
        } else {
#define G3(k, h, kk) (int) iq3s_grid[q[k] | (((h >> kk) & 1) << 8)]
        g = _mm512_set_epi32(G3(15, h1, 7), G3(14, h1, 6), G3(13, h1, 5), G3(12, h1, 4),
                             G3(11, h1, 3), G3(10, h1, 2), G3(9, h1, 1), G3(8, h1, 0),
                             G3(7, h0, 7), G3(6, h0, 6), G3(5, h0, 5), G3(4, h0, 4),
                             G3(3, h0, 3), G3(2, h0, 2), G3(1, h0, 1), G3(0, h0, 0));
#undef G3
        }
        m = _cvtu64_mask64(u64(b + 74 + 8 * j));
        const uint8_t s = b[106 + j];
        const int sa = 2 * (s & 15) + 1, sb = 2 * (s >> 4) + 1;
        sc = scales2(sa, sb);
    }
};

// IQ4_XS (23): d, scales_h (u16), scales_l[4], qs[128].  Chunk j = the 64 values of two 32-value sub-blocks (2j, 2j+1): the
// table lookup of the nibbles is one vpshufb in 512-bit lanes (kvalues_iq4nl broadcast to every lane), laid out as ggml's AVX2 dot lays
// out its two 256-bit halves (low nibbles of 16 bytes, then the high nibbles), so the integer lanes line up with that dot's.
// The decode of the nibble planes follows the layout of PR #5243 (bsorensen110); only this format's part is taken.
template <> struct Fmt<23> {
    static constexpr int bytes = 136;
    static constexpr float K = 1.0f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const __m128i b0 = _mm_loadu_si128((const __m128i*) (b + 8 + 32 * j));
        const __m128i b1 = _mm_loadu_si128((const __m128i*) (b + 24 + 32 * j));
        const __m128i m4 = _mm_set1_epi8(0x0f);
        const __m256i n0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(b0, m4)), _mm_and_si128(_mm_srli_epi16(b0, 4), m4), 1);
        const __m256i n1 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(b1, m4)), _mm_and_si128(_mm_srli_epi16(b1, 4), m4), 1);
        const __m512i nib = _mm512_inserti64x4(_mm512_castsi256_si512(n0), n1, 1);
        const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) kvalues_iq4nl));
        const __m512i q4 = _mm512_shuffle_epi8(lut, nib);
        g = _mm512_abs_epi8(q4);
        m = _mm512_movepi8_mask(q4);
        const uint8_t sl = b[4 + j];
        const uint16_t sh = (uint16_t) (u16(b + 2) >> (4 * j));
        const int ls0 = ((sl & 0x0f) | ((sh << 4) & 0x30)) - 32;
        const int ls1 = ((sl >> 4) | ((sh << 2) & 0x30)) - 32;
        sc = scales2(ls0, ls1);
    }
};

template <bool Singleton> struct RowAccumulator;
template <> struct RowAccumulator<false> { using Type = __m512; };
template <> struct RowAccumulator<true> { using Type = __m256; };

template <int TY, int NT, bool Singleton = false, typename Dec = Fmt<TY>>
inline void row_dot(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) {
    // Decode weights once for the group; select the accumulation order at compile time.
    using Acc = typename RowAccumulator<Singleton>::Type;
    Acc accf[NT];
    for (int t = 0; t < NT; ++t) {
        if constexpr (Singleton) accf[t] = _mm256_setzero_ps();
        else accf[t] = _mm512_setzero_ps();
    }
    const __m512i zero = _mm512_setzero_si512();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * Dec::bytes;
        // E-2: the weight rows stream from DRAM (4 KB pages when large pages are refused): ask for the bytes a few
        // blocks ahead (the next row's start included) before the decode needs them
        if (prefetch_ahead > 0) {
            const uint8_t* ahead = blk + (size_t) prefetch_ahead;
            _mm_prefetch((const char*) ahead, _MM_HINT_T0);
            _mm_prefetch((const char*) ahead + 64, _MM_HINT_T0);
        }
        __m512i acci[NT];
        for (int t = 0; t < NT; ++t) acci[t] = _mm512_setzero_si512();
        for (int j = 0; j < 4; ++j) {
            __m512i g, sc;
            __mmask64 m;
            Dec::decode(blk, j, g, m, sc);
            for (int t = 0; t < NT; ++t) {
                const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                const __m512i ys = _mm512_mask_sub_epi8(yv, m, zero, yv);
                acci[t] = _mm512_dpwssd_epi32(acci[t], _mm512_maddubs_epi16(g, ys), sc);
            }
        }
        if constexpr (Singleton) {
            const float dx = h2f(u16(blk));
            for (int t = 0; t < NT; ++t) {
                // Preserve ggml AVX2's eight integer lanes BEFORE floating conversion.
                const __m256i folded = _mm256_add_epi32(_mm512_castsi512_si256(acci[t]),
                                                       _mm512_extracti64x4_epi64(acci[t], 1));
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d),
                                         _mm256_cvtepi32_ps(folded), accf[t]);
            }
        } else {
            const float dx = h2f(u16(blk)) * Dec::K;
            for (int t = 0; t < NT; ++t)
                accf[t] = _mm512_fmadd_ps(_mm512_set1_ps(dx * y[t][i].d), _mm512_cvtepi32_ps(acci[t]), accf[t]);
        }
    }
    if constexpr (Singleton) {
        for (int t = 0; t < NT; ++t) {
            __m128 sum = _mm256_extractf128_ps(accf[t], 1);
            sum = _mm_add_ps(sum, _mm256_castps256_ps128(accf[t]));
            sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
            sum = _mm_add_ss(sum, _mm_movehdup_ps(sum));
            res[t] = Dec::K * _mm_cvtss_f32(sum);
        }
    } else {
        for (int t = 0; t < NT; ++t) res[t] = _mm512_reduce_add_ps(accf[t]);
    }
}

template <int TY, int NT, bool Singleton = false, typename Dec = Fmt<TY>>
void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, float* const* ff,
             int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    const int nb = n / QK_K;
    float g[NT], u[NT];
    for (int r = r0; r < r1; ++r) {
        row_dot<TY, NT, Singleton, Dec>(blob + (size_t) r * gu_row, nb, y, g);
        row_dot<TY, NT, Singleton, Dec>(blob + up_off + (size_t) r * gu_row, nb, y, u);
        for (int t = 0; t < NT; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
    }
}

template <int TY, int NT, typename Dec = Fmt<TY>>
void dot_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    float res[NT];
    for (int r = r0; r < r1; ++r) {
        row_dot<TY, NT, false, Dec>(w + (size_t) r * row_bytes, n / QK_K, y, res);
        for (int t = 0; t < NT; ++t) out[t][r] = res[t];
    }
}

template <int TY, bool Singleton = false, typename Dec = Fmt<TY>>
void gu_rows_nt(int nt, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                float* const* ff, int r0, int r1) {
    switch (nt) {
        case 1: gu_rows<TY, 1, Singleton, Dec>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 2: gu_rows<TY, 2, Singleton, Dec>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 3: gu_rows<TY, 3, Singleton, Dec>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 4: gu_rows<TY, 4, Singleton, Dec>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 5: gu_rows<TY, 5, Singleton, Dec>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 6: gu_rows<TY, 6, Singleton, Dec>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 7: gu_rows<TY, 7, Singleton, Dec>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        default: gu_rows<TY, 8, Singleton, Dec>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
    }
}

template <int TY, typename Dec = Fmt<TY>>
void dot_rows_nt(int nt, const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0,
                 int r1) {
    switch (nt) {
        case 1: dot_rows<TY, 1, Dec>(w, row_bytes, n, act, out, r0, r1); break;
        case 2: dot_rows<TY, 2, Dec>(w, row_bytes, n, act, out, r0, r1); break;
        case 3: dot_rows<TY, 3, Dec>(w, row_bytes, n, act, out, r0, r1); break;
        case 4: dot_rows<TY, 4, Dec>(w, row_bytes, n, act, out, r0, r1); break;
        case 5: dot_rows<TY, 5, Dec>(w, row_bytes, n, act, out, r0, r1); break;
        case 6: dot_rows<TY, 6, Dec>(w, row_bytes, n, act, out, r0, r1); break;
        case 7: dot_rows<TY, 7, Dec>(w, row_bytes, n, act, out, r0, r1); break;
        case 8: dot_rows<TY, 8, Dec>(w, row_bytes, n, act, out, r0, r1); break;
        default: for (int t0 = 0; t0 < nt; t0 += 8) {
            const int k = nt - t0 < 8 ? nt - t0 : 8;
            dot_rows_nt<TY, Dec>(k, w, row_bytes, n, act + t0, out + t0, r0, r1);
        }
    }
}


// The sign masks of IQ2_XXS / IQ2_XS / IQ3_XXS come from a 7-bit index whose 8th bit is the parity of the other seven (ksigns_iq2xs[i] =
// i | parity(i) << 7).  The table needs a load and a few shifts and ors a group of eight values; popcount does it for all eight groups
// of 64 values in one vector: measured on Zen 5, one-token IQ2_XXS rows 33 -> 45-50 GB/s (16 threads, DRAM-sized), cache-resident 16.8 -> 13.4 ns a block.
// (AVX512_VPOPCNTDQ + VL: Zen 4, Zen 5, Ice Lake and later; iq512x_supported() asks for it.)
inline __mmask64 sign_mask_from_idx(__m256i si) {
    const __m256i par = _mm256_slli_epi32(_mm256_and_si256(_mm256_popcnt_epi32(si), _mm256_set1_epi32(1)), 7);
    return _cvtu64_mask64((uint64_t) _mm_cvtsi128_si64(_mm256_cvtepi32_epi8(_mm256_or_si256(si, par))));
}
inline __m256i sign_idx_xxs(uint32_t lo4, uint32_t hi4) {   // four 7-bit fields of each of two words -> eight dwords
    const __m256i w = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi32((int) lo4)), _mm_set1_epi32((int) hi4), 1);
    return _mm256_and_si256(_mm256_srlv_epi32(w, _mm256_setr_epi32(0, 7, 14, 21, 0, 7, 14, 21)), _mm256_set1_epi32(127));
}

template <int TY> struct FmtX : Fmt<TY> {};
template <> struct FmtX<16> : Fmt<16> {
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
        const uint32_t a0 = u32(q), a1 = u32(q + 4), b0 = u32(q + 8), b1 = u32(q + 12);
        g = gather ? gather64(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long) ((uint64_t) a0 | ((uint64_t) b0 << 32)))), iq2xxs_grid)
                   : _mm512_set_epi64((long long) iq2xxs_grid[b0 >> 24], (long long) iq2xxs_grid[(b0 >> 16) & 255],
                             (long long) iq2xxs_grid[(b0 >> 8) & 255], (long long) iq2xxs_grid[b0 & 255],
                             (long long) iq2xxs_grid[a0 >> 24], (long long) iq2xxs_grid[(a0 >> 16) & 255],
                             (long long) iq2xxs_grid[(a0 >> 8) & 255], (long long) iq2xxs_grid[a0 & 255]);
        m = sign_mask_from_idx(sign_idx_xxs(a1, b1));
        const int sa = 2 * (int) (a1 >> 28) + 1, sb = 2 * (int) (b1 >> 28) + 1;
        sc = scales2(sa, sb);
    }
};
template <> struct FmtX<17> : Fmt<17> {
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
        uint16_t v[8];
        std::memcpy(v, q, 16);
        g = gather ? gather64(_mm256_and_si256(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) q)), _mm256_set1_epi32(511)), iq2xs_grid)
                   : _mm512_set_epi64((long long) iq2xs_grid[v[7] & 511], (long long) iq2xs_grid[v[6] & 511],
                             (long long) iq2xs_grid[v[5] & 511], (long long) iq2xs_grid[v[4] & 511],
                             (long long) iq2xs_grid[v[3] & 511], (long long) iq2xs_grid[v[2] & 511],
                             (long long) iq2xs_grid[v[1] & 511], (long long) iq2xs_grid[v[0] & 511]);
        m = sign_mask_from_idx(_mm256_srli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) q)), 9));
        const uint8_t s0 = b[66 + 2 * j], s1 = b[66 + 2 * j + 1];
        sc = scales4(2 * (s0 & 15) + 1, 2 * (s0 >> 4) + 1, 2 * (s1 & 15) + 1, 2 * (s1 >> 4) + 1);
    }
};
template <> struct FmtX<18> : Fmt<18> {
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * j;
        g = gather ? _mm512_i32gather_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) q)), iq3xxs_grid, 4)
                   : _mm512_set_epi32((int) iq3xxs_grid[q[15]], (int) iq3xxs_grid[q[14]], (int) iq3xxs_grid[q[13]], (int) iq3xxs_grid[q[12]],
                             (int) iq3xxs_grid[q[11]], (int) iq3xxs_grid[q[10]], (int) iq3xxs_grid[q[9]], (int) iq3xxs_grid[q[8]],
                             (int) iq3xxs_grid[q[7]], (int) iq3xxs_grid[q[6]], (int) iq3xxs_grid[q[5]], (int) iq3xxs_grid[q[4]],
                             (int) iq3xxs_grid[q[3]], (int) iq3xxs_grid[q[2]], (int) iq3xxs_grid[q[1]], (int) iq3xxs_grid[q[0]]);
        const uint32_t a = u32(b + 2 + 64 + 8 * j), c = u32(b + 2 + 64 + 8 * j + 4);
        m = sign_mask_from_idx(sign_idx_xxs(a, c));
        const int sa = 2 * (int) (a >> 28) + 1, sb = 2 * (int) (c >> 28) + 1;
        sc = scales2(sa, sb);
    }
};

// ---- the DeepSeek CPU lane's exact rows (iq512x_rows): the same 64-value decode, but summed as ggml's AVX2 dots sum, so a
// token's row is ggml-cpu's vec_dot bit for bit at any number of tokens: the integer sums of a block fold to ggml's eight lanes
// (low half = the even 32-value chunk, high half = the odd one), the block scale is f16(d) * y.d, eight float lanes accumulate
// across blocks, and K * ggml's hsum comes last.  vpdpwssd is the madd and the add in one.
inline __m256i fold256(__m512i a) { return _mm256_add_epi32(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64(a, 1)); }

inline float hsum8_ggml(__m256 x) {
    __m128 s = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

template <int TY, int NT>
inline void row_dot_x(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) {
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    const __m512i zero = _mm512_setzero_si512();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * FmtX<TY>::bytes;
        if (prefetch_ahead > 0) {
            const uint8_t* ahead = blk + (size_t) prefetch_ahead;
            _mm_prefetch((const char*) ahead, _MM_HINT_T0);
            _mm_prefetch((const char*) ahead + 64, _MM_HINT_T0);
        }
        __m512i acci[NT];
        for (int t = 0; t < NT; ++t) acci[t] = _mm512_setzero_si512();
        for (int j = 0; j < 4; ++j) {
            __m512i g, sc;
            __mmask64 m;
            FmtX<TY>::decode(blk, j, g, m, sc);
            for (int t = 0; t < NT; ++t) {
                const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                const __m512i ys = _mm512_mask_sub_epi8(yv, m, zero, yv);
                acci[t] = _mm512_dpwssd_epi32(acci[t], _mm512_maddubs_epi16(g, ys), sc);
            }
        }
        const float dx = h2f(u16(blk));
        for (int t = 0; t < NT; ++t)
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(fold256(acci[t])), accf[t]);
    }
    for (int t = 0; t < NT; ++t) res[t] = FmtX<TY>::K * hsum8_ggml(accf[t]);
}

template <int TY, int NT>
void dot_rows_x(const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    float res[NT];
    for (int r = r0; r < r1; ++r) {
        row_dot_x<TY, NT>(w + (size_t) r * row_bytes, n / QK_K, y, res);
        for (int t = 0; t < NT; ++t) out[t][r] = res[t];
    }
}

// many tokens an expert (the prompt): signed int8 weights decoded once per block, activations as u8 (q8 + 128, once a call),
// sum(w * q) = sum(w * (q + 128)) - 128 * sum(w) with the second sum once a weight block; tokens in tiles of 16 and rows in
// groups of 8 so the tile's slice of a block and the group's accumulators stay in L1 (the AVX2 form's layout)
template <int TY>
void dot_rows_wide(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int T, float* const* out, int r0, int r1) {
    constexpr int kTile = 16, kRows = 8;
    const int nb = n / QK_K;
    static thread_local std::vector<uint8_t> ubuf;
    static thread_local std::vector<float> accb;
    ubuf.resize((size_t) (T < kTile ? T : kTile) * n);
    accb.resize((size_t) kRows * kTile * 8);
    const __m512i zero = _mm512_setzero_si512(), one8 = _mm512_set1_epi8(1), flip = _mm512_set1_epi8((char) 0x80);
    for (int t0 = 0; t0 < T; t0 += kTile) {
        const int tt = T - t0 < kTile ? T - t0 : kTile;
        const block_q8_K* y[kTile];
        for (int t = 0; t < tt; ++t) {
            y[t] = (const block_q8_K*) act[t0 + t];
            uint8_t* u = ubuf.data() + (size_t) t * n;
            for (int i = 0; i < nb; ++i)
                for (int j = 0; j < 4; ++j)
                    _mm512_storeu_si512((void*) (u + (size_t) i * 256 + 64 * j),
                                        _mm512_xor_si512(_mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j)), flip));
        }
        for (int rg = r0; rg < r1; rg += kRows) {
            const int rr = r1 - rg < kRows ? r1 - rg : kRows;
            for (int k = 0; k < rr * tt; ++k) _mm256_storeu_ps(&accb[(size_t) k * 8], _mm256_setzero_ps());
            for (int i = 0; i < nb; ++i)
                for (int q = 0; q < rr; ++q) {
                    const uint8_t* blk = w + (size_t) (rg + q) * row_bytes + (size_t) i * FmtX<TY>::bytes;
                    if (prefetch_ahead > 0) {
                        _mm_prefetch((const char*) blk + prefetch_ahead, _MM_HINT_T0);
                        _mm_prefetch((const char*) blk + prefetch_ahead + 64, _MM_HINT_T0);
                    }
                    __m512i w8[4], sc[4];
                    __m512i corr = zero;
                    for (int j = 0; j < 4; ++j) {
                        __m512i g, s;
                        __mmask64 m;
                        FmtX<TY>::decode(blk, j, g, m, s);
                        w8[j] = _mm512_mask_sub_epi8(g, m, zero, g);
                        sc[j] = s;
                        corr = _mm512_dpwssd_epi32(corr, _mm512_maddubs_epi16(one8, w8[j]), s);
                    }
                    const __m256i corr128 = _mm256_slli_epi32(fold256(corr), 7);
                    const float dx = h2f(u16(blk));
                    float* accq = &accb[(size_t) q * tt * 8];
                    for (int t = 0; t < tt; ++t) {
                        const uint8_t* u = ubuf.data() + (size_t) t * n + (size_t) i * 256;
                        __m512i a = zero;
                        for (int j = 0; j < 4; ++j)
                            a = _mm512_dpwssd_epi32(a, _mm512_maddubs_epi16(_mm512_loadu_si512((const void*) (u + 64 * j)), w8[j]), sc[j]);
                        const __m256i s = _mm256_sub_epi32(fold256(a), corr128);
                        float* ap = accq + (size_t) t * 8;
                        _mm256_storeu_ps(ap, _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(s), _mm256_loadu_ps(ap)));
                    }
                }
            for (int q = 0; q < rr; ++q)
                for (int t = 0; t < tt; ++t)
                    out[t0 + t][rg + q] = FmtX<TY>::K * hsum8_ggml(_mm256_loadu_ps(&accb[((size_t) q * tt + t) * 8]));
        }
    }
}

template <int TY>
void dot_rows_x_nt(int nt, const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    switch (nt) {
        case 1: dot_rows_x<TY, 1>(w, row_bytes, n, act, out, r0, r1); break;
        case 2: dot_rows_x<TY, 2>(w, row_bytes, n, act, out, r0, r1); break;
        case 3: dot_rows_x<TY, 3>(w, row_bytes, n, act, out, r0, r1); break;
        case 4: dot_rows_x<TY, 4>(w, row_bytes, n, act, out, r0, r1); break;
        case 5: dot_rows_x<TY, 5>(w, row_bytes, n, act, out, r0, r1); break;
        case 6: dot_rows_x<TY, 6>(w, row_bytes, n, act, out, r0, r1); break;
        default: dot_rows_wide<TY>(w, row_bytes, n, act, nt, out, r0, r1); break;
    }
}


// ---- IQ1_M (29), AVX-512, 1..6 tokens: ggml's dot lane for lane.  The grid indices come out of two pdep (as ggml's BMI2 path), the
// +-1 delta signs out of one pext into an 8-bit mask a 64-value step; the signed grid bytes are split into |g| and a negative mask;
// the delta dot is the pair sums of the activation (made once a call) times +-scale.  d is f16 in the top nibbles of the scales.
inline void iq1m_pre(const block_q8_K* y, int nb, int16_t* p) {
    const __m256i one8 = _mm256_set1_epi8(1);
    for (int i = 0; i < nb; ++i)
        for (int c = 0; c < 8; ++c)
            _mm256_storeu_si256((__m256i*) (p + ((size_t) i * 8 + c) * 16),
                                _mm256_maddubs_epi16(one8, _mm256_loadu_si256((const __m256i*) (y[i].qs + 32 * c))));
}

template <int NT>
void rows_m(const uint8_t* w, size_t rb, int n, const block_q8_K* const* y, const int16_t* const* P, float* const* out, int r0, int r1) {
    const int nb = n / QK_K;
    const __m256i mask = _mm256_set1_epi16(0x7), mone = _mm256_set1_epi16(1), mtwo8 = _mm256_set1_epi8(2);
    const __m256i scales_shift = _mm256_set_epi64x(9, 3, 6, 0);
    const __m512i zero = _mm512_setzero_si512();
    // the 32 scale words a 64-weight step (8 each of chunks 4 it .. 4 it + 3) out of the 16 decoded scales (their order: 4 e + j for
    // shift e, word j): one vpermw a step instead of two vpshufb + adds + an insert
    __m512i sidx[4];
    for (int it = 0; it < 4; ++it)
        sidx[it] = _mm512_set_epi16(12 + it, 12 + it, 12 + it, 12 + it, 12 + it, 12 + it, 12 + it, 12 + it, 4 + it, 4 + it, 4 + it, 4 + it, 4 + it, 4 + it,
                                    4 + it, 4 + it, 8 + it, 8 + it, 8 + it, 8 + it, 8 + it, 8 + it, 8 + it, 8 + it, it, it, it, it, it, it, it, it);
    for (int r = r0; r < r1; ++r) {
        __m256 a1[NT], a2[NT];
        for (int t = 0; t < NT; ++t) a1[t] = a2[t] = _mm256_setzero_ps();
        const uint8_t* row = w + (size_t) r * rb;
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = row + (size_t) i * 56;
            const uint8_t* qs = blk;
            const uint8_t* qh = blk + 32;
            const uint8_t* scb = blk + 48;
            if (prefetch_ahead > 0) {
                _mm_prefetch((const char*) blk + prefetch_ahead, _MM_HINT_T0);
                _mm_prefetch((const char*) blk + prefetch_ahead + 64, _MM_HINT_T0);
            }
            const uint16_t sc0 = u16(scb), sc1 = u16(scb + 2), sc2 = u16(scb + 4), sc3 = u16(scb + 6);
            const uint16_t d16 = (uint16_t) ((sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000));
            __m256i scales = _mm256_set1_epi64x((long long) u64(scb));
            scales = _mm256_srlv_epi64(scales, scales_shift);
            scales = _mm256_add_epi16(_mm256_slli_epi16(_mm256_and_si256(scales, mask), 1), mone);
            const __m512i sctab = _mm512_castsi256_si512(scales);
            __m512i s1[NT], s2[NT];
            for (int t = 0; t < NT; ++t) s1[t] = s2[t] = zero;
            for (int it = 0; it < 4; ++it) {
                const uint32_t qh32 = u32(qh + 4 * it);
                const uint64_t p1 = _pdep_u64(u32(qs + 8 * it), 0x00ff00ff00ff00ffULL) | _pdep_u64(qh32 & 0x7777, 0x0f000f000f000f00ULL);
                const uint64_t p2 = _pdep_u64(u32(qs + 8 * it + 4), 0x00ff00ff00ff00ffULL) | _pdep_u64((qh32 >> 16) & 0x7777, 0x0f000f000f000f00ULL);
                uint16_t ix[8];
                std::memcpy(ix, &p1, 8);
                std::memcpy(ix + 4, &p2, 8);
                const __m512i g = _mm512_set_epi64((long long) iq1s_grid[ix[7]], (long long) iq1s_grid[ix[6]], (long long) iq1s_grid[ix[5]],
                                                   (long long) iq1s_grid[ix[4]], (long long) iq1s_grid[ix[3]], (long long) iq1s_grid[ix[2]],
                                                   (long long) iq1s_grid[ix[1]], (long long) iq1s_grid[ix[0]]);
                const __m512i sc = _mm512_permutexvar_epi16(sidx[it], sctab);
                // the delta sign of each 8-weight group (bit 3 of its qh nibble) negates that group's 4 scale words
                const __mmask32 dneg = (__mmask32) (_pdep_u32(_pext_u32(qh32, 0x88888888u), 0x11111111u) * 15u);
                const __m512i ssc = _mm512_mask_sub_epi16(sc, dneg, zero, sc);
                const __m512i ag = _mm512_abs_epi8(g);
                const __mmask64 gneg = _mm512_movepi8_mask(g);
                for (int t = 0; t < NT; ++t) {
                    const __m512i q8 = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * it));
                    const __m512i pp = _mm512_loadu_si512((const void*) (P[t] + ((size_t) i * 8 + 2 * it) * 16));
                    const __m512i ys = _mm512_mask_sub_epi8(q8, gneg, zero, q8);
                    s1[t] = _mm512_dpwssd_epi32(s1[t], _mm512_maddubs_epi16(ag, ys), sc);
                    s2[t] = _mm512_dpwssd_epi32(s2[t], pp, ssc);
                }
            }
            const float dx = h2f(d16);
            for (int t = 0; t < NT; ++t) {
                const __m256 d = _mm256_set1_ps(y[t][i].d * dx);
                a1[t] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(fold256(s1[t])), a1[t]);
                a2[t] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(fold256(s2[t])), a2[t]);
            }
        }
        for (int t = 0; t < NT; ++t) out[t][r] = hsum8_ggml(a1[t]) + 0.125f * hsum8_ggml(a2[t]);
    }
}

void rows_m_nt(int nt, const uint8_t* w, size_t rb, int n, const void* const* act, float* const* out, int r0, int r1) {
    const int nb = n / QK_K;
    static thread_local std::vector<int16_t> pre;
    for (int t0 = 0; t0 < nt; t0 += 6) {
        const int k = nt - t0 < 6 ? nt - t0 : 6;
        const block_q8_K* y[6];
        const int16_t* P[6];
        float* o[6];
        pre.resize((size_t) k * n);
        for (int t = 0; t < k; ++t) {
            y[t] = (const block_q8_K*) act[t0 + t];
            iq1m_pre(y[t], nb, pre.data() + (size_t) t * n);
            P[t] = pre.data() + (size_t) t * n;
            o[t] = out[t0 + t];
        }
        switch (k) {
            case 1: rows_m<1>(w, rb, n, y, P, o, r0, r1); break;
            case 2: rows_m<2>(w, rb, n, y, P, o, r0, r1); break;
            case 3: rows_m<3>(w, rb, n, y, P, o, r0, r1); break;
            case 4: rows_m<4>(w, rb, n, y, P, o, r0, r1); break;
            case 5: rows_m<5>(w, rb, n, y, P, o, r0, r1); break;
            default: rows_m<6>(w, rb, n, y, P, o, r0, r1); break;
        }
    }
}

}  // namespace

static bool has_vpopcnt();

void iq512_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1) {
    const bool vp = zen5 && has_vpopcnt();
    switch (type) {
        case 16: vp ? gu_rows_nt<16, false, FmtX<16>>(nt, blob, gu_row, up_off, n, act, ff, r0, r1)
                    : gu_rows_nt<16>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 17: vp ? gu_rows_nt<17, false, FmtX<17>>(nt, blob, gu_row, up_off, n, act, ff, r0, r1)
                    : gu_rows_nt<17>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 18: vp ? gu_rows_nt<18, false, FmtX<18>>(nt, blob, gu_row, up_off, n, act, ff, r0, r1)
                    : gu_rows_nt<18>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 21: gu_rows_nt<21>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 22: gu_rows_nt<22>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        default: break;
    }
}

// The linked ggml AVX2 singleton order, for the formats validated against its production dot.
void iq512_reference_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                             const void* const* act, int nt, float* const* ff, int r0, int r1) {
    switch (type) {
        case 18: gu_rows_nt<18, true>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 21: gu_rows_nt<21, true>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 22: gu_rows_nt<22, true>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 23: gu_rows_nt<23, true>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
    }
}

void iq512_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    const bool vp = zen5 && has_vpopcnt();
    switch (type) {
        case 16: vp ? dot_rows_nt<16, FmtX<16>>(nt, w, row_bytes, n, act, out, r0, r1)
                    : dot_rows_nt<16>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 17: vp ? dot_rows_nt<17, FmtX<17>>(nt, w, row_bytes, n, act, out, r0, r1)
                    : dot_rows_nt<17>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 18: vp ? dot_rows_nt<18, FmtX<18>>(nt, w, row_bytes, n, act, out, r0, r1)
                    : dot_rows_nt<18>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 21: dot_rows_nt<21>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 22: dot_rows_nt<22>(nt, w, row_bytes, n, act, out, r0, r1); break;
        default: break;
    }
}

static bool has_vpopcnt() {
    static const bool ok = [] {
#if defined(_MSC_VER)
        int r[4];
        __cpuidex(r, 7, 0);
        return ((r[2] >> 14) & 1) != 0;   // AVX512_VPOPCNTDQ
#else
        unsigned a, b, c, d;
        __cpuid_count(7, 0, a, b, c, d);
        return ((c >> 14) & 1u) != 0;
#endif
    }();
    return ok;
}

bool iq512_gather_on() noexcept { return gather; }

bool iq512x_supported(int type) noexcept {
    return has_vpopcnt() && (type == 16 || type == 17 || type == 18 || type == 21 || type == 22 || type == 29);
}

void iq512x_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                 int r0, int r1) {
    switch (type) {
        case 16: dot_rows_x_nt<16>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 17: dot_rows_x_nt<17>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 18: dot_rows_x_nt<18>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 21: dot_rows_x_nt<21>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 22: dot_rows_x_nt<22>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 23: dot_rows_x_nt<23>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 29: rows_m_nt(nt, w, row_bytes, n, act, out, r0, r1); break;
        default: break;
    }
}

// ---- gate + up in ONE pass over the activations (the idea of PR 5243's row_gu_dot, bsorensen110): the weights of the two rows are decoded side by
// side and each token's 64 activation bytes are loaded once and applied to both.  The sums are ggml's AVX2 dot's (the integer lanes folded to eight,
// f16 scale times y.d, eight float lanes, its hsum, K last), so a token's gate and up are ggml-cpu's vec_dot bit for bit at any token count: the
// same bits as the one-token path of native_expert.cpp (which runs ggml's dot), and the 2+ token rows differ from the 16-lane i-quant rows by
// rounding only.  The sign masks of IQ2_XXS / IQ2_XS / IQ3_XXS come from VPOPCNTDQ (FmtX).
namespace {

// AVX-512 16-wide silu(g) * u = (g * u) / (1 + exp(-g)) with non-finite masked to 0 (<= 1 ULP vs std::exp).
inline __m512 silu_mul_512(__m512 g, __m512 u) noexcept {
    const __m512 x = _mm512_max_ps(_mm512_set1_ps(-88.37626266f),
                                   _mm512_min_ps(_mm512_set1_ps(88.37626266f), _mm512_sub_ps(_mm512_setzero_ps(), g)));
    const __m512 z = _mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f));
    const __m512 n = _mm512_roundscale_ps(z, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693145751953125f), x);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(1.428606765330187045e-6f), r);
    __m512 p = _mm512_set1_ps(1.38888889e-3f);   // 1/720
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.33333333e-3f));   // 1/120
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.16666667e-2f));   // 1/24
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.66666667e-1f));   // 1/6
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    const __m512 ex = _mm512_scalef_ps(p, n);
    const __m512 hv = _mm512_div_ps(_mm512_mul_ps(g, u), _mm512_add_ps(_mm512_set1_ps(1.0f), ex));
    const __mmask16 bad = _mm512_fpclass_ps_mask(hv, 0x99);   // QNaN | SNaN | +Inf | -Inf
    return _mm512_mask_mov_ps(hv, bad, _mm512_setzero_ps());
}

template <int TY, int NT>
void gu_fused(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, float* const* ff, int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    const int nb = n / QK_K;
    const __m512i zero = _mm512_setzero_si512();
    for (int r = r0; r < r1; ++r) {
        const uint8_t* gr = blob + (size_t) r * gu_row;
        const uint8_t* ur = blob + up_off + (size_t) r * gu_row;
        __m256 ag[NT], au[NT];
        for (int t = 0; t < NT; ++t) ag[t] = au[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* gb = gr + (size_t) i * FmtX<TY>::bytes;
            const uint8_t* ub = ur + (size_t) i * FmtX<TY>::bytes;
            if (prefetch_ahead > 0) {
                _mm_prefetch((const char*) gb + prefetch_ahead, _MM_HINT_T0);
                _mm_prefetch((const char*) gb + prefetch_ahead + 64, _MM_HINT_T0);
                _mm_prefetch((const char*) ub + prefetch_ahead, _MM_HINT_T0);
                _mm_prefetch((const char*) ub + prefetch_ahead + 64, _MM_HINT_T0);
            }
            __m512i ig[NT], iu[NT];
            for (int t = 0; t < NT; ++t) ig[t] = iu[t] = zero;
            for (int j = 0; j < 4; ++j) {
                __m512i gg, gs, ug, us;
                __mmask64 gm, um;
                FmtX<TY>::decode(gb, j, gg, gm, gs);
                FmtX<TY>::decode(ub, j, ug, um, us);
                for (int t = 0; t < NT; ++t) {
                    const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                    ig[t] = _mm512_dpwssd_epi32(ig[t], _mm512_maddubs_epi16(gg, _mm512_mask_sub_epi8(yv, gm, zero, yv)), gs);
                    iu[t] = _mm512_dpwssd_epi32(iu[t], _mm512_maddubs_epi16(ug, _mm512_mask_sub_epi8(yv, um, zero, yv)), us);
                }
            }
            const float dg = h2f(u16(gb)), du = h2f(u16(ub));
            for (int t = 0; t < NT; ++t) {
                const float yd = y[t][i].d;
                ag[t] = _mm256_fmadd_ps(_mm256_set1_ps(dg * yd), _mm256_cvtepi32_ps(fold256(ig[t])), ag[t]);
                au[t] = _mm256_fmadd_ps(_mm256_set1_ps(du * yd), _mm256_cvtepi32_ps(fold256(iu[t])), au[t]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float g = FmtX<TY>::K * hsum8_ggml(ag[t]), u = FmtX<TY>::K * hsum8_ggml(au[t]);
            ff[t][r] = (g / (1.f + std::exp(-g))) * u;
        }
    }
}

template <int TY>
void gu_fused_nt(int nt, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, float* const* ff, int r0, int r1) {
    switch (nt) {
        case 1: gu_fused<TY, 1>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 2: gu_fused<TY, 2>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 3: gu_fused<TY, 3>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 4: gu_fused<TY, 4>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        default:
            for (int t0 = 0; t0 < nt; t0 += 4) {
                const int k = nt - t0 < 4 ? nt - t0 : 4;
                gu_fused_nt<TY>(k, blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1);
            }
    }
}

}  // namespace

bool iq512f_supported(int type) noexcept { return has_vpopcnt() && (type == 16 || type == 17 || type == 18 || type == 21 || type == 22); }

void iq512_fused_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                         float* const* ff, int r0, int r1) {
    switch (type) {
        case 16: gu_fused_nt<16>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 17: gu_fused_nt<17>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 18: gu_fused_nt<18>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 21: gu_fused_nt<21>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 22: gu_fused_nt<22>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        default: break;
    }
}

// ---- Q5_0 (6) down rows in 512-bit lanes: two 32-value blocks a vector, the weights of a block pair decoded once for
// every token.  The arithmetic is ggml-cpu's AVX2 dot, order for order: per block the 8 integer lanes (values 4l .. 4l+3 of the
// block, one vpdpbusd lane each), converted, scaled by f16(dx) * f16(dy) and fused into ONE eight-lane float accumulator in block order,
// hsum last: a token's row is ggml-cpu's dot bit for bit.  An odd block count ends on a 256-bit block.  (An IQ4_NL version of the same
// shape measured 5-11% SLOWER than iq4nl256_down_rows on Zen 4 at 2-4 tokens and was dropped.)
namespace {

inline __m512i pair_q8_0(const block_q8_0* a, const block_q8_0* b) {
    return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*) a->qs)),
                              _mm256_loadu_si256((const __m256i*) b->qs), 1);
}

// 32 signed weights of a Q5_0 block: the nibble (low plane, then high plane) minus 16 where the fifth bit is clear
inline __m256i q50_weights(const block_q5_0* x) {
    const __m128i bits = _mm_loadu_si128((const __m128i*) x->qs);
    const __m128i m4 = _mm_set1_epi8(0x0f);
    const __m256i nib = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(bits, m4)), _mm_and_si128(_mm_srli_epi16(bits, 4), m4), 1);
    uint32_t qh;
    std::memcpy(&qh, x->qh, 4);
    return _mm256_mask_sub_epi8(nib, (__mmask32) ~qh, nib, _mm256_set1_epi8(16));
}

template <int NT>
void qd_rows(const uint8_t* w, size_t row_bytes, int n, const block_q8_0* const* y, float* const* out, int r0, int r1) {
    constexpr size_t kBlk = sizeof(block_q5_0);
    const int nb = n / 32;
    const int pf = prefetch_ahead;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * row_bytes;
        __m256 acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
        int ib = 0;
        for (; ib + 1 < nb; ib += 2) {
            const uint8_t* b0 = row + (size_t) ib * kBlk;
            if (pf > 0) { _mm_prefetch((const char*) b0 + pf, _MM_HINT_T0); _mm_prefetch((const char*) b0 + pf + 64, _MM_HINT_T0); }
            const __m512i wq = _mm512_inserti64x4(_mm512_castsi256_si512(q50_weights((const block_q5_0*) b0)), q50_weights((const block_q5_0*) (b0 + kBlk)), 1);
            const float d0 = h2f(((const block_q5_0*) b0)->d);
            const float d1 = h2f(((const block_q5_0*) (b0 + kBlk))->d);
            const __m512i aw = _mm512_abs_epi8(wq);
            const __mmask64 neg = _mm512_movepi8_mask(wq);
            for (int t = 0; t < NT; ++t) {
                const __m512i yv = pair_q8_0(&y[t][ib], &y[t][ib + 1]);
                const __m512i p = _mm512_dpbusd_epi32(_mm512_setzero_si512(), aw, _mm512_mask_sub_epi8(yv, neg, _mm512_setzero_si512(), yv));
                const __m256 lo = _mm256_cvtepi32_ps(_mm512_castsi512_si256(p));
                const __m256 hi = _mm256_cvtepi32_ps(_mm512_extracti64x4_epi64(p, 1));
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d0 * h2f(y[t][ib].d)), lo, acc[t]);
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d1 * h2f(y[t][ib + 1].d)), hi, acc[t]);
            }
        }
        if (ib < nb) {
            const uint8_t* b0 = row + (size_t) ib * kBlk;
            const __m256i wq = q50_weights((const block_q5_0*) b0);
            const float d0 = h2f(((const block_q5_0*) b0)->d);
            for (int t = 0; t < NT; ++t) {
                const __m256i yv = _mm256_loadu_si256((const __m256i*) y[t][ib].qs);
                const __m256i p = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_abs_epi8(wq), _mm256_sign_epi8(yv, wq));
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d0 * h2f(y[t][ib].d)), _mm256_cvtepi32_ps(p), acc[t]);
            }
        }
        for (int t = 0; t < NT; ++t) out[t][r] = hsum8_ggml(acc[t]);
    }
}

void qd_rows_nt(int nt, const uint8_t* w, size_t row_bytes, int n, const void* const* hq, float* const* out, int r0, int r1) {
    const block_q8_0* y[8];
    for (int t = 0; t < nt; ++t) y[t] = (const block_q8_0*) hq[t];
    switch (nt) {
        case 1: qd_rows<1>(w, row_bytes, n, y, out, r0, r1); break;
        case 2: qd_rows<2>(w, row_bytes, n, y, out, r0, r1); break;
        case 3: qd_rows<3>(w, row_bytes, n, y, out, r0, r1); break;
        case 4: qd_rows<4>(w, row_bytes, n, y, out, r0, r1); break;
        default:
            for (int t0 = 0; t0 < nt; t0 += 4) {
                const int k = nt - t0 < 4 ? nt - t0 : 4;
                qd_rows_nt(k, w, row_bytes, n, hq + t0, out + t0, r0, r1);
            }
    }
}

}  // namespace

void q50_512_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt, float* const* out, int r0, int r1) {
    qd_rows_nt(nt, w, row_bytes, n, hq, out, r0, r1);
}

// ---- R34 P1: AVX-512 VNNI expert running directly on moe_fused_iq.cu's `xa` layout (80 B per 64 values).
// Produces 0-ULP bitwise identical sub-block dot products vs GPU native_kernel (mma.sync m16n8k32 / m16n8k16).
namespace {

constexpr int kXaMaxBatch = 256;
constexpr int kXaSbTile = 32;   // 4 super-blocks = 32 sub-blocks = 16 KiB weights in L1-D
constexpr int kXaDownStrip = 512;  // output-row strip for down projection (L2-resident dm_local)

template <int TY> constexpr bool xa_k16() { return TY == 17 || TY == 22; }

inline void sum16x2_i8(const uint8_t* p32, int32_t& s0, int32_t& s1) noexcept {
    const __m256i flip = _mm256_set1_epi8((char) 0x80);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i v = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*) p32), flip);
    const __m256i sad = _mm256_sad_epu8(v, zero);
    const __m128i lo = _mm256_castsi256_si128(sad);
    const __m128i hi = _mm256_extracti128_si256(sad, 1);
    s0 = (int32_t) (_mm_cvtsi128_si64(lo) + _mm_extract_epi64(lo, 1)) - 2048;
    s1 = (int32_t) (_mm_cvtsi128_si64(hi) + _mm_extract_epi64(hi, 1)) - 2048;
}

template <int TY>
inline void xa_decode_chunk(const uint8_t* blk, int j, float d, bool vp, __m512i& w_u8,
                            float& sc0_a, float& sc1_a, float& sc0_b, float& sc1_b) noexcept {
    __m512i g;
    __mmask64 m;
    if constexpr (TY == 21) {
        // IQ3_S fast path (no wasted scales4 build): d, qs[64], qh[8], signs[32], scales[4]
        const uint8_t* q = blk + 2 + 16 * j;
        const uint32_t h0 = blk[66 + 2 * j], h1 = blk[66 + 2 * j + 1];
        if (gather) {
            __m512i idx = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) q));
            idx = _mm512_mask_add_epi32(idx, (__mmask16) (h0 | (h1 << 8)), idx, _mm512_set1_epi32(256));
            g = _mm512_i32gather_epi32(idx, iq3s_grid, 4);
        } else {
            __m512i sc_unused;
            Fmt<21>::decode(blk, j, g, m, sc_unused);
        }
        m = _cvtu64_mask64(u64(blk + 74 + 8 * j));
        const uint8_t s = blk[106 + j];
        sc0_a = sc1_a = d * (float) (1 + 2 * (int) (s & 15));
        sc0_b = sc1_b = d * (float) (1 + 2 * (int) (s >> 4));
    } else {
        __m512i sc_unused;
        if constexpr (TY == 16 || TY == 17 || TY == 18) {
            if (vp) FmtX<TY>::decode(blk, j, g, m, sc_unused);
            else Fmt<TY>::decode(blk, j, g, m, sc_unused);
        } else {
            Fmt<TY>::decode(blk, j, g, m, sc_unused);
        }
        if constexpr (TY == 16) {
            const uint8_t* q = blk + 2 + 16 * j;
            const uint32_t a1 = u32(q + 4), b1 = u32(q + 12);
            sc0_a = sc1_a = d * (float) (2 * (int) (a1 >> 28) + 1) * 0.125f;
            sc0_b = sc1_b = d * (float) (2 * (int) (b1 >> 28) + 1) * 0.125f;
        } else if constexpr (TY == 17) {
            const uint8_t s0 = blk[66 + 2 * j], s1 = blk[66 + 2 * j + 1];
            sc0_a = d * (float) (2 * (int) (s0 & 15) + 1) * 0.125f;
            sc1_a = d * (float) (2 * (int) (s0 >> 4) + 1) * 0.125f;
            sc0_b = d * (float) (2 * (int) (s1 & 15) + 1) * 0.125f;
            sc1_b = d * (float) (2 * (int) (s1 >> 4) + 1) * 0.125f;
        } else if constexpr (TY == 18) {
            const uint32_t a = u32(blk + 66 + 8 * j), c = u32(blk + 66 + 8 * j + 4);
            sc0_a = sc1_a = d * (float) (2 * (int) (a >> 28) + 1) * 0.25f;
            sc0_b = sc1_b = d * (float) (2 * (int) (c >> 28) + 1) * 0.25f;
        } else {   // TY == 22 (IQ2_S)
            const uint8_t s0 = blk[74 + 2 * j], s1 = blk[74 + 2 * j + 1];
            sc0_a = d * (float) (2 * (int) (s0 & 15) + 1) * 0.125f;
            sc1_a = d * (float) (2 * (int) (s0 >> 4) + 1) * 0.125f;
            sc0_b = d * (float) (2 * (int) (s1 & 15) + 1) * 0.125f;
            sc1_b = d * (float) (2 * (int) (s1 >> 4) + 1) * 0.125f;
        }
    }
    const __m512i bias = _mm512_set1_epi8((char) 0x80);
    w_u8 = _mm512_mask_sub_epi8(_mm512_add_epi8(bias, g), m, bias, g);
}

// In-register AVX-512 16x16 uint32_t transpose: r[row][col] -> out_lo[0..7] (cols 0..7), out_hi[0..7] (cols 8..15).
inline void transpose16x16_u32_store(const __m512i (&r)[16], uint32_t (&dst0)[8][16], uint32_t (&dst1)[8][16]) noexcept {
    __m512i a[16], b[16];
    for (int p = 0; p < 8; ++p) {
        a[2 * p]     = _mm512_unpacklo_epi32(r[2 * p], r[2 * p + 1]);
        a[2 * p + 1] = _mm512_unpackhi_epi32(r[2 * p], r[2 * p + 1]);
    }
    for (int q = 0; q < 4; ++q) {
        b[4 * q + 0] = _mm512_unpacklo_epi64(a[4 * q + 0], a[4 * q + 2]);
        b[4 * q + 1] = _mm512_unpackhi_epi64(a[4 * q + 0], a[4 * q + 2]);
        b[4 * q + 2] = _mm512_unpacklo_epi64(a[4 * q + 1], a[4 * q + 3]);
        b[4 * q + 3] = _mm512_unpackhi_epi64(a[4 * q + 1], a[4 * q + 3]);
    }
    for (int c = 0; c < 4; ++c) {
        const __m512i c0 = _mm512_shuffle_i32x4(b[0 + c],  b[4 + c],  0x44);
        const __m512i c1 = _mm512_shuffle_i32x4(b[0 + c],  b[4 + c],  0xEE);
        const __m512i c2 = _mm512_shuffle_i32x4(b[8 + c],  b[12 + c], 0x44);
        const __m512i c3 = _mm512_shuffle_i32x4(b[8 + c],  b[12 + c], 0xEE);
        _mm512_store_si512((__m512i*) dst0[0 + c], _mm512_shuffle_i32x4(c0, c2, 0x88));
        _mm512_store_si512((__m512i*) dst0[4 + c], _mm512_shuffle_i32x4(c0, c2, 0xDD));
        _mm512_store_si512((__m512i*) dst1[0 + c], _mm512_shuffle_i32x4(c1, c3, 0x88));
        _mm512_store_si512((__m512i*) dst1[4 + c], _mm512_shuffle_i32x4(c1, c3, 0xDD));
    }
}

template <int TY>
inline void xa_unpack_tile(const uint8_t* w_base, size_t row_bytes, int r0, int count,
                           int sb0, int sb_cnt, bool vp,
                           uint32_t (&wcols)[kXaSbTile][8][16],
                           float (&wsc0)[kXaSbTile][16],
                           float (&wsc1)[kXaSbTile][16]) noexcept {
    constexpr int BBYTES = Fmt<TY>::bytes;
    const __m512i neutral = _mm512_set1_epi32((int) 0x80808080u);
    const int nb_tile = sb_cnt >> 3;
    const int bi0 = sb0 >> 3;
    for (int bi = 0; bi < nb_tile; ++bi) {
        float row_d[16];
        const uint8_t* row_blk[16];
        for (int i = 0; i < count; ++i) {
            row_blk[i] = w_base + (size_t) (r0 + i) * row_bytes + (size_t) (bi0 + bi) * BBYTES;
            row_d[i] = h2f(u16(row_blk[i]));
        }
        for (int j = 0; j < 4; ++j) {
            const int s0 = bi * 8 + 2 * j;
            const int s1 = s0 + 1;
            __m512i raw_v[16];
            for (int i = 0; i < count; ++i) {
                float a0, a1, b0, b1;
                xa_decode_chunk<TY>(row_blk[i], j, row_d[i], vp, raw_v[i], a0, a1, b0, b1);
                wsc0[s0][i] = a0;
                wsc0[s1][i] = b0;
                if constexpr (xa_k16<TY>()) {
                    wsc1[s0][i] = a1;
                    wsc1[s1][i] = b1;
                }
            }
            for (int i = count; i < 16; ++i) {
                wsc0[s0][i] = 0.0f;
                wsc0[s1][i] = 0.0f;
                if constexpr (xa_k16<TY>()) {
                    wsc1[s0][i] = 0.0f;
                    wsc1[s1][i] = 0.0f;
                }
                raw_v[i] = neutral;
            }
            transpose16x16_u32_store(raw_v, wcols[s0], wcols[s1]);
        }
    }
}

template <int TY, typename WriteOut>
inline void xa_proj_16rows_impl(const uint8_t* w_base, size_t row_bytes, int r0, int count, int n_sb,
                                const int32_t* act_q_sb, int nt,
                                const float* act_dx_sb, const int32_t* act_sum32_sb,
                                const int32_t* act_sum0_sb, const int32_t* act_sum1_sb,
                                float* acc_buf, bool vp, WriteOut&& write_out) noexcept {
    alignas(64) uint32_t wcols[kXaSbTile][8][16];
    alignas(64) float wsc0[kXaSbTile][16];
    alignas(64) float wsc1[kXaSbTile][16];

    for (int sb0 = 0; sb0 < n_sb; sb0 += kXaSbTile) {
        const int sb_cnt = (n_sb - sb0) < kXaSbTile ? (n_sb - sb0) : kXaSbTile;
        xa_unpack_tile<TY>(w_base, row_bytes, r0, count, sb0, sb_cnt, vp, wcols, wsc0, wsc1);
        const bool first_sb = (sb0 == 0);
        const bool last_sb = (sb0 + sb_cnt == n_sb);

        int t0 = 0;
        for (; t0 + 8 <= nt; t0 += 8) {
            __m512 acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7;
            if (first_sb) {
                acc0 = acc1 = acc2 = acc3 = acc4 = acc5 = acc6 = acc7 = _mm512_setzero_ps();
            } else {
                const float* ab = acc_buf + (size_t) t0 * 16;
                acc0 = _mm512_load_ps(ab + 0 * 16); acc1 = _mm512_load_ps(ab + 1 * 16);
                acc2 = _mm512_load_ps(ab + 2 * 16); acc3 = _mm512_load_ps(ab + 3 * 16);
                acc4 = _mm512_load_ps(ab + 4 * 16); acc5 = _mm512_load_ps(ab + 5 * 16);
                acc6 = _mm512_load_ps(ab + 6 * 16); acc7 = _mm512_load_ps(ab + 7 * 16);
            }
            const int32_t* aq = act_q_sb + ((size_t) sb0 * (size_t) nt + (size_t) t0) * 8u;
            const float* adx = act_dx_sb + (size_t) sb0 * (size_t) nt + (size_t) t0;
            const int32_t* asum = act_sum32_sb + (size_t) sb0 * (size_t) nt + (size_t) t0;
            const int32_t* as0 = act_sum0_sb + (size_t) sb0 * (size_t) nt + (size_t) t0;
            const int32_t* as1 = act_sum1_sb + (size_t) sb0 * (size_t) nt + (size_t) t0;
            const size_t aq_step = (size_t) nt * 8u;

            for (int s = 0; s < sb_cnt; ++s) {
                const __m512 sc0_v = _mm512_load_ps(wsc0[s]);
                if constexpr (xa_k16<TY>()) {
                    const __m512 sc1_v = _mm512_load_ps(wsc1[s]);
                    __m512i d0 = _mm512_setzero_si512(), d1 = _mm512_setzero_si512();
                    __m512i d2 = _mm512_setzero_si512(), d3 = _mm512_setzero_si512();
                    __m512i d4 = _mm512_setzero_si512(), d5 = _mm512_setzero_si512();
                    __m512i d6 = _mm512_setzero_si512(), d7 = _mm512_setzero_si512();
                    for (int k = 0; k < 4; ++k) {
                        const __m512i wk = _mm512_load_si512((const __m512i*) wcols[s][k]);
                        d0 = _mm512_dpbusd_epi32(d0, wk, _mm512_set1_epi32(aq[0 * 8 + k]));
                        d1 = _mm512_dpbusd_epi32(d1, wk, _mm512_set1_epi32(aq[1 * 8 + k]));
                        d2 = _mm512_dpbusd_epi32(d2, wk, _mm512_set1_epi32(aq[2 * 8 + k]));
                        d3 = _mm512_dpbusd_epi32(d3, wk, _mm512_set1_epi32(aq[3 * 8 + k]));
                        d4 = _mm512_dpbusd_epi32(d4, wk, _mm512_set1_epi32(aq[4 * 8 + k]));
                        d5 = _mm512_dpbusd_epi32(d5, wk, _mm512_set1_epi32(aq[5 * 8 + k]));
                        d6 = _mm512_dpbusd_epi32(d6, wk, _mm512_set1_epi32(aq[6 * 8 + k]));
                        d7 = _mm512_dpbusd_epi32(d7, wk, _mm512_set1_epi32(aq[7 * 8 + k]));
                    }
                    const __m512 v0 = _mm512_mul_ps(sc0_v, _mm512_cvtepi32_ps(_mm512_sub_epi32(d0, _mm512_set1_epi32(as0[0]))));
                    const __m512 v1 = _mm512_mul_ps(sc0_v, _mm512_cvtepi32_ps(_mm512_sub_epi32(d1, _mm512_set1_epi32(as0[1]))));
                    const __m512 v2 = _mm512_mul_ps(sc0_v, _mm512_cvtepi32_ps(_mm512_sub_epi32(d2, _mm512_set1_epi32(as0[2]))));
                    const __m512 v3 = _mm512_mul_ps(sc0_v, _mm512_cvtepi32_ps(_mm512_sub_epi32(d3, _mm512_set1_epi32(as0[3]))));
                    const __m512 v4 = _mm512_mul_ps(sc0_v, _mm512_cvtepi32_ps(_mm512_sub_epi32(d4, _mm512_set1_epi32(as0[4]))));
                    const __m512 v5 = _mm512_mul_ps(sc0_v, _mm512_cvtepi32_ps(_mm512_sub_epi32(d5, _mm512_set1_epi32(as0[5]))));
                    const __m512 v6 = _mm512_mul_ps(sc0_v, _mm512_cvtepi32_ps(_mm512_sub_epi32(d6, _mm512_set1_epi32(as0[6]))));
                    const __m512 v7 = _mm512_mul_ps(sc0_v, _mm512_cvtepi32_ps(_mm512_sub_epi32(d7, _mm512_set1_epi32(as0[7]))));
                    d0 = _mm512_setzero_si512(); d1 = _mm512_setzero_si512();
                    d2 = _mm512_setzero_si512(); d3 = _mm512_setzero_si512();
                    d4 = _mm512_setzero_si512(); d5 = _mm512_setzero_si512();
                    d6 = _mm512_setzero_si512(); d7 = _mm512_setzero_si512();
                    for (int k = 4; k < 8; ++k) {
                        const __m512i wk = _mm512_load_si512((const __m512i*) wcols[s][k]);
                        d0 = _mm512_dpbusd_epi32(d0, wk, _mm512_set1_epi32(aq[0 * 8 + k]));
                        d1 = _mm512_dpbusd_epi32(d1, wk, _mm512_set1_epi32(aq[1 * 8 + k]));
                        d2 = _mm512_dpbusd_epi32(d2, wk, _mm512_set1_epi32(aq[2 * 8 + k]));
                        d3 = _mm512_dpbusd_epi32(d3, wk, _mm512_set1_epi32(aq[3 * 8 + k]));
                        d4 = _mm512_dpbusd_epi32(d4, wk, _mm512_set1_epi32(aq[4 * 8 + k]));
                        d5 = _mm512_dpbusd_epi32(d5, wk, _mm512_set1_epi32(aq[5 * 8 + k]));
                        d6 = _mm512_dpbusd_epi32(d6, wk, _mm512_set1_epi32(aq[6 * 8 + k]));
                        d7 = _mm512_dpbusd_epi32(d7, wk, _mm512_set1_epi32(aq[7 * 8 + k]));
                    }
                    acc0 = _mm512_fmadd_ps(_mm512_set1_ps(adx[0]), _mm512_fmadd_ps(sc1_v, _mm512_cvtepi32_ps(_mm512_sub_epi32(d0, _mm512_set1_epi32(as1[0]))), v0), acc0);
                    acc1 = _mm512_fmadd_ps(_mm512_set1_ps(adx[1]), _mm512_fmadd_ps(sc1_v, _mm512_cvtepi32_ps(_mm512_sub_epi32(d1, _mm512_set1_epi32(as1[1]))), v1), acc1);
                    acc2 = _mm512_fmadd_ps(_mm512_set1_ps(adx[2]), _mm512_fmadd_ps(sc1_v, _mm512_cvtepi32_ps(_mm512_sub_epi32(d2, _mm512_set1_epi32(as1[2]))), v2), acc2);
                    acc3 = _mm512_fmadd_ps(_mm512_set1_ps(adx[3]), _mm512_fmadd_ps(sc1_v, _mm512_cvtepi32_ps(_mm512_sub_epi32(d3, _mm512_set1_epi32(as1[3]))), v3), acc3);
                    acc4 = _mm512_fmadd_ps(_mm512_set1_ps(adx[4]), _mm512_fmadd_ps(sc1_v, _mm512_cvtepi32_ps(_mm512_sub_epi32(d4, _mm512_set1_epi32(as1[4]))), v4), acc4);
                    acc5 = _mm512_fmadd_ps(_mm512_set1_ps(adx[5]), _mm512_fmadd_ps(sc1_v, _mm512_cvtepi32_ps(_mm512_sub_epi32(d5, _mm512_set1_epi32(as1[5]))), v5), acc5);
                    acc6 = _mm512_fmadd_ps(_mm512_set1_ps(adx[6]), _mm512_fmadd_ps(sc1_v, _mm512_cvtepi32_ps(_mm512_sub_epi32(d6, _mm512_set1_epi32(as1[6]))), v6), acc6);
                    acc7 = _mm512_fmadd_ps(_mm512_set1_ps(adx[7]), _mm512_fmadd_ps(sc1_v, _mm512_cvtepi32_ps(_mm512_sub_epi32(d7, _mm512_set1_epi32(as1[7]))), v7), acc7);
                } else {
                    __m512i d0 = _mm512_setzero_si512(), d1 = _mm512_setzero_si512();
                    __m512i d2 = _mm512_setzero_si512(), d3 = _mm512_setzero_si512();
                    __m512i d4 = _mm512_setzero_si512(), d5 = _mm512_setzero_si512();
                    __m512i d6 = _mm512_setzero_si512(), d7 = _mm512_setzero_si512();
                    for (int k = 0; k < 8; ++k) {
                        const __m512i wk = _mm512_load_si512((const __m512i*) wcols[s][k]);
                        d0 = _mm512_dpbusd_epi32(d0, wk, _mm512_set1_epi32(aq[0 * 8 + k]));
                        d1 = _mm512_dpbusd_epi32(d1, wk, _mm512_set1_epi32(aq[1 * 8 + k]));
                        d2 = _mm512_dpbusd_epi32(d2, wk, _mm512_set1_epi32(aq[2 * 8 + k]));
                        d3 = _mm512_dpbusd_epi32(d3, wk, _mm512_set1_epi32(aq[3 * 8 + k]));
                        d4 = _mm512_dpbusd_epi32(d4, wk, _mm512_set1_epi32(aq[4 * 8 + k]));
                        d5 = _mm512_dpbusd_epi32(d5, wk, _mm512_set1_epi32(aq[5 * 8 + k]));
                        d6 = _mm512_dpbusd_epi32(d6, wk, _mm512_set1_epi32(aq[6 * 8 + k]));
                        d7 = _mm512_dpbusd_epi32(d7, wk, _mm512_set1_epi32(aq[7 * 8 + k]));
                    }
                    acc0 = _mm512_fmadd_ps(_mm512_mul_ps(sc0_v, _mm512_set1_ps(adx[0])), _mm512_cvtepi32_ps(_mm512_sub_epi32(d0, _mm512_set1_epi32(asum[0]))), acc0);
                    acc1 = _mm512_fmadd_ps(_mm512_mul_ps(sc0_v, _mm512_set1_ps(adx[1])), _mm512_cvtepi32_ps(_mm512_sub_epi32(d1, _mm512_set1_epi32(asum[1]))), acc1);
                    acc2 = _mm512_fmadd_ps(_mm512_mul_ps(sc0_v, _mm512_set1_ps(adx[2])), _mm512_cvtepi32_ps(_mm512_sub_epi32(d2, _mm512_set1_epi32(asum[2]))), acc2);
                    acc3 = _mm512_fmadd_ps(_mm512_mul_ps(sc0_v, _mm512_set1_ps(adx[3])), _mm512_cvtepi32_ps(_mm512_sub_epi32(d3, _mm512_set1_epi32(asum[3]))), acc3);
                    acc4 = _mm512_fmadd_ps(_mm512_mul_ps(sc0_v, _mm512_set1_ps(adx[4])), _mm512_cvtepi32_ps(_mm512_sub_epi32(d4, _mm512_set1_epi32(asum[4]))), acc4);
                    acc5 = _mm512_fmadd_ps(_mm512_mul_ps(sc0_v, _mm512_set1_ps(adx[5])), _mm512_cvtepi32_ps(_mm512_sub_epi32(d5, _mm512_set1_epi32(asum[5]))), acc5);
                    acc6 = _mm512_fmadd_ps(_mm512_mul_ps(sc0_v, _mm512_set1_ps(adx[6])), _mm512_cvtepi32_ps(_mm512_sub_epi32(d6, _mm512_set1_epi32(asum[6]))), acc6);
                    acc7 = _mm512_fmadd_ps(_mm512_mul_ps(sc0_v, _mm512_set1_ps(adx[7])), _mm512_cvtepi32_ps(_mm512_sub_epi32(d7, _mm512_set1_epi32(asum[7]))), acc7);
                }
                aq += aq_step;
                adx += nt;
                asum += nt;
                as0 += nt;
                as1 += nt;
            }
            if (!last_sb) {
                float* ab = acc_buf + (size_t) t0 * 16;
                _mm512_store_ps(ab + 0 * 16, acc0); _mm512_store_ps(ab + 1 * 16, acc1);
                _mm512_store_ps(ab + 2 * 16, acc2); _mm512_store_ps(ab + 3 * 16, acc3);
                _mm512_store_ps(ab + 4 * 16, acc4); _mm512_store_ps(ab + 5 * 16, acc5);
                _mm512_store_ps(ab + 6 * 16, acc6); _mm512_store_ps(ab + 7 * 16, acc7);
            } else {
                write_out(t0 + 0, acc0, count); write_out(t0 + 1, acc1, count);
                write_out(t0 + 2, acc2, count); write_out(t0 + 3, acc3, count);
                write_out(t0 + 4, acc4, count); write_out(t0 + 5, acc5, count);
                write_out(t0 + 6, acc6, count); write_out(t0 + 7, acc7, count);
            }
        }
        if (t0 < nt) {
            const int rem = nt - t0;
            __m512 acc[8];
            if (first_sb) {
                for (int t = 0; t < rem; ++t) acc[t] = _mm512_setzero_ps();
            } else {
                for (int t = 0; t < rem; ++t) acc[t] = _mm512_load_ps(acc_buf + (size_t) (t0 + t) * 16);
            }
            const int32_t* aq = act_q_sb + ((size_t) sb0 * (size_t) nt + (size_t) t0) * 8u;
            const float* adx = act_dx_sb + (size_t) sb0 * (size_t) nt + (size_t) t0;
            const int32_t* asum = act_sum32_sb + (size_t) sb0 * (size_t) nt + (size_t) t0;
            const int32_t* as0 = act_sum0_sb + (size_t) sb0 * (size_t) nt + (size_t) t0;
            const int32_t* as1 = act_sum1_sb + (size_t) sb0 * (size_t) nt + (size_t) t0;
            const size_t aq_step = (size_t) nt * 8u;
            for (int s = 0; s < sb_cnt; ++s) {
                const __m512 sc0_v = _mm512_load_ps(wsc0[s]);
                const __m512 sc1_v = xa_k16<TY>() ? _mm512_load_ps(wsc1[s]) : _mm512_setzero_ps();
                if constexpr (xa_k16<TY>()) {
                    __m512i d0[8], d1[8];
                    for (int t = 0; t < rem; ++t) { d0[t] = _mm512_setzero_si512(); d1[t] = _mm512_setzero_si512(); }
                    for (int k = 0; k < 4; ++k) {
                        const __m512i wk = _mm512_load_si512((const __m512i*) wcols[s][k]);
                        for (int t = 0; t < rem; ++t) d0[t] = _mm512_dpbusd_epi32(d0[t], wk, _mm512_set1_epi32(aq[t * 8 + k]));
                    }
                    for (int k = 4; k < 8; ++k) {
                        const __m512i wk = _mm512_load_si512((const __m512i*) wcols[s][k]);
                        for (int t = 0; t < rem; ++t) d1[t] = _mm512_dpbusd_epi32(d1[t], wk, _mm512_set1_epi32(aq[t * 8 + k]));
                    }
                    for (int t = 0; t < rem; ++t) {
                        const __m512 v = _mm512_fmadd_ps(sc1_v, _mm512_cvtepi32_ps(_mm512_sub_epi32(d1[t], _mm512_set1_epi32(as1[t]))),
                                                         _mm512_mul_ps(sc0_v, _mm512_cvtepi32_ps(_mm512_sub_epi32(d0[t], _mm512_set1_epi32(as0[t])))));
                        acc[t] = _mm512_fmadd_ps(_mm512_set1_ps(adx[t]), v, acc[t]);
                    }
                } else {
                    __m512i d[8];
                    for (int t = 0; t < rem; ++t) d[t] = _mm512_setzero_si512();
                    for (int k = 0; k < 8; ++k) {
                        const __m512i wk = _mm512_load_si512((const __m512i*) wcols[s][k]);
                        for (int t = 0; t < rem; ++t) d[t] = _mm512_dpbusd_epi32(d[t], wk, _mm512_set1_epi32(aq[t * 8 + k]));
                    }
                    for (int t = 0; t < rem; ++t) {
                        acc[t] = _mm512_fmadd_ps(_mm512_mul_ps(sc0_v, _mm512_set1_ps(adx[t])),
                                                 _mm512_cvtepi32_ps(_mm512_sub_epi32(d[t], _mm512_set1_epi32(asum[t]))), acc[t]);
                    }
                }
                aq += aq_step;
                adx += nt;
                asum += nt;
                as0 += nt;
                as1 += nt;
            }
            if (!last_sb) {
                for (int t = 0; t < rem; ++t) _mm512_store_ps(acc_buf + (size_t) (t0 + t) * 16, acc[t]);
            } else {
                for (int t = 0; t < rem; ++t) write_out(t0 + t, acc[t], count);
            }
        }
    }
}

template <typename WriteOut>
inline void xa_proj_16rows(int type, const uint8_t* w_base, size_t row_bytes, int r0, int count, int n_sb,
                           const int32_t* act_q_sb, int nt,
                           const float* act_dx_sb, const int32_t* act_sum32_sb,
                           const int32_t* act_sum0_sb, const int32_t* act_sum1_sb,
                           float* acc_buf, bool vp, WriteOut&& write_out) noexcept {
    switch (type) {
        case 16: xa_proj_16rows_impl<16>(w_base, row_bytes, r0, count, n_sb, act_q_sb, nt, act_dx_sb, act_sum32_sb, act_sum0_sb, act_sum1_sb, acc_buf, vp, write_out); break;
        case 17: xa_proj_16rows_impl<17>(w_base, row_bytes, r0, count, n_sb, act_q_sb, nt, act_dx_sb, act_sum32_sb, act_sum0_sb, act_sum1_sb, acc_buf, vp, write_out); break;
        case 18: xa_proj_16rows_impl<18>(w_base, row_bytes, r0, count, n_sb, act_q_sb, nt, act_dx_sb, act_sum32_sb, act_sum0_sb, act_sum1_sb, acc_buf, vp, write_out); break;
        case 21: xa_proj_16rows_impl<21>(w_base, row_bytes, r0, count, n_sb, act_q_sb, nt, act_dx_sb, act_sum32_sb, act_sum0_sb, act_sum1_sb, acc_buf, vp, write_out); break;
        case 22: xa_proj_16rows_impl<22>(w_base, row_bytes, r0, count, n_sb, act_q_sb, nt, act_dx_sb, act_sum32_sb, act_sum0_sb, act_sum1_sb, acc_buf, vp, write_out); break;
        default: break;
    }
}

struct XaScratch {
    std::vector<int32_t> act_q, h_q;
    std::vector<float> act_dx, h_dx, dm_local, buf_pool;
    std::vector<int32_t> act_sum32, act_sum0, act_sum1;
    std::vector<int32_t> h_sum32, h_sum0, h_sum1;
};

}  // namespace

void iq512_xa_expert_acc(int gu_type, int d_type, int n_embd, int n_ff, const uint8_t* blob,
                         size_t gu_row, size_t up_off, size_t down_off, size_t d_row,
                         const uint8_t* xa_base, size_t xa_row_bytes,
                         const int32_t* local_tok, const float* local_w, int nt,
                         float* acc_base, std::atomic_flag* stripe_locks) {
    if (nt <= 0) return;
    static thread_local XaScratch sc;
    const bool vp = zen5 && has_vpopcnt();
    const int n_sb_gu = n_embd / 32;
    const int n_sb_d = n_ff / 32;
    const bool gu_k16 = (gu_type == 17 || gu_type == 22);
    const size_t max_gu_sb = (size_t) kXaMaxBatch * (size_t) n_sb_gu;
    const size_t max_d_sb = (size_t) kXaMaxBatch * (size_t) n_sb_d;
    if (sc.act_dx.size() < max_gu_sb) {
        sc.act_q.resize(max_gu_sb * 8u);
        sc.act_dx.resize(max_gu_sb);
        sc.act_sum32.resize(max_gu_sb);
        sc.act_sum0.resize(max_gu_sb);
        sc.act_sum1.resize(max_gu_sb);
    }
    if (sc.h_dx.size() < max_d_sb) {
        sc.h_q.resize(max_d_sb * 8u);
        sc.h_dx.resize(max_d_sb);
        sc.h_sum32.resize(max_d_sb);
        sc.h_sum0.resize(max_d_sb);
        sc.h_sum1.resize(max_d_sb);
    }
    const int down_strip = n_embd < kXaDownStrip ? n_embd : kXaDownStrip;
    const size_t dm_need = (size_t) kXaMaxBatch * (size_t) down_strip;
    if (sc.dm_local.size() < dm_need) sc.dm_local.resize(dm_need);
    constexpr size_t kBufFloats = (size_t) kXaMaxBatch * 16u;
    if (sc.buf_pool.size() < 5u * kBufFloats + 16u) sc.buf_pool.resize(5u * kBufFloats + 16u);
    float* const pool_al = reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(sc.buf_pool.data()) + 63u) & ~uintptr_t(63));
    float* const acc_buf = pool_al;
    float* const g0_buf  = pool_al + 1u * kBufFloats;
    float* const u0_buf  = pool_al + 2u * kBufFloats;
    float* const g1_buf  = pool_al + 3u * kBufFloats;
    float* const u1_buf  = pool_al + 4u * kBufFloats;

    const uint8_t* gate_w = blob;
    const uint8_t* up_w = blob + up_off;
    const uint8_t* down_w = blob + down_off;
    const __m512 abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m512i v_min127 = _mm512_set1_epi32(-127);
    const __m512i v_max127 = _mm512_set1_epi32(127);

    for (int b0 = 0; b0 < nt; b0 += kXaMaxBatch) {
        const int nb = (nt - b0) < kXaMaxBatch ? (nt - b0) : kXaMaxBatch;
        // Pack [sb][t][32] activations & pre-shifted (<< 7) sums ONCE into L2-resident contiguous buffers.
        const int nblk64 = n_sb_gu >> 1;
        for (int t = 0; t < nb; ++t) {
            const uint8_t* xp = xa_base + (size_t) local_tok[b0 + t] * xa_row_bytes;
            for (int blk64 = 0; blk64 < nblk64; ++blk64) {
                const uint8_t* ch = xp + (size_t) blk64 * 80u;
                const size_t i0 = (size_t) (2 * blk64) * (size_t) nb + (size_t) t;
                const size_t i1 = i0 + (size_t) nb;
                _mm256_storeu_si256((__m256i*) (sc.act_q.data() + i0 * 8u), _mm256_loadu_si256((const __m256i*) ch));
                _mm256_storeu_si256((__m256i*) (sc.act_q.data() + i1 * 8u), _mm256_loadu_si256((const __m256i*) (ch + 32)));
                float meta[4];
                std::memcpy(meta, ch + 64, 16);
                sc.act_dx[i0] = meta[0];
                sc.act_dx[i1] = meta[1];
                if (gu_k16) {
                    int32_t s0a, s1a, s0b, s1b;
                    sum16x2_i8(ch, s0a, s1a);
                    sum16x2_i8(ch + 32, s0b, s1b);
                    sc.act_sum0[i0] = s0a << 7;
                    sc.act_sum1[i0] = s1a << 7;
                    sc.act_sum0[i1] = s0b << 7;
                    sc.act_sum1[i1] = s1b << 7;
                } else {
                    sc.act_sum32[i0] = ((int32_t) meta[2]) << 7;
                    sc.act_sum32[i1] = ((int32_t) meta[3]) << 7;
                }
            }
        }

        // ---- Gate + Up + AVX-512 SwiGLU + AVX-512 round-to-nearest-even H quantization (32 features per step)
        for (int f0 = 0; f0 < n_ff; f0 += 32) {
            const int c0 = (n_ff - f0) < 16 ? (n_ff - f0) : 16;
            const int c1 = (n_ff - (f0 + 16)) > 0 ? ((n_ff - (f0 + 16)) < 16 ? (n_ff - (f0 + 16)) : 16) : 0;
            xa_proj_16rows(gu_type, gate_w, gu_row, f0, c0, n_sb_gu, sc.act_q.data(), nb,
                           sc.act_dx.data(), sc.act_sum32.data(), sc.act_sum0.data(), sc.act_sum1.data(),
                           acc_buf, vp,
                           [&](int t, __m512 v, int) noexcept { _mm512_store_ps(g0_buf + (size_t) t * 16, v); });
            xa_proj_16rows(gu_type, up_w, gu_row, f0, c0, n_sb_gu, sc.act_q.data(), nb,
                           sc.act_dx.data(), sc.act_sum32.data(), sc.act_sum0.data(), sc.act_sum1.data(),
                           acc_buf, vp,
                           [&](int t, __m512 v, int) noexcept { _mm512_store_ps(u0_buf + (size_t) t * 16, v); });
            if (c1 > 0) {
                xa_proj_16rows(gu_type, gate_w, gu_row, f0 + 16, c1, n_sb_gu, sc.act_q.data(), nb,
                               sc.act_dx.data(), sc.act_sum32.data(), sc.act_sum0.data(), sc.act_sum1.data(),
                               acc_buf, vp,
                               [&](int t, __m512 v, int) noexcept { _mm512_store_ps(g1_buf + (size_t) t * 16, v); });
                xa_proj_16rows(gu_type, up_w, gu_row, f0 + 16, c1, n_sb_gu, sc.act_q.data(), nb,
                               sc.act_dx.data(), sc.act_sum32.data(), sc.act_sum0.data(), sc.act_sum1.data(),
                               acc_buf, vp,
                               [&](int t, __m512 v, int) noexcept { _mm512_store_ps(u1_buf + (size_t) t * 16, v); });
            }
            const int sb = f0 >> 5;
            const __mmask16 m0 = c0 == 16 ? (__mmask16) 0xFFFFu : (__mmask16) ((1u << c0) - 1u);
            const __mmask16 m1 = c1 == 16 ? (__mmask16) 0xFFFFu : (c1 > 0 ? (__mmask16) ((1u << c1) - 1u) : (__mmask16) 0u);
            for (int t = 0; t < nb; ++t) {
                const __m512 h0 = _mm512_maskz_mov_ps(m0, silu_mul_512(_mm512_load_ps(g0_buf + (size_t) t * 16),
                                                                       _mm512_load_ps(u0_buf + (size_t) t * 16)));
                const __m512 h1 = c1 > 0 ? _mm512_maskz_mov_ps(m1, silu_mul_512(_mm512_load_ps(g1_buf + (size_t) t * 16),
                                                                                _mm512_load_ps(u1_buf + (size_t) t * 16)))
                                         : _mm512_setzero_ps();
                const float am = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_and_ps(h0, abs_mask),
                                                                    _mm512_and_ps(h1, abs_mask)));
                const size_t hidx = (size_t) sb * (size_t) nb + (size_t) t;
                uint8_t* hdst = reinterpret_cast<uint8_t*>(sc.h_q.data() + hidx * 8u);
                if (am > 0.0f && std::isfinite(am)) {
                    const __m512 inv = _mm512_set1_ps(127.0f / am);
                    const __m512i q0 = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(h0, inv)), v_min127), v_max127);
                    const __m512i q1 = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(h1, inv)), v_min127), v_max127);
                    _mm_storeu_si128((__m128i*) hdst, _mm512_cvtepi32_epi8(q0));
                    _mm_storeu_si128((__m128i*) (hdst + 16), _mm512_cvtepi32_epi8(q1));
                    const int32_t s0 = _mm512_reduce_add_epi32(q0);
                    const int32_t s1 = _mm512_reduce_add_epi32(q1);
                    sc.h_dx[hidx] = am / 127.0f;
                    sc.h_sum0[hidx] = s0 << 7;
                    sc.h_sum1[hidx] = s1 << 7;
                    sc.h_sum32[hidx] = (s0 + s1) << 7;
                } else {
                    _mm256_storeu_si256((__m256i*) hdst, _mm256_setzero_si256());
                    sc.h_dx[hidx] = 0.0f;
                    sc.h_sum0[hidx] = 0;
                    sc.h_sum1[hidx] = 0;
                    sc.h_sum32[hidx] = 0;
                }
            }
        }

        // ---- Down projection + weighted scatter-add tiled in L2-resident output-row strips (<= 512 cols)
        for (int r_base = 0; r_base < n_embd; r_base += down_strip) {
            const int strip_n = (n_embd - r_base) < down_strip ? (n_embd - r_base) : down_strip;
            for (int r_off = 0; r_off < strip_n; r_off += 16) {
                const int cnt = (strip_n - r_off) < 16 ? (strip_n - r_off) : 16;
                xa_proj_16rows(d_type, down_w, d_row, r_base + r_off, cnt, n_sb_d, sc.h_q.data(), nb,
                               sc.h_dx.data(), sc.h_sum32.data(), sc.h_sum0.data(), sc.h_sum1.data(),
                               acc_buf, vp,
                               [&](int t, __m512 v, int nout) noexcept {
                                   float* dst = sc.dm_local.data() + (size_t) t * (size_t) strip_n + (size_t) r_off;
                                   if (nout == 16) _mm512_storeu_ps(dst, v);
                                   else {
                                       alignas(64) float tmp[16];
                                       _mm512_store_ps(tmp, v);
                                       std::memcpy(dst, tmp, (size_t) nout * sizeof(float));
                                   }
                               });
            }
            for (int t = 0; t < nb; ++t) {
                const int32_t tok = local_tok[b0 + t];
                const __m512 wv = _mm512_set1_ps(local_w[b0 + t]);
                const float* src = sc.dm_local.data() + (size_t) t * (size_t) strip_n;
                float* dst = acc_base + (size_t) tok * (size_t) n_embd + (size_t) r_base;
                std::atomic_flag& lk = stripe_locks[tok >> 4];
                while (lk.test_and_set(std::memory_order_acquire)) { _mm_pause(); }
                int c = 0;
                for (; c + 64 <= strip_n; c += 64) {
                    _mm512_storeu_ps(dst + c + 0,  _mm512_fmadd_ps(wv, _mm512_loadu_ps(src + c + 0),  _mm512_loadu_ps(dst + c + 0)));
                    _mm512_storeu_ps(dst + c + 16, _mm512_fmadd_ps(wv, _mm512_loadu_ps(src + c + 16), _mm512_loadu_ps(dst + c + 16)));
                    _mm512_storeu_ps(dst + c + 32, _mm512_fmadd_ps(wv, _mm512_loadu_ps(src + c + 32), _mm512_loadu_ps(dst + c + 32)));
                    _mm512_storeu_ps(dst + c + 48, _mm512_fmadd_ps(wv, _mm512_loadu_ps(src + c + 48), _mm512_loadu_ps(dst + c + 48)));
                }
                for (; c + 16 <= strip_n; c += 16)
                    _mm512_storeu_ps(dst + c, _mm512_fmadd_ps(wv, _mm512_loadu_ps(src + c), _mm512_loadu_ps(dst + c)));
                for (; c < strip_n; ++c) dst[c] = std::fma(local_w[b0 + t], src[c], dst[c]);
                lk.clear(std::memory_order_release);
            }
        }
    }
}

}  // namespace strata::kernels::cpu
