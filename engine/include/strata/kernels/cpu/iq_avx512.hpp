// include/strata/kernels/cpu/iq_avx512.hpp - plan v0.3 P6: AVX-512 multi-token dot products for the i-quant
// expert formats (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S) against Q8_K activations (ggml's block_q8_K).
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace strata::kernels::cpu {

bool iq512_supported(int ggml_type) noexcept;
/// Whether the grid lookups of these rows are gathers (the default where cpu_gather_fast(), STRATA_IQ_GATHER=1 / 0 force it): the
/// same words, so the same bits as the scalar lookups, and 1.3-2x faster where a gather is cheap (Sapphire Rapids).
bool iq512_gather_on() noexcept;
/// ff[t][r] = silu(gate_r . a[t]) * (up_r . a[t]), rows [r0, r1); gate rows at blob, up rows at blob + up_off.
void iq512_gu_rows(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                   int nt, float* const* ff, int r0, int r1);
/// out[t][r] = w_r . a[t], rows [r0, r1).
void iq512_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                float* const* out, int r0, int r1);

/// The DeepSeek-V4.1 CPU lane's rows (src/dsv41/ds4_gg_cpu.cpp): the same 64-value decode, summed in ggml's order, so a token's
/// dot is ggml-cpu's AVX2 vec_dot bit for bit at any number of tokens (1-6 in one pass, 7 and more as a prompt chunk's tiles).
/// The caller checks cpu_avx512_ok() (AVX-512 F/BW/VL/DQ/VNNI/VBMI).
bool iq512x_supported(int ggml_type) noexcept;
void iq512x_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                 float* const* out, int r0, int r1);

/// Singleton-equivalent accumulation for types 18, 21 and 22 (the linked ggml AVX2 order, one token or many); the caller
/// checks the linked ggml ISA.  Used only for window-invariant native arithmetic.
void iq512_reference_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                             const void* const* act, int nt, float* const* ff, int r0, int r1);

// Gate and up in one pass over the activations, ggml-cpu's dot order for every token (see iq_avx512.cpp)
bool iq512f_supported(int ggml_type) noexcept;
void iq512_fused_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                         float* const* ff, int r0, int r1);

// Q5_0 down rows, 512-bit, ggml-cpu's dot bit for bit (see iq_avx512.cpp)
void q50_512_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt, float* const* out, int r0, int r1);

/// Layer-major hybrid prefill (R34 P1): AVX-512 VNNI expert running directly on fused::quantize_act_native's
/// 80-byte-per-64-value activation layout (`xa`).  Covers IQ2_XXS(16), IQ2_XS(17), IQ3_XXS(18), IQ3_S(21), IQ2_S(22)
/// with 0-ULP dot parity against moe_fused_iq.cu.  Accumulates weighted down outputs into `acc_base` guarded by
/// `stripe_locks[local_tok[t] >> 4]`.
bool iq512_xa_supported(int gu_type, int d_type) noexcept;
void iq512_xa_expert_acc(int gu_type, int d_type, int n_embd, int n_ff, const uint8_t* blob,
                         size_t gu_row, size_t up_off, size_t down_off, size_t d_row,
                         const uint8_t* xa_base, size_t xa_row_bytes,
                         const int32_t* local_tok, const float* local_w, int nt,
                         float* acc_base, std::atomic_flag* stripe_locks);

}  // namespace strata::kernels::cpu
