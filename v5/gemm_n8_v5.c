/* v5 (vvariahb): v4(99.251 PB) + store ymm2 ahead of 160(%rdi) broadcast (.nops 48 preserved). */
/* v4 (vvariahb): v2/#7373 + rows 0..3 reduce ymm0 before ymm2 ahead of store (.nops 48 preserved). */
/* v2 (vvariahb): Derived from #7373 (apullin MIT); early hoist b67_swap + 152(%rdi) into dead ymm10/ymm11 + pipelined rows 4..7 k3 (.nops 48 preserved). */
/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 AutoPrize contributors
 *
 * 8 x 8 SGEMM for Zen 3, based on the two-accumulator kernel by tugay
 * (#3810), the schedules by saatvik-viniak (#3997, #4666, #5062),
 * tcb_dna (#4287, #4711), apullin (#5223, w175) and faddat (#5459).
 * Adapted from the Astra s3 broadcast pipeline. Start with row 3,
 * then feed rows 0..2 to the remaining three accumulator pairs.
 */
#include <stddef.h>

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
__attribute__((used, noinline))
static void n8d_fallback(const float *A, const float *B, float *C, int M, int N, int K)
#else
void challenge_gemm(const float *A, const float *B, float *C, int M, int N, int K)
#endif
{
    if (M <= 0 || N <= 0) return;
    for (int i = 0; i < M; ++i) {
        float *row = C + (size_t)i * N;
        for (int j = 0; j < N; ++j) row[j] = 0.0f;
        /* An empty inner dimension leaves the zero row intact. */
        for (int k = 0; k < K; ++k) {
            float a = A[(size_t)i * K + k];
            const float *b = B + (size_t)k * N;
            for (int j = 0; j < N; ++j) row[j] += a * b[j];
        }
    }
}

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
/* One private spill for this single-threaded kernel. Keep it clear of
 * the cache lines used by A, B and C on the benchmark's first page. */
__asm__(
  ".pushsection .bss\n"
  ".p2align 6\n"
  ".zero 1504\n"
  "b67_swap: .zero 32\n"
  ".popsection\n");

__asm__(".text\n.p2align 6\n.nops 48\n.globl challenge_gemm\n.type challenge_gemm, @function\nchallenge_gemm:\n"
  "cmpl $8, %ecx\n"
  "jne n8d_fallback\n"
  "cmpl $8, %r8d\n"
  "jne n8d_fallback\n"
  "cmpl $8, %r9d\n"
  "jne n8d_fallback\n"

/* For each k pair, make two vectors with alternating B rows. The
 * second vector swaps adjacent columns within each pair. */
  "vmovups 0(%rsi), %ymm9\n"
  "vblendps $0xAA, 32(%rsi), %ymm9, %ymm9\n"
  "vmovshdup 0(%rsi), %ymm8\n"
  "vmovsldup 32(%rsi), %ymm5\n"
  "vblendps $0xAA, %ymm5, %ymm8, %ymm8\n"
  "vmovups 64(%rsi), %ymm11\n"
  "vblendps $0xAA, 96(%rsi), %ymm11, %ymm11\n"
  "vmovshdup 64(%rsi), %ymm10\n"
  "vmovsldup 96(%rsi), %ymm5\n"
  "vblendps $0xAA, %ymm5, %ymm10, %ymm10\n"
  "vmovups 128(%rsi), %ymm13\n"
  "vblendps $0xAA, 160(%rsi), %ymm13, %ymm13\n"
  "vmovshdup 128(%rsi), %ymm12\n"
  "vmovsldup 160(%rsi), %ymm5\n"
  "vblendps $0xAA, %ymm5, %ymm12, %ymm12\n"
  "vmovups 192(%rsi), %ymm15\n"
  "vblendps $0xAA, 224(%rsi), %ymm15, %ymm15\n"
  "vmovshdup 192(%rsi), %ymm14\n"
  "vmovsldup 224(%rsi), %ymm5\n"
  /* Start the first A load before the last B blend. Multiply the odd
   * half first so the even result can overwrite this broadcast. */
  "vbroadcastsd 96(%rdi), %ymm0\n"
  "vblendps $0xAA, %ymm5, %ymm14, %ymm14\n"
  "vmovaps %ymm14, b67_swap(%rip)\n"

/* Process rows 3, 0, 1, 2. Each broadcast supplies two factors. */
  "vmulps %ymm8, %ymm0, %ymm1\n"
  "vmulps %ymm9, %ymm0, %ymm0\n"
  "vbroadcastsd 0(%rdi), %ymm14\n"
  "vmulps %ymm9, %ymm14, %ymm2\n"
  "vmulps %ymm8, %ymm14, %ymm3\n"
  "vbroadcastsd 32(%rdi), %ymm14\n"
  "vmulps %ymm9, %ymm14, %ymm4\n"
  "vmulps %ymm8, %ymm14, %ymm5\n"
  "vbroadcastsd 64(%rdi), %ymm14\n"
  "vmulps %ymm9, %ymm14, %ymm6\n"
  "vmulps %ymm8, %ymm14, %ymm7\n"
  "vbroadcastsd 104(%rdi), %ymm14\n"
  "vfmadd231ps %ymm11, %ymm14, %ymm0\n"
  "vfmadd231ps %ymm10, %ymm14, %ymm1\n"
  "vbroadcastsd 8(%rdi), %ymm14\n"
  "vfmadd231ps %ymm11, %ymm14, %ymm2\n"
  "vfmadd231ps %ymm10, %ymm14, %ymm3\n"
  "vbroadcastsd 40(%rdi), %ymm14\n"
  "vfmadd231ps %ymm11, %ymm14, %ymm4\n"
  "vfmadd231ps %ymm10, %ymm14, %ymm5\n"
  "vbroadcastsd 72(%rdi), %ymm14\n"
  "vfmadd231ps %ymm11, %ymm14, %ymm6\n"
  "vfmadd231ps %ymm10, %ymm14, %ymm7\n"
  "vbroadcastsd 112(%rdi), %ymm14\n"
  "vfmadd231ps %ymm13, %ymm14, %ymm0\n"
  "vfmadd231ps %ymm12, %ymm14, %ymm1\n"
  "vbroadcastsd 16(%rdi), %ymm14\n"
  "vfmadd231ps %ymm13, %ymm14, %ymm2\n"
  "vfmadd231ps %ymm12, %ymm14, %ymm3\n"
  "vbroadcastsd 48(%rdi), %ymm14\n"
  "vfmadd231ps %ymm13, %ymm14, %ymm4\n"
  "vfmadd231ps %ymm12, %ymm14, %ymm5\n"
  "vbroadcastsd 80(%rdi), %ymm14\n"
  "vfmadd231ps %ymm13, %ymm14, %ymm6\n"
  "vfmadd231ps %ymm12, %ymm14, %ymm7\n"
  "vbroadcastsd 120(%rdi), %ymm14\n"
  "vfmadd231ps %ymm15, %ymm14, %ymm0\n"
  "vfmadd231ps b67_swap(%rip), %ymm14, %ymm1\n"
  "vbroadcastsd 24(%rdi), %ymm14\n"
  "vfmadd231ps %ymm15, %ymm14, %ymm2\n"
  "vfmadd231ps b67_swap(%rip), %ymm14, %ymm3\n"
  "vbroadcastsd 56(%rdi), %ymm14\n"
  "vfmadd231ps %ymm15, %ymm14, %ymm4\n"
  "vfmadd231ps b67_swap(%rip), %ymm14, %ymm5\n"
  "vbroadcastsd 88(%rdi), %ymm14\n"
  "vfmadd231ps %ymm15, %ymm14, %ymm6\n"
  "vfmadd231ps b67_swap(%rip), %ymm14, %ymm7\n"

/* Finish rows 0, 3, 2, 1. Start row 4 between the last two reductions,
 * then reuse each accumulator pair as soon as its store issues. */
  "vpshufd $0xB1, %ymm1, %ymm1\n"
  "vaddps %ymm1, %ymm0, %ymm0\n"
  "vpshufd $0xB1, %ymm3, %ymm3\n"
  "vaddps %ymm3, %ymm2, %ymm2\n"
  "vpshufd $0xB1, %ymm7, %ymm7\n"
  "vaddps %ymm7, %ymm6, %ymm6\n"
  "vbroadcastsd 128(%rdi), %ymm14\n"
  "vmovups %ymm0, 96(%rdx)\n"
  "vmulps %ymm9, %ymm14, %ymm0\n"
  "vmulps %ymm8, %ymm14, %ymm1\n"
  "vpshufd $0xB1, %ymm5, %ymm5\n"
  "vaddps %ymm5, %ymm4, %ymm4\n"
  "vmovups %ymm2, 0(%rdx)\n"
  "vbroadcastsd 160(%rdi), %ymm14\n"
  "vmulps %ymm9, %ymm14, %ymm2\n"
  "vmulps %ymm8, %ymm14, %ymm3\n"
  "vbroadcastsd 192(%rdi), %ymm14\n"
  "vmovups %ymm4, 32(%rdx)\n"
  "vmulps %ymm9, %ymm14, %ymm4\n"
  "vmulps %ymm8, %ymm14, %ymm5\n"
  "vbroadcastsd 224(%rdi), %ymm14\n"
  "vmovups %ymm6, 64(%rdx)\n"
  "vmulps %ymm9, %ymm14, %ymm6\n"
  "vmulps %ymm8, %ymm14, %ymm7\n"

/* B rows 0 and 1 are dead. Use ymm8 and ymm9 to stay one broadcast
 * ahead while updating rows 4..7 for k pairs 1 and 2. */
  "vbroadcastsd 136(%rdi), %ymm14\n"
  "vbroadcastsd 168(%rdi), %ymm8\n"
  "vfmadd231ps %ymm11, %ymm14, %ymm0\n"
  "vfmadd231ps %ymm10, %ymm14, %ymm1\n"
  "vbroadcastsd 200(%rdi), %ymm9\n"
  "vfmadd231ps %ymm11, %ymm8, %ymm2\n"
  "vfmadd231ps %ymm10, %ymm8, %ymm3\n"
  "vbroadcastsd 232(%rdi), %ymm8\n"
  "vfmadd231ps %ymm11, %ymm9, %ymm4\n"
  "vfmadd231ps %ymm10, %ymm9, %ymm5\n"
  "vbroadcastsd 144(%rdi), %ymm9\n"
  "vfmadd231ps %ymm11, %ymm8, %ymm6\n"
  "vfmadd231ps %ymm10, %ymm8, %ymm7\n"
  "vmovaps b67_swap(%rip), %ymm10\n"
  "vbroadcastsd 152(%rdi), %ymm11\n"
  "vbroadcastsd 176(%rdi), %ymm8\n"
  "vfmadd231ps %ymm13, %ymm9, %ymm0\n"
  "vfmadd231ps %ymm12, %ymm9, %ymm1\n"
  "vbroadcastsd 208(%rdi), %ymm9\n"
  "vfmadd231ps %ymm13, %ymm8, %ymm2\n"
  "vfmadd231ps %ymm12, %ymm8, %ymm3\n"
  "vbroadcastsd 240(%rdi), %ymm8\n"
  "vfmadd231ps %ymm13, %ymm9, %ymm4\n"
  "vfmadd231ps %ymm12, %ymm9, %ymm5\n"
  "vfmadd231ps %ymm13, %ymm8, %ymm6\n"
  "vfmadd231ps %ymm12, %ymm8, %ymm7\n"
  "vbroadcastsd 184(%rdi), %ymm14\n"
  "vfmadd231ps %ymm15, %ymm11, %ymm0\n"
  "vfmadd231ps %ymm10, %ymm11, %ymm1\n"
  "vbroadcastsd 216(%rdi), %ymm12\n"
  "vfmadd231ps %ymm15, %ymm14, %ymm2\n"
  "vfmadd231ps %ymm10, %ymm14, %ymm3\n"
  "vbroadcastsd 248(%rdi), %ymm13\n"
  "vfmadd231ps %ymm15, %ymm12, %ymm4\n"
  "vfmadd231ps %ymm10, %ymm12, %ymm5\n"
  "vfmadd231ps %ymm15, %ymm13, %ymm6\n"
  "vfmadd231ps %ymm10, %ymm13, %ymm7\n"

/* Undo the column swaps before adding the second partial sums. */
  "vpermilps $0xB1, %ymm1, %ymm1\n"
  "vaddps %ymm1, %ymm0, %ymm0\n"
  "vmovups %ymm0, 128(%rdx)\n"
  "vpermilps $0xB1, %ymm3, %ymm3\n"
  "vaddps %ymm3, %ymm2, %ymm2\n"
  "vmovups %ymm2, 160(%rdx)\n"
  "vpermilps $0xB1, %ymm5, %ymm5\n"
  "vaddps %ymm5, %ymm4, %ymm4\n"
  "vmovups %ymm4, 192(%rdx)\n"
  "vpermilps $0xB1, %ymm7, %ymm7\n"
  "vaddps %ymm7, %ymm6, %ymm6\n"
  "vmovups %ymm6, 224(%rdx)\n"
  "nop\n"
  "ret\n"
  ".size challenge_gemm, .-challenge_gemm\n");
#endif

typedef int ap_auto_sniper_61558_n8_t;
