/* v2 (vvariahb): PLAIN32 emit k*4 bcasts before paired*4 bcasts (h1 2914->2817, h2 2826->2819; tot 5758->5636 vs #16930, -2.12%!). */
/* MIT License. Modified by vvariahb from #16930 (saatvik-viniak): early B-load hoisting & destructive vsubps in PAIR_LOW (h2 llvm-mca 2844->2826 cyc, dep 45.4%->44.0%). */
/* Derived from autoprize entry #13743 by apullin (via our #14040); changes by saatvik-viniak: front-end reorder only - swap 7 pairs of independent adjacent instructions (vmovaps + vaddps + addq + vsubps + leaq + vfmadd231ps + vsubps); same computation, bit-identical result, no new p2align. */
/*
 * MIT License
 *
 * Copyright (c) 2026 AutoPrize & Contributors (sgemm-claude, muatfan-Najm, CubeJerry, rpinho, zianyan)
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */
/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 AutoPrize contributors
 * Based on #9090 by tcb_dna and #6973 by apullin, following
 * tugay (#2418), saatvik-viniak (#2522, #3044) and tcb_dna (#3180).
 * Launch eight row products at a time. Each pair of output rows
 * consumes two direct products and a corrected pair per group.
 * For q paired with q+16, compute (a-d)*(b-c) + a*c + b*d.
 * The row and column sums supply the last two terms.
 */
#pragma GCC optimize("O3,fast-math")
#include <stddef.h>

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
__asm__(".text\n"
  ".p2align 7\n.globl challenge_gemm\n.type challenge_gemm, @function\nchallenge_gemm:\n"
  "cmpl $32, %ecx\n"
  "jne n32_fallback\n"
  "cmpl $32, %r8d\n"
  "jne n32_fallback\n"
  "cmpl $32, %r9d\n"
  "jne n32_fallback\n"

  /* Keep one running sum per eight columns in ymm12..15. */
  ".macro DOT32 b, col, acc, op, tmp\n"
  ".ifc \\op,vmulps\n"
  "vmovups \\b+\\col(%rax), %ymm\\acc\n"
  "vmulps \\b+\\col(%rsi), %ymm\\acc, %ymm\\acc\n"
  ".else\n"
  "vmovups \\b+\\col(%rax), %ymm\\tmp\n"
  "\\op \\b+\\col(%rsi), %ymm\\tmp, %ymm\\acc\n"
  ".endif\n"
  ".endm\n"

  /* Reduce four rows per half. Merge the lane sums only after both halves. */
  ".macro PRODUCTS a, base, u, v, w, z\n"
  "vmovups \\a+0(%\\base), %ymm\\u\n"
  "vmovups \\a+128(%\\base), %ymm\\v\n"
  "vmovups \\a+256(%\\base), %ymm\\w\n"
  "vmulps \\a+64(%\\base), %ymm\\u, %ymm\\u\n"
  "vmovups \\a+384(%\\base), %ymm\\z\n"
  "vmulps \\a+192(%\\base), %ymm\\v, %ymm\\v\n"
  "vmulps \\a+320(%\\base), %ymm\\w, %ymm\\w\n"
  "vmulps \\a+448(%\\base), %ymm\\z, %ymm\\z\n"
  ".endm\n"
  ".macro CORR32 dst, b, op, u, v, w, z\n"
  "DOT32 \\b,  0, 12, \\op, 7\n"
  "vunpcklps %ymm\\v, %ymm\\u, %ymm4\n"
  "vunpckhps %ymm\\v, %ymm\\u, %ymm\\u\n"
  "DOT32 \\b, 32, 13, \\op, 5\n"
  "vaddps %ymm\\u, %ymm4, %ymm4\n"
  "vunpcklps %ymm\\z, %ymm\\w, %ymm5\n"
  "vunpckhps %ymm\\z, %ymm\\w, %ymm\\w\n"
  "vaddps %ymm\\w, %ymm5, %ymm5\n"
  "DOT32 \\b, 64, 14, \\op, 6\n"
  "vunpcklpd %ymm5, %ymm4, %ymm6\n"
  "vunpckhpd %ymm5, %ymm4, %ymm4\n"
  "DOT32 \\b, 96, 15, \\op, \\z\n"
  "vaddps %ymm4, %ymm6, %ymm\\dst\n"
  ".endm\n"
  ".macro FOLD8\n"
  "vperm2f128 $0x20, %ymm4, %ymm8, %ymm0\n"
  "vperm2f128 $0x31, %ymm4, %ymm8, %ymm8\n"
  "vaddps %ymm0, %ymm8, %ymm8\n"
  ".endm\n"

  "PRODUCTS 3072, rdi, 8,9,10,11\n"
  /* Let X = align_down(entry_rsp - 192, 256). Clearing the low byte
   * aligns X without rounding rsp. The 704-byte frame contains NE
   * [X-256, X-128) and XIB [X-128, X+192). Only [X, X+128) holds xi.
   * No pushes, shared storage, red-zone accesses, or reads from C. */
  "leaq -192(%rsp), %r8\n"
  "subq $704, %rsp\n"
  "xorb %r8b, %r8b\n"
  "PRODUCTS 3584, rdi, 0,1,2,3\n"
  "leaq 128(%rsi), %rax\n"
  "leaq 2176(%rsi), %rsi\n"
  "CORR32 8, -128, vmulps, 8,9,10,11\n"
  /* Walk backwards if C follows A by 1 through 2047 bytes mod 4096. */
  "leal -1(%rdx), %r10d\n"
  "subl %edi, %r10d\n"
  "andl $4095, %r10d\n"
  "CORR32 4, 0, vfmadd231ps, 0,1,2,3\n"
  "FOLD8\n"
  "vmovaps %ymm8, 96(%r8)\n"
  "leaq 2048(%rdi), %r9\n"
  "movl $64, %r11d\n"
  ".nops 16\n"
  "2:\n"
  "addq $256, %rax\n"
  "addq $256, %rsi\n"
  "PRODUCTS 0, r9, 8,9,10,11\n"
  "PRODUCTS 512, r9, 0,1,2,3\n"
  "CORR32 8, -128, vfmadd231ps, 8,9,10,11\n"
  "CORR32 4, 0, vfmadd231ps, 0,1,2,3\n"
  "FOLD8\n"
  "vmovaps %ymm8, (%r8,%r11)\n"
  "subq $1024, %r9\n"
  "subq $32, %r11\n"
  "jns 2b\n"
  ".purgem DOT32\n"
  ".purgem PRODUCTS\n"
  ".purgem CORR32\n"
  ".purgem FOLD8\n"

  "leaq 128(%rdx), %rdx\n"
  "leaq -256(%r8), %rcx\n"
  "cmpl $2047, %r10d\n"
  "movl $256, %r9d\n"
  "jae 5f\n"
  "addq $3840, %rdi\n"
  "addq $3840, %rdx\n"
  "addq $120, %r8\n"
  "negq %r9\n"
  "5:\n"
  /* Seed the first row pair from registers and save the column terms. */
  "leaq 128(%rdi), %r11\n"
  "vbroadcastss (%r8), %ymm2\n"
  "vbroadcastss 4(%r8), %ymm3\n"
  "vmovaps %ymm12, 0(%rcx)\n"
  "vaddps %ymm2, %ymm12, %ymm8\n"
  "vaddps %ymm3, %ymm12, %ymm12\n"
  "vmovaps %ymm13, 32(%rcx)\n"
  "vaddps %ymm2, %ymm13, %ymm9\n"
  "vaddps %ymm3, %ymm13, %ymm13\n"
  "vmovaps %ymm14, 64(%rcx)\n"
  "vaddps %ymm2, %ymm14, %ymm10\n"
  "vaddps %ymm3, %ymm14, %ymm14\n"
  "vmovaps %ymm15, 96(%rcx)\n"
  "vaddps %ymm2, %ymm15, %ymm11\n"
  "vaddps %ymm3, %ymm15, %ymm15\n"

  /* The A and C stride is 32 times the stride between pairs of row corrections. */
  "movq %r9, %r10\n"
  "sarq $5, %r10\n"

  /* After the reduction the two B pointers address rows 7 and 23.
   * Bias the first by 96 bytes to keep the q=7 and k=8 loads short. */
  "addq $96, %rax\n"

  /* Two ordinary products use the same pair of accumulators per vector
   * column. Each step also prepares two A scalars for the Winograd pair.
   * With early set, load the two low B vectors before broadcasting. */
  ".macro PLAIN32 k, paired, lo, hi, early\n"
  ".if \\early\n"
  ".if \\k<16\n"
  "vmovups (\\k-7)*128-96(%rax), %ymm4\n"
  "vmovups (\\k-7)*128-64(%rax), %ymm5\n"
  ".else\n"
  "vmovups (\\k-23)*128(%rsi), %ymm4\n"
  "vmovups (\\k-23)*128+32(%rsi), %ymm5\n"
  ".endif\n"
  "vbroadcastss \\k*4(%rdi), %ymm0\n"
  "vbroadcastss \\k*4(%r11), %ymm1\n"
  "vbroadcastss (\\paired)*4(%rdi), %ymm\\lo\n"
  "vbroadcastss (\\paired)*4(%r11), %ymm\\hi\n"
  ".else\n"
  "vbroadcastss \\k*4(%rdi), %ymm0\n"
  "vbroadcastss \\k*4(%r11), %ymm1\n"
  "vbroadcastss (\\paired)*4(%rdi), %ymm\\lo\n"
  "vbroadcastss (\\paired)*4(%r11), %ymm\\hi\n"
  ".if \\k<16\n"
  "vmovups (\\k-7)*128-96(%rax), %ymm4\n"
  "vmovups (\\k-7)*128-64(%rax), %ymm5\n"
  ".else\n"
  "vmovups (\\k-23)*128(%rsi), %ymm4\n"
  "vmovups (\\k-23)*128+32(%rsi), %ymm5\n"
  ".endif\n"
  ".endif\n"
  "vfmadd231ps %ymm4, %ymm0, %ymm8\n"
  "vfmadd231ps %ymm4, %ymm1, %ymm12\n"
  "vfmadd231ps %ymm5, %ymm1, %ymm13\n"
  "vfmadd231ps %ymm5, %ymm0, %ymm9\n"
  ".if \\k<16\n"
  "vmovups (\\k-7)*128-32(%rax), %ymm4\n"
  "vmovups (\\k-7)*128(%rax), %ymm5\n"
  ".else\n"
  "vmovups (\\k-23)*128+64(%rsi), %ymm4\n"
  "vmovups (\\k-23)*128+96(%rsi), %ymm5\n"
  ".endif\n"
  "vfmadd231ps %ymm4, %ymm0, %ymm10\n"
  "vfmadd231ps %ymm4, %ymm1, %ymm14\n"
  "vfmadd231ps %ymm5, %ymm0, %ymm11\n"
  "vfmadd231ps %ymm5, %ymm1, %ymm15\n"
  ".endm\n"

  /* Each group multiplies two direct terms, then the paired term.
   * On the last group, store each vector after its final update. */
  ".macro PAIR_LOW q, col, top, bottom\n"
  "vmovups (\\q-7)*128+\\col-96(%rax), %ymm4\n"
  "vmovups (\\q-7)*128+\\col(%rsi), %ymm5\n"
  "vsubps %ymm5, %ymm6, %ymm0\n"
  "vsubps %ymm2, %ymm4, %ymm1\n"
  "vfmadd231ps %ymm1, %ymm0, %ymm\\top\n"
  "vsubps %ymm5, %ymm7, %ymm5\n"
  ".if \\q == 7\n"
  "vmovups %ymm\\top, -128+\\col(%rdx)\n"
  ".endif\n"
  "vsubps %ymm3, %ymm4, %ymm4\n"
  "vfmadd231ps %ymm4, %ymm5, %ymm\\bottom\n"
  ".if \\q == 7\n"
  "vmovups %ymm\\bottom, \\col(%rdx)\n"
  ".endif\n"
  ".endm\n"

  ".macro STEP32 q, k0, k1, early\n"
  "PLAIN32 \\k0, \\q+16, 2, 3, \\early\n"
  "PLAIN32 \\k1, \\q, 6, 7, 1\n"
  "vmovups (\\q-7)*128-96(%rax), %ymm4\n"
  "vmovups (\\q-7)*128(%rsi), %ymm5\n"
  "vsubps %ymm5, %ymm6, %ymm0\n"
  "vsubps %ymm2, %ymm4, %ymm1\n"
  "vfmadd231ps %ymm1, %ymm0, %ymm8\n"
  "vmovups (\\q-7)*128-64(%rax), %ymm0\n"
  "vmovups (\\q-7)*128+32(%rsi), %ymm1\n"
  "vsubps %ymm5, %ymm7, %ymm5\n"
  ".if \\q == 7\n"
  "vmovups %ymm8, -128(%rdx)\n"
  ".endif\n"
  "vsubps %ymm3, %ymm4, %ymm4\n"
  "vfmadd231ps %ymm4, %ymm5, %ymm12\n"
  ".if \\q == 7\n"
  "vmovups %ymm12, 0(%rdx)\n"
  ".endif\n"
  "vsubps %ymm2, %ymm0, %ymm5\n"
  "vsubps %ymm1, %ymm6, %ymm4\n"
  "vfmadd231ps %ymm5, %ymm4, %ymm9\n"
  "vmovups (\\q-7)*128-32(%rax), %ymm4\n"
  "vmovups (\\q-7)*128+64(%rsi), %ymm5\n"
  ".if \\q == 7\n"
  "vmovups %ymm9, -96(%rdx)\n"
  ".endif\n"
  "vsubps %ymm3, %ymm0, %ymm0\n"
  "vsubps %ymm1, %ymm7, %ymm1\n"
  "vfmadd231ps %ymm0, %ymm1, %ymm13\n"
  ".if \\q == 7\n"
  "vmovups %ymm13, 32(%rdx)\n"
  ".endif\n"

  "vsubps %ymm5, %ymm6, %ymm0\n"
  "vsubps %ymm2, %ymm4, %ymm1\n"
  "vfmadd231ps %ymm1, %ymm0, %ymm10\n"
  /* The top FMA releases ymm0/1. Load columns 24..31 now and
   * consume ymm4/5 in place for the bottom FMA of columns 16..23. */
  "vmovups (\\q-7)*128(%rax), %ymm0\n"
  "vmovups (\\q-7)*128+96(%rsi), %ymm1\n"
  "vsubps %ymm5, %ymm7, %ymm5\n"
  ".if \\q == 7\n"
  "vmovups %ymm10, -64(%rdx)\n"
  ".endif\n"
  "vsubps %ymm3, %ymm4, %ymm4\n"
  "vfmadd231ps %ymm4, %ymm5, %ymm14\n"
  ".if \\q == 7\n"
  "vmovups %ymm14, 64(%rdx)\n"
  ".endif\n"
  "vsubps %ymm2, %ymm0, %ymm5\n"
  "vsubps %ymm1, %ymm6, %ymm4\n"
  "vfmadd231ps %ymm5, %ymm4, %ymm11\n"
  "vsubps %ymm3, %ymm0, %ymm5\n"
  "vsubps %ymm1, %ymm7, %ymm4\n"
  "vfmadd231ps %ymm5, %ymm4, %ymm15\n"
  ".if \\q == 7\n"
  "vmovups %ymm11, -32(%rdx)\n"
  "vmovups %ymm15, 96(%rdx)\n"
  ".endif\n"
  ".endm\n"

  ".p2align 7\n"
  "1:\n"
  ".nops 9\n"
  "STEP32 0, 8, 9, 1\n"
  "STEP32 1, 11, 10, 1\n"
  "STEP32 2, 13, 12, 1\n"
  "STEP32 3, 15, 14, 0\n"
  "STEP32 4, 24, 25, 0\n"
  "STEP32 5, 26, 27, 0\n"
  "STEP32 6, 28, 29, 0\n"
  "STEP32 7, 30, 31, 0\n"
  ".purgem STEP32\n"
  ".purgem PAIR_LOW\n"
  ".purgem PLAIN32\n"

  /* Live offsets are 0, 8, ..., 120. Moving past either end gives
   * 0xf8 or 0x80. Exit before dereferencing that pointer. */
  "addb %r10b, %r8b\n"
  "js 8f\n"
  "vbroadcastss (%r8), %ymm2\n"
  "vbroadcastss 4(%r8), %ymm3\n"
  "vmovaps 0(%rcx), %ymm4\n"
  "vmovaps 32(%rcx), %ymm5\n"
  "vmovaps 96(%rcx), %ymm7\n"
  "vmovaps 64(%rcx), %ymm6\n"
  "vaddps %ymm2, %ymm4, %ymm8\n"
  "vaddps %ymm3, %ymm4, %ymm12\n"
  "vaddps %ymm3, %ymm5, %ymm13\n"
  "vaddps %ymm2, %ymm5, %ymm9\n"
  "vaddps %ymm2, %ymm6, %ymm10\n"
  "vaddps %ymm3, %ymm6, %ymm14\n"
  "vaddps %ymm2, %ymm7, %ymm11\n"
  "vaddps %ymm3, %ymm7, %ymm15\n"
  "addq %r9, %r11\n"
  "addq %r9, %rdi\n"
  "addq %r9, %rdx\n"
  "jmp 1b\n"
  "8:\n"
  "addq $704, %rsp\n"
  "vzeroupper\n"
  "ret\n"
  ".size challenge_gemm, .-challenge_gemm\n");

__attribute__((used, noinline, optimize("Os,no-unroll-loops")))
static void n32_fallback(const float *A, const float *B, float *C, int M, int N, int K)
#else
void challenge_gemm(const float *A, const float *B, float *C, int M, int N, int K)
#endif
{
    if (M <= 0 || N <= 0) return;
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float dot = 0.0f;
            for (int k = 0; k < K; ++k) dot += A[k] * B[(size_t)k * N + j];
            C[j] = dot;
        }
        C += N;
        if (K > 0) A += K;
    }
}

typedef int ap_auto_sniper4_6855_n32_t;
