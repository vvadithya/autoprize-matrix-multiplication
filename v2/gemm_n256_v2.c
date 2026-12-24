/* v2 (vvariahb): SP512_GRPR Zen 3 FP0-FP3 balance (2684->2523 cyc -6.00%, deps 39.8%->16.7%); + v1. */
/* SPDX-License-Identifier: MIT
 * Zen 3 inner-loop upgrade by vvariahb (2026) over MIT-licensed AutoPrize #13343 (tcb_dna) and
 * #16797 (saatvik-viniak): shifts B base bias (+80->+160 floats, identical B+128B effective base)
 * to put BOFF=0 with 8-bit displacements in group 1 (op-cache compaction) and moves decq %[gc]
 * ahead of flag-preserving leaq updates across all p128_* microkernels.
 */
/* Derived from autoprize entries #8952, #5937, #5717 and #5647 by apullin, MIT-licensed.
 * tcb_dna #5726 #5528 #7421 #6991 #3515 #7829, tugay #5631 #5739 #5630,
 * Lexovian #6455, antoine-olivier #6314, CubeJerry #2311,
 * saatvik-viniak #5700 #3673 #7550 #8347.
 * Also apullin #5825 #5577 #7676 #7652 #5908 #5771 #5893, tcb_dna #5635 #5892, saatvik-viniak #7572.
 * Pack A12 and its correction beside S4 for reuse by P2.
 * Use the first P6 pair store split from tcb_dna #9638 with the current hints and 4176-float Y pitch. */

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
#include <stddef.h>
#include <stdint.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <sys/mman.h>
#endif

static __attribute__((noinline, cold)) void gemm_fallback(
    const float * restrict A, const float * restrict B, float * restrict C,
    int M, int N, int K) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0) {
        for (size_t i = 0; i < (size_t)M * (size_t)N; ++i) C[i] = 0.0f;
        return;
    }
    for (int i = 0; i < M; ++i) {
        float *c_row = C + (size_t)i * (size_t)N;
        for (int j = 0; j < N; ++j) c_row[j] = 0.0f;
        for (int k = 0; k < K; ++k) {
            float a = A[(size_t)i * (size_t)K + (size_t)k];
            const float *b_row = B + (size_t)k * (size_t)N;
            for (int j = 0; j < N; ++j) c_row[j] += a * b_row[j];
        }
    }
}

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)

/* Y holds one bank of four panels. Panel spacing rotates the first
 * cache line through different sets. Scratch is shared across calls. */
#define H 128
#define PAD_STRIDE 256
#define BUF __attribute__((aligned(64)))
typedef __m256 V;

static union {
    struct {
        float Y[H / 32][4176] BUF;
        float Bp[H * 32] BUF;
        float xi[H + 8] BUF;
        float ne_buf[32] BUF;
        float ny[H / 32][32] BUF;
        float A_str2[H * H + 64] BUF;
        float tmp[H * 384] BUF;
        float a12pack[H * H + 64] BUF;
        float x12[H + 8] BUF;
    } s;
    char _hp[2097152];
} SCR256 __attribute__((aligned(2097152)));
#define xi     (SCR256.s.xi)
#define ne_buf (SCR256.s.ne_buf)
#define ny     (SCR256.s.ny)
#define Bp     (SCR256.s.Bp)
#define Y      (SCR256.s.Y)
#define A_str2 (SCR256.s.A_str2)

/* Paired and direct terms for two A rows, with a correction per row. */
#define PAC_HALF(SOFF, DP, D0, D1, D2, D3, XI_OP, XREG, R0, R1, R2, R3, R4) \
    "vmovups " #SOFF "(%[px0]), %%ymm" #R0 "\n\t" \
    "vmovups " #SOFF "(%[px2]), %%ymm" #R1 "\n\t" \
    "vmovups 1024+" #SOFF "(%[px0]), %%ymm" #R2 "\n\t" \
    "vmovups 1024+" #SOFF "(%[px2]), %%ymm" #R3 "\n\t" \
    "vmovaps %%ymm" #R1 ", " #D0 "(%[" #DP "])\n\t" \
    "vmovaps %%ymm" #R3 ", " #D1 "(%[" #DP "])\n\t" \
    "vmovaps %%ymm" #R0 ", " #D2 "(%[" #DP "])\n\t" \
    "vmovaps %%ymm" #R2 ", " #D3 "(%[" #DP "])\n\t" \
    "vshufps $0x88, %%ymm" #R2 ", %%ymm" #R0 ", %%ymm" #R4 "\n\t" \
    "vshufps $0xdd, %%ymm" #R2 ", %%ymm" #R0 ", %%ymm" #R0 "\n\t" \
    XI_OP " %%ymm" #R0 ", %%ymm" #R4 ", %%ymm" #XREG "\n\t"

static __attribute__((noinline, aligned(16), optimize("Os"))) void prep_a_copy(
    const float * restrict x, int ld) {
    (void)ld;
    const float *px0 = x + (H - 2) * 256;
    const float *px2 = px0 + 64;
    float *d0 = A_str2 + (H / 2 - 1) * 256 + 32;
    float *d1 = d0 + 64;
    float *pxi = xi + (H - 2);
    unsigned long rcnt = H / 2;
    __asm__ __volatile__(
        ".p2align 4\n\t"
        "1:\n\t"
        PAC_HALF( 0, d0, -128, -96, -64, -32, "vmulps", 0, 8, 9, 10, 11, 12)
        PAC_HALF(32, d0,    0,  32,  64,  96, "vmulps", 1, 4, 5,  6,  7, 13)
        PAC_HALF(64, d1, -128, -96, -64, -32, "vmulps", 2, 8, 9, 10, 11, 12)
        PAC_HALF(96, d1,    0,  32,  64,  96, "vmulps", 3, 4, 5,  6,  7, 13)
        "addq $128, %[px0]\n\t"
        "addq $128, %[px2]\n\t"
        "addq $512, %[d0]\n\t"
        "addq $512, %[d1]\n\t"
        PAC_HALF( 0, d0, -128, -96, -64, -32, "vfmadd231ps", 0, 8, 9, 10, 11, 12)
        PAC_HALF(32, d0,    0,  32,  64,  96, "vfmadd231ps", 1, 4, 5,  6,  7, 13)
        PAC_HALF(64, d1, -128, -96, -64, -32, "vfmadd231ps", 2, 8, 9, 10, 11, 12)
        PAC_HALF(96, d1,    0,  32,  64,  96, "vfmadd231ps", 3, 4, 5,  6,  7, 13)
        "vaddps %%ymm2, %%ymm0, %%ymm0\n\t"
        "vaddps %%ymm3, %%ymm1, %%ymm1\n\t"
        "vaddps %%ymm1, %%ymm0, %%ymm0\n\t"
        "vextractf128 $1, %%ymm0, %%xmm1\n\t"
        "vaddps %%xmm1, %%xmm0, %%xmm0\n\t"
        "vpermilps $0x88, %%xmm0, %%xmm1\n\t"
        "vpermilps $0xdd, %%xmm0, %%xmm0\n\t"
        "vaddps %%xmm1, %%xmm0, %%xmm0\n\t"
        "vmovlps %%xmm0, (%[pxi])\n\t"
        "subq $2176, %[px0]\n\t"
        "subq $2176, %[px2]\n\t"
        "subq $1536, %[d0]\n\t"
        "subq $1536, %[d1]\n\t"
        "subq $8, %[pxi]\n\t"
        "decq %[rcnt]\n\t"
        "jnz 1b\n\t"
        : [px0]"+&r"(px0), [px2]"+&r"(px2), [d0]"+&r"(d0), [d1]"+&r"(d1),
          [pxi]"+&r"(pxi), [rcnt]"+&r"(rcnt)
        :
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","cc","memory"
    );
}
#undef PAC_HALF
#define PA_SD_HALF(OP, SOFF, DP, D0, D1, D2, D3, XREG, R0, R1, R2, R3, R4) \
    "vmovups " #SOFF "(%[px2]), %%ymm" #R1 "\n\t" \
    "vmovups 1024+" #SOFF "(%[px2]), %%ymm" #R3 "\n\t" \
    "vmovups " #SOFF "(%[px0]), %%ymm" #R0 "\n\t" \
    "vmovups 1024+" #SOFF "(%[px0]), %%ymm" #R2 "\n\t" \
    OP " " #SOFF "(%[py2]), %%ymm" #R1 ", %%ymm" #R1 "\n\t" \
    OP " 1024+" #SOFF "(%[py2]), %%ymm" #R3 ", %%ymm" #R3 "\n\t" \
    OP " " #SOFF "(%[py0]), %%ymm" #R0 ", %%ymm" #R0 "\n\t" \
    OP " 1024+" #SOFF "(%[py0]), %%ymm" #R2 ", %%ymm" #R2 "\n\t" \
    "vmovaps %%ymm" #R1 ", " #D0 "(%[" #DP "])\n\t" \
    "vmovaps %%ymm" #R3 ", " #D1 "(%[" #DP "])\n\t" \
    "vmovaps %%ymm" #R0 ", " #D2 "(%[" #DP "])\n\t" \
    "vmovaps %%ymm" #R2 ", " #D3 "(%[" #DP "])\n\t" \
    "vshufps $0x88, %%ymm" #R2 ", %%ymm" #R0 ", %%ymm" #R4 "\n\t" \
    "vshufps $0xdd, %%ymm" #R2 ", %%ymm" #R0 ", %%ymm" #R0 "\n\t" \
    "vfmadd231ps %%ymm" #R0 ", %%ymm" #R4 ", %%ymm" #XREG "\n\t"
#define DEF_PREP_A_SD_1X(NAME, OP) \
static __attribute__((noinline, aligned(16), optimize("Os"))) void NAME( \
    const float * restrict x, const float * restrict y, int ld) { \
    (void)ld; \
    const float *px0 = x + (H - 2) * 256, *px2 = px0 + 64; \
    const float *py0 = y + (H - 2) * 256, *py2 = py0 + 64; \
    float *d0 = A_str2 + (H / 2 - 1) * 256 + 32; \
    float *pxi = xi + (H - 2); \
    unsigned long rcnt = H / 2, bcnt = 0; \
    __asm__ __volatile__( \
        ".p2align 4\n\t" \
        "1:\n\t" \
        "vxorps %%xmm0, %%xmm0, %%xmm0\n\t" \
        "vxorps %%xmm1, %%xmm1, %%xmm1\n\t" \
        "movl $4, %k[bcnt]\n\t" \
        "2:\n\t" \
        PA_SD_HALF(OP,  0, d0, -128, -96, -64, -32, 0, 8, 9, 10, 11, 12) \
        PA_SD_HALF(OP, 32, d0,    0,  32,  64,  96, 1, 4, 5,  6,  7, 13) \
        "addq $64, %[px0]\n\t" "addq $64, %[px2]\n\t" \
        "addq $64, %[py0]\n\t" "addq $64, %[py2]\n\t" \
        "addq $256, %[d0]\n\t" \
        "decq %[bcnt]\n\t" "jnz 2b\n\t" \
        "vaddps %%ymm1, %%ymm0, %%ymm0\n\t" \
        "vextractf128 $1, %%ymm0, %%xmm1\n\t" \
        "vaddps %%xmm1, %%xmm0, %%xmm0\n\t" \
        "vpermilps $0x88, %%xmm0, %%xmm1\n\t" \
        "vpermilps $0xdd, %%xmm0, %%xmm0\n\t" \
        "vaddps %%xmm1, %%xmm0, %%xmm0\n\t" \
        "vmovlps %%xmm0, (%[pxi])\n\t" \
        "subq $2304, %[px0]\n\t" "subq $2304, %[px2]\n\t" \
        "subq $2304, %[py0]\n\t" "subq $2304, %[py2]\n\t" \
        "subq $2048, %[d0]\n\t" \
        "subq $8, %[pxi]\n\t" \
        "decq %[rcnt]\n\t" "jnz 1b\n\t" \
        : [px0]"+&r"(px0), [px2]"+&r"(px2), [py0]"+&r"(py0), [py2]"+&r"(py2), \
          [d0]"+&r"(d0), [pxi]"+&r"(pxi), [rcnt]"+&r"(rcnt), [bcnt]"+&r"(bcnt) \
        : \
        : "ymm0","ymm1","ymm4","ymm5","ymm6","ymm7", \
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","cc","memory" \
    ); \
}
DEF_PREP_A_SD_1X(prep_a_sum,  "vaddps")
DEF_PREP_A_SD_1X(prep_a_diff, "vsubps")
#undef PA_SD_HALF
#undef DEF_PREP_A_SD_1X
#define PA_OMX_OP(ADDR, DP, D_OFF, REG) \
    "vmovaps " #D_OFF "(%[" #DP "]), %%ymm" #REG "\n\t" \
    "vsubps " ADDR ", %%ymm" #REG ", %%ymm" #REG "\n\t"
#define PA_XMO_OP(ADDR, DP, D_OFF, REG) \
    "vmovups " ADDR ", %%ymm" #REG "\n\t" \
    "vsubps " #D_OFF "(%[" #DP "]), %%ymm" #REG ", %%ymm" #REG "\n\t"
#define PA_1X_HALF(OP, SOFF, DP, D0, D1, D2, D3, XI_OP, XREG, R0, R1, R2, R3, R4) \
    OP(#SOFF "(%[px2])",       DP, D0, R1) \
    OP("1024+" #SOFF "(%[px2])", DP, D1, R3) \
    OP(#SOFF "(%[px0])",       DP, D2, R0) \
    OP("1024+" #SOFF "(%[px0])", DP, D3, R2) \
    "vmovaps %%ymm" #R1 ", " #D0 "(%[" #DP "])\n\t" \
    "vmovaps %%ymm" #R3 ", " #D1 "(%[" #DP "])\n\t" \
    "vmovaps %%ymm" #R0 ", " #D2 "(%[" #DP "])\n\t" \
    "vmovaps %%ymm" #R2 ", " #D3 "(%[" #DP "])\n\t" \
    "vshufps $0x88, %%ymm" #R2 ", %%ymm" #R0 ", %%ymm" #R4 "\n\t" \
    "vshufps $0xdd, %%ymm" #R2 ", %%ymm" #R0 ", %%ymm" #R0 "\n\t" \
    XI_OP " %%ymm" #R0 ", %%ymm" #R4 ", %%ymm" #XREG "\n\t"
#define DEF_PREP_A_1X_ASM(NAME, OP) \
static __attribute__((noinline, aligned(16), optimize("Os"))) void NAME( \
    const float * restrict x, int ld) { \
    (void)ld; \
    const float *px0 = x + (H - 2) * 256; \
    const float *px2 = px0 + 64; \
    float *d0 = A_str2 + (H / 2 - 1) * 256 + 32; \
    float *d1 = d0 + 64; \
    float *pxi = xi + (H - 2); \
    unsigned long rcnt = H / 2; \
    __asm__ __volatile__( \
        ".p2align 4\n\t" \
        "1:\n\t" \
        PA_1X_HALF(OP,  0, d0, -128, -96, -64, -32, "vmulps", 0, 8, 9, 10, 11, 12) \
        PA_1X_HALF(OP, 32, d0,    0,  32,  64,  96, "vmulps", 1, 4, 5,  6,  7, 13) \
        PA_1X_HALF(OP, 64, d1, -128, -96, -64, -32, "vmulps", 2, 8, 9, 10, 11, 12) \
        PA_1X_HALF(OP, 96, d1,    0,  32,  64,  96, "vmulps", 3, 4, 5,  6,  7, 13) \
        "addq $128, %[px0]\n\t" \
        "addq $128, %[px2]\n\t" \
        "addq $512, %[d0]\n\t" \
        "addq $512, %[d1]\n\t" \
        PA_1X_HALF(OP,  0, d0, -128, -96, -64, -32, "vfmadd231ps", 0, 8, 9, 10, 11, 12) \
        PA_1X_HALF(OP, 32, d0,    0,  32,  64,  96, "vfmadd231ps", 1, 4, 5,  6,  7, 13) \
        PA_1X_HALF(OP, 64, d1, -128, -96, -64, -32, "vfmadd231ps", 2, 8, 9, 10, 11, 12) \
        PA_1X_HALF(OP, 96, d1,    0,  32,  64,  96, "vfmadd231ps", 3, 4, 5,  6,  7, 13) \
        "vaddps %%ymm2, %%ymm0, %%ymm0\n\t" \
        "vaddps %%ymm3, %%ymm1, %%ymm1\n\t" \
        "vaddps %%ymm1, %%ymm0, %%ymm0\n\t" \
        "vextractf128 $1, %%ymm0, %%xmm1\n\t" \
        "vaddps %%xmm1, %%xmm0, %%xmm0\n\t" \
        "vpermilps $0x88, %%xmm0, %%xmm1\n\t" \
        "vpermilps $0xdd, %%xmm0, %%xmm0\n\t" \
        "vaddps %%xmm1, %%xmm0, %%xmm0\n\t" \
        "vmovlps %%xmm0, (%[pxi])\n\t" \
        "subq $2176, %[px0]\n\t" \
        "subq $2176, %[px2]\n\t" \
        "subq $1536, %[d0]\n\t" \
        "subq $1536, %[d1]\n\t" \
        "subq $8, %[pxi]\n\t" \
        "decq %[rcnt]\n\t" \
        "jnz 1b\n\t" \
        : [px0]"+&r"(px0), [px2]"+&r"(px2), [d0]"+&r"(d0), [d1]"+&r"(d1), \
          [pxi]"+&r"(pxi), [rcnt]"+&r"(rcnt) \
        : \
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7", \
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","cc","memory" \
    ); \
}
DEF_PREP_A_1X_ASM(prep_a_omx, PA_OMX_OP)
static inline void reduce_pair(V *v, float *out) {
    V t = (v[0]+v[2])+(v[1]+v[3]);
    __m128 s = _mm256_castps256_ps128(t) + _mm256_extractf128_ps(t,1);
    _mm_storel_pi((__m64 *)out, _mm_permute_ps(s,0x88)+_mm_permute_ps(s,0xdd));
}
static __attribute__((noinline,aligned(16))) void pack_s4_a12(const float *a) {
    for(int i=H-2;i>=0;i-=2) {
        float *s=A_str2+i*H, *d=SCR256.s.a12pack+i*H;
        V x[4]={0}, y[4]={0};
        #pragma GCC unroll 8
        for(int g=0;g<8;g++) {
            const float *p=a+256*i+8*g;
            V r0=_mm256_loadu_ps(p), r1=_mm256_loadu_ps(p+256);
            V r2=_mm256_loadu_ps(p+64), r3=_mm256_loadu_ps(p+320);
            int k=32*g;
            _mm256_store_ps(d+k,r2); _mm256_store_ps(d+k+8,r3);
            _mm256_store_ps(d+k+16,r0); _mm256_store_ps(d+k+24,r1);
            x[g%4]=_mm256_fmadd_ps(_mm256_shuffle_ps(r0,r1,0x88),
                                  _mm256_shuffle_ps(r0,r1,0xdd),x[g%4]);
            r2-=_mm256_load_ps(s+k); r3-=_mm256_load_ps(s+k+8);
            r0-=_mm256_load_ps(s+k+16); r1-=_mm256_load_ps(s+k+24);
            _mm256_store_ps(s+k,r2); _mm256_store_ps(s+k+8,r3);
            _mm256_store_ps(s+k+16,r0); _mm256_store_ps(s+k+24,r1);
            y[g%4]=_mm256_fmadd_ps(_mm256_shuffle_ps(r0,r1,0x88),
                                  _mm256_shuffle_ps(r0,r1,0xdd),y[g%4]);
        }
        reduce_pair(x,SCR256.s.x12+i);
        reduce_pair(y,xi+i);
    }
}
#undef PA_OMX_OP
#undef PA_XMO_OP
#undef PA_1X_HALF
#undef DEF_PREP_A_1X_ASM

/* Following the first-tile pack in the N=128 kernel, transform B
 * while computing rows 0 and 1. The other 63 row pairs reuse d.
 * MODE 0 copies B. MODE 1 subtracts the previous packed panel.
 * MODE 2 subtracts B12 from B22. MODE 3 also saves B21 minus T2. */
typedef struct { V v[2][4]; } First;
/* Keep the first two rows in YMM0..7. Each load supplies the tile
 * and the packed copy consumed by the next 63 pairs of rows. */
#define PK_RAW(O,X,D,R) \
    "vmovups " #O "(%[" #X "]), %%ymm" #R "\n\t"
#define PK_ST(O,X,D,R) \
    "vmovaps %%ymm" #R ", " #D "(%[d])\n\t"
#define PK_COPY(O,X,D,R) PK_RAW(O,X,D,R) PK_ST(O,X,D,R)
#define PK_XMO(O,X,D,R) PK_RAW(O,X,D,R) \
    "vsubps " #D "(%[d]), %%ymm" #R ", %%ymm" #R "\n\t" PK_ST(O,X,D,R)
#define PK_SAVE(O,X,D,R) PK_RAW(O,X,D,R) \
    "vmovaps %%ymm" #R ", " #D "(%[y])\n\t" \
    "vsubps " #D "(%[d]), %%ymm" #R ", %%ymm" #R "\n\t" PK_ST(O,X,D,R)
#define PK_DIFF(O,X,D,R) PK_RAW(O,X,D,R) \
    "vsubps " #O "-131072(%[" #X "]), %%ymm" #R ", %%ymm" #R "\n\t" PK_ST(O,X,D,R)
#define PK_NOTHING(D,R)
#define PK_NEXT_Y "addq $512, %[y]\n\t"
#define PK_ETA_Y \
    "subq $16384, %[y]\n\t" \
    "vxorps %%xmm8, %%xmm8, %%xmm8\n\t" \
    "vxorps %%xmm9, %%xmm9, %%xmm9\n\t" \
    "vxorps %%xmm10, %%xmm10, %%xmm10\n\t" \
    "vxorps %%xmm11, %%xmm11, %%xmm11\n\t" \
    "movl $16, %k[gc]\n\t" \
    ".p2align 4\n\t" \
    "2:\n\t" \
    "vmovaps 0(%[y]), %%ymm12\n\t" \
    "vmovaps 64(%[y]), %%ymm13\n\t" \
    "vmovaps 256(%[y]), %%ymm14\n\t" \
    "vmovaps 320(%[y]), %%ymm15\n\t" \
    "vfnmadd231ps 32(%[y]), %%ymm12, %%ymm8\n\t" \
    "vfnmadd231ps 96(%[y]), %%ymm13, %%ymm9\n\t" \
    "vfnmadd231ps 288(%[y]), %%ymm14, %%ymm10\n\t" \
    "vfnmadd231ps 352(%[y]), %%ymm15, %%ymm11\n\t" \
    "vmovaps 512(%[y]), %%ymm12\n\t" \
    "vmovaps 576(%[y]), %%ymm13\n\t" \
    "vmovaps 768(%[y]), %%ymm14\n\t" \
    "vmovaps 832(%[y]), %%ymm15\n\t" \
    "vfnmadd231ps 544(%[y]), %%ymm12, %%ymm8\n\t" \
    "vfnmadd231ps 608(%[y]), %%ymm13, %%ymm9\n\t" \
    "vfnmadd231ps 800(%[y]), %%ymm14, %%ymm10\n\t" \
    "vfnmadd231ps 864(%[y]), %%ymm15, %%ymm11\n\t" \
    "addq $1024, %[y]\n\t" \
    "decl %k[gc]\n\t" \
    "jnz 2b\n\t" \
    "vmovaps %%ymm8, 0(%[ybias])\n\t" \
    "vmovaps %%ymm9, 32(%[ybias])\n\t" \
    "vmovaps %%ymm10, 64(%[ybias])\n\t" \
    "vmovaps %%ymm11, 96(%[ybias])\n\t"

#define PK_FIRST(NAME,LD,POST,YSTEP,YETA) \
static __attribute__((noinline, aligned(32))) void NAME(First *out, const float *src, \
        float *dst, float *bias, float *ydst, float *ybias) { \
    const float *xp=src, *xs=src+64*256, *ap=A_str2; \
    float *d=dst+32, *y=ydst?ydst+32:NULL; \
    unsigned long gc=32; \
    __asm__ __volatile__( \
    "vxorps %%xmm0, %%xmm0, %%xmm0\n\t" \
    "vxorps %%xmm1, %%xmm1, %%xmm1\n\t" \
    "vxorps %%xmm2, %%xmm2, %%xmm2\n\t" \
    "vxorps %%xmm3, %%xmm3, %%xmm3\n\t" \
    "vxorps %%xmm4, %%xmm4, %%xmm4\n\t" \
    "vxorps %%xmm5, %%xmm5, %%xmm5\n\t" \
    "vxorps %%xmm6, %%xmm6, %%xmm6\n\t" \
    "vxorps %%xmm7, %%xmm7, %%xmm7\n\t" \
    "vxorps %%xmm8, %%xmm8, %%xmm8\n\t" \
    "vxorps %%xmm9, %%xmm9, %%xmm9\n\t" \
    "vxorps %%xmm10, %%xmm10, %%xmm10\n\t" \
    "vxorps %%xmm11, %%xmm11, %%xmm11\n\t" \
    ".p2align 5\n\t" \
    "1:\n\t" \
    "vbroadcastss 64(%[ap]), %%ymm12\n\t" \
    "vbroadcastss 96(%[ap]), %%ymm13\n\t" \
    LD(0,xp,0,14) \
    LD(32,xp,64,15) \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t" \
    POST(0,14) \
    "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t" \
    POST(64,15) \
    LD(64,xp,256,14) \
    LD(96,xp,320,15) \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t" \
    POST(256,14) \
    "vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t" \
    POST(320,15) \
    "vbroadcastss 68(%[ap]), %%ymm12\n\t" \
    "vbroadcastss 100(%[ap]), %%ymm13\n\t" \
    LD(1024,xp,32,14) \
    LD(1056,xp,96,15) \
    "vfnmadd231ps 0(%[d]), %%ymm14, %%ymm8\n\t" \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t" \
    POST(32,14) \
    "vfnmadd231ps 64(%[d]), %%ymm15, %%ymm9\n\t" \
    "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t" \
    POST(96,15) \
    LD(1088,xp,288,14) \
    LD(1120,xp,352,15) \
    "vfnmadd231ps 256(%[d]), %%ymm14, %%ymm10\n\t" \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t" \
    POST(288,14) \
    "vfnmadd231ps 320(%[d]), %%ymm15, %%ymm11\n\t" \
    "vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t" \
    POST(352,15) \
    "vbroadcastss 0(%[ap]), %%ymm12\n\t" \
    "vbroadcastss 32(%[ap]), %%ymm13\n\t" \
    LD(0,xs,-128,14) \
    LD(32,xs,-96,15) \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t" \
    POST(-128,14) \
    "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t" \
    POST(-96,15) \
    LD(64,xs,-64,14) \
    LD(96,xs,-32,15) \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t" \
    POST(-64,14) \
    "vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t" \
    POST(-32,15) \
    "vbroadcastss 4(%[ap]), %%ymm12\n\t" \
    "vbroadcastss 36(%[ap]), %%ymm13\n\t" \
    LD(1024,xs,128,14) \
    LD(1056,xs,160,15) \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t" \
    POST(128,14) \
    "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t" \
    POST(160,15) \
    LD(1088,xs,192,14) \
    LD(1120,xs,224,15) \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t" \
    POST(192,14) \
    "vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t" \
    POST(224,15) \
    "addq $512, %[d]\n\t" \
    YSTEP \
    "addq $2048, %[xp]\n\t" \
    "addq $2048, %[xs]\n\t" \
    "addq $8, %[ap]\n\t" \
    "decl %k[gc]\n\t" \
    "jz 3f\n\t" \
    "testb $3, %b[gc]\n\t" \
    "jnz 1b\n\t" \
    "addq $96, %[ap]\n\t" \
    "jmp 1b\n\t" \
    "3:\n\t" \
    "vmovaps %%ymm8, 0(%[bias])\n\t" \
    "vmovaps %%ymm9, 32(%[bias])\n\t" \
    "vmovaps %%ymm10, 64(%[bias])\n\t" \
    "vmovaps %%ymm11, 96(%[bias])\n\t" \
    "vmovaps %%ymm0, 0(%[out])\n\t" \
    "vmovaps %%ymm1, 32(%[out])\n\t" \
    "vmovaps %%ymm2, 64(%[out])\n\t" \
    "vmovaps %%ymm3, 96(%[out])\n\t" \
    "vmovaps %%ymm4, 128(%[out])\n\t" \
    "vmovaps %%ymm5, 160(%[out])\n\t" \
    "vmovaps %%ymm6, 192(%[out])\n\t" \
    "vmovaps %%ymm7, 224(%[out])\n\t" \
    YETA \
        : [xp]"+&r"(xp),[xs]"+&r"(xs),[ap]"+&r"(ap),[d]"+&r"(d),[y]"+&r"(y),[gc]"+&r"(gc) \
        : [out]"r"(out),[bias]"r"(bias),[ybias]"r"(ybias),[xi0]"r"(xi) \
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7", \
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"); \
}
PK_FIRST(first_copy,PK_COPY,PK_NOTHING,"","")
PK_FIRST(first_xmo,PK_XMO,PK_NOTHING,"","")
PK_FIRST(first_save,PK_SAVE,PK_NOTHING,PK_NEXT_Y,PK_ETA_Y)
#define H2_LOAD(K,P,O,Q,U,W,V,Z) \
    "vmovups " #K "(%[x]), %%ymm" #U "\n\t" \
    "vmovups " #K "+32(%[x]), %%ymm" #W "\n\t" \
    "vsubps " #O "(%[y" #P "]), %%ymm" #U ", %%ymm" #V "\n\t" \
    "vsubps " #Q "(%[y" #P "]), %%ymm" #W ", %%ymm" #Z "\n\t" \
    "vmovaps %%ymm" #U ", " #O "(%[d" #P "])\n\t" \
    "vmovaps %%ymm" #W ", " #Q "(%[d" #P "])\n\t" \
    "vmovaps %%ymm" #V ", " #O "(%[y" #P "])\n\t" \
    "vmovaps %%ymm" #Z ", " #Q "(%[y" #P "])\n\t"
#define H2_DOT(K,U,W) \
    "vbroadcastss " #K "(%[a]), %%ymm14\n\t" \
    "vbroadcastss " #K "+32(%[a]), %%ymm15\n\t" \
    "vfmadd231ps %%ymm" #U ", %%ymm14, %%ymm0\n\t" \
    "vfmadd231ps %%ymm" #U ", %%ymm15, %%ymm2\n\t" \
    "vfmadd231ps %%ymm" #W ", %%ymm14, %%ymm1\n\t" \
    "vfmadd231ps %%ymm" #W ", %%ymm15, %%ymm3\n\t"
static __attribute__((noinline,hot,aligned(32))) void first_b21(
        First *out, const float *restrict src, float *restrict y, float *restrict bias) {
    #pragma GCC unroll 1
    for(int j=0;j<32;j+=16) {
        const float *x=src+j, *a=SCR256.s.a12pack;
        float *d0=Bp+32+4*j, *y0=y+32+4*j, *d1=Bp+32+j, *y1=y+32+j;
        unsigned long count=32;
        __asm__ volatile(
            "vxorps %%xmm0, %%xmm0, %%xmm0\n\t"
            "vxorps %%xmm1, %%xmm1, %%xmm1\n\t"
            "vxorps %%xmm2, %%xmm2, %%xmm2\n\t"
            "vxorps %%xmm3, %%xmm3, %%xmm3\n\t"
            "vxorps %%xmm4, %%xmm4, %%xmm4\n\t"
            "vxorps %%xmm5, %%xmm5, %%xmm5\n\t"
            "vxorps %%xmm6, %%xmm6, %%xmm6\n\t"
            "vxorps %%xmm7, %%xmm7, %%xmm7\n\t"
            ".p2align 5\n\t1:\n\t"
            H2_LOAD(0,0,0,64,8,9,10,11)
            H2_DOT(64,8,9)
            H2_LOAD(1024,0,32,96,12,13,14,15)
            "vfnmadd231ps %%ymm8, %%ymm12, %%ymm4\n\t"
            "vfnmadd231ps %%ymm9, %%ymm13, %%ymm5\n\t"
            "vfnmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t"
            "vfnmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t"
            H2_DOT(68,12,13)
            H2_LOAD(65536,1,-128,-96,8,9,10,11)
            H2_DOT(0,8,9)
            H2_LOAD(66560,1,128,160,12,13,10,11)
            H2_DOT(4,12,13)
            "addq $512, %[d0]\n\taddq $512, %[d1]\n\t"
            "addq $512, %[y0]\n\taddq $512, %[y1]\n\t"
            "addq $2048, %[x]\n\taddq $8, %[a]\n\t"
            "decl %k[cnt]\n\tjz 2f\n\ttestb $3, %b[cnt]\n\tjnz 1b\n\t"
            "addq $96, %[a]\n\tjmp 1b\n\t2:\n\t"
            "vmovaps %%ymm0, 0(%[o])\n\tvmovaps %%ymm1, 32(%[o])\n\t"
            "vmovaps %%ymm2, 128(%[o])\n\tvmovaps %%ymm3, 160(%[o])\n\t"
            "vmovaps %%ymm4, 0(%[e])\n\tvmovaps %%ymm5, 32(%[e])\n\t"
            "vmovaps %%ymm6, 0(%[f])\n\tvmovaps %%ymm7, 32(%[f])\n\t"
            : [x]"+&r"(x),[a]"+&r"(a),[d0]"+&r"(d0),[d1]"+&r"(d1),
              [y0]"+&r"(y0),[y1]"+&r"(y1),[cnt]"+&r"(count)
            : [o]"r"(&out->v[0][j/8]), [e]"r"(ne_buf+j), [f]"r"(bias+j)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory");
    }
}
#undef H2_LOAD
#undef H2_DOT
#undef PK_FIRST

#define PFHD "prefetcht1 (%[pf])\n\t" "prefetcht1 (%[pf],%[pfstep])\n\t" "leaq (%[pf],%[pfstep],2), %[pf]\n\t"
#define FMA_I "vfmadd231ps "
#define INIT8_512 \
    "vsubps %%ymm14, %%ymm12, %%ymm0\n\t" "vsubps %%ymm15, %%ymm12, %%ymm4\n\t" \
    "vsubps %%ymm14, %%ymm13, %%ymm1\n\t" "vsubps %%ymm15, %%ymm13, %%ymm5\n\t" \
    "vmovaps 64(%[ne]), %%ymm12\n\t" "vmovaps 96(%[ne]), %%ymm13\n\t" \
    "vsubps %%ymm14, %%ymm12, %%ymm2\n\t" "vsubps %%ymm15, %%ymm12, %%ymm6\n\t" \
    PFHD \
    "vsubps %%ymm14, %%ymm13, %%ymm3\n\t" "vsubps %%ymm15, %%ymm13, %%ymm7\n\t"
#define SP512_GRPR(BOFF, OFF, NOFF, TAIL) \
    "vmovaps    " #BOFF "+0(%[b]), %%ymm12\n\t" "vmovaps   " #BOFF "+32(%[b]), %%ymm13\n\t" \
    "vaddps %%ymm13, %%ymm8,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm9,  %%ymm15\n\t" \
    FMA_I "%%ymm15, %%ymm14, %%ymm0\n\t" \
    "vaddps %%ymm13, %%ymm10, %%ymm14\n\t" "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vmovaps   " #BOFF "+64(%[b]), %%ymm12\n\t" "vmovaps   " #BOFF "+96(%[b]), %%ymm13\n\t" \
    FMA_I "%%ymm15, %%ymm14, %%ymm4\n\t" \
    "vaddps %%ymm13, %%ymm8,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm9,  %%ymm15\n\t" \
    FMA_I "%%ymm15, %%ymm14, %%ymm1\n\t" \
    "vaddps %%ymm13, %%ymm10, %%ymm14\n\t" "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vbroadcastss   0+" #OFF "(%[a]), %%ymm12\n\t" "vbroadcastss  32+" #OFF "(%[a]), %%ymm13\n\t" \
    FMA_I "%%ymm15, %%ymm14, %%ymm5\n\t" \
    "vmovaps  " #BOFF "+-64(%[b]), %%ymm14\n\t" "vmovaps  " #BOFF "+-32(%[b]), %%ymm15\n\t" \
    FMA_I "%%ymm14, %%ymm12, %%ymm2\n\t" FMA_I "%%ymm14, %%ymm13, %%ymm6\n\t" \
    FMA_I "%%ymm15, %%ymm12, %%ymm3\n\t" FMA_I "%%ymm15, %%ymm13, %%ymm7\n\t" \
    "vmovaps " #BOFF "+-128(%[b]), %%ymm14\n\t" "vmovaps  " #BOFF "+-96(%[b]), %%ymm15\n\t" \
    FMA_I "%%ymm14, %%ymm12, %%ymm0\n\t" FMA_I "%%ymm14, %%ymm13, %%ymm4\n\t" \
    FMA_I "%%ymm15, %%ymm12, %%ymm1\n\t" FMA_I "%%ymm15, %%ymm13, %%ymm5\n\t" \
    "vmovaps    " #BOFF "+256(%[b]), %%ymm12\n\t" "vmovaps   " #BOFF "+288(%[b]), %%ymm13\n\t" \
    "vaddps %%ymm13, %%ymm8,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm9,  %%ymm15\n\t" \
    FMA_I "%%ymm15, %%ymm14, %%ymm2\n\t" \
    "vaddps %%ymm13, %%ymm10, %%ymm14\n\t" "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vmovaps   " #BOFF "+320(%[b]), %%ymm12\n\t" "vmovaps   " #BOFF "+352(%[b]), %%ymm13\n\t" \
    FMA_I "%%ymm15, %%ymm14, %%ymm6\n\t" \
    "vaddps %%ymm13, %%ymm8,  %%ymm14\n\t" "vaddps %%ymm12, %%ymm9,  %%ymm15\n\t" \
    FMA_I "%%ymm15, %%ymm14, %%ymm3\n\t" \
    "vaddps %%ymm13, %%ymm10, %%ymm14\n\t" "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
    "vbroadcastss  96+" #NOFF "(%[a]), %%ymm10\n\t" \
    "vbroadcastss  68+" #NOFF "(%[a]), %%ymm9\n\t" \
    "vbroadcastss   4+" #OFF "(%[a]), %%ymm12\n\t" \
    "vbroadcastss  36+" #OFF "(%[a]), %%ymm13\n\t" \
    "vbroadcastss 100+" #NOFF "(%[a]), %%ymm11\n\t" \
    "vbroadcastss  64+" #NOFF "(%[a]), %%ymm8\n\t" \
    FMA_I "%%ymm15, %%ymm14, %%ymm7\n\t" \
    "vmovaps  " #BOFF "+128(%[b]), %%ymm14\n\t" \
    "vmovaps  " #BOFF "+160(%[b]), %%ymm15\n\t" \
    FMA_I "%%ymm14, %%ymm12, %%ymm0\n\t" FMA_I "%%ymm14, %%ymm13, %%ymm4\n\t" \
    FMA_I "%%ymm15, %%ymm12, %%ymm1\n\t" FMA_I "%%ymm15, %%ymm13, %%ymm5\n\t" \
    "vmovaps  " #BOFF "+192(%[b]), %%ymm14\n\t" \
    "vmovaps  " #BOFF "+224(%[b]), %%ymm15\n\t" \
    FMA_I "%%ymm14, %%ymm12, %%ymm2\n\t" FMA_I "%%ymm14, %%ymm13, %%ymm6\n\t" \
    FMA_I "%%ymm15, %%ymm12, %%ymm3\n\t" FMA_I "%%ymm15, %%ymm13, %%ymm7\n\t" \
    TAIL

/* Bias B by 320 bytes to put short displacements on the later loads
 * of the first group without changing the c06 instruction order. */
#define SP512_4GRPR_BLOCK \
    SP512_GRPR( -512,  0,   8, "") \
    SP512_GRPR(    0,  8,  16, "") \
    SP512_GRPR(  512, 16,  24, "") \
    SP512_GRPR( 1024, 24, 128, "decq %[gc]\n\t" "leaq 2048(%[b]), %[b]\n\t" "leaq 128(%[a]), %[a]\n\t")

#define SP512_V6_CORE(PF_CD) \
    "vbroadcastss  0(%[x]), %%ymm14\n\t" "vbroadcastss   4(%[x]), %%ymm15\n\t" \
    "vbroadcastss 64(%[a]), %%ymm8\n\t"  "vbroadcastss  68(%[a]), %%ymm9\n\t" \
    "vbroadcastss 96(%[a]), %%ymm10\n\t" "vbroadcastss 100(%[a]), %%ymm11\n\t" \
    ".p2align 5\n\t" "1:\n\t" \
    "vmovaps  0(%[ne]), %%ymm12\n\t" "vmovaps 32(%[ne]), %%ymm13\n\t" \
    "movq $8, %[gc]\n\t" \
    PF_CD \
    INIT8_512 \
    ".p2align 5\n\t" "2:\n\t" \
    SP512_4GRPR_BLOCK \
    "jnz 2b\n\t"

#define SP512_XB "vbroadcastss 8(%[x]), %%ymm14\n\t" "vbroadcastss 12(%[x]), %%ymm15\n\t"
#define SP512_TAIL \
    "addq $8, %[x]\n\t" \
    "subq $16384, %[b]\n\t"

#define PF5_W1  "prefetchw 1536(%[c])\n\t" "prefetchw 1600(%[c])\n\t" "prefetchw 0(%[c])\n\t" "prefetchw 64(%[c])\n\t"
#define PF5_T0  "prefetcht1 0(%[c])\n\t" "prefetcht1 64(%[c])\n\t" "prefetcht1 1536(%[c])\n\t" "prefetcht1 1600(%[c])\n\t"
#define PF5_W12 PF5_T0 "prefetcht0 0(%[d])\n\t" "prefetcht0 64(%[d])\n\t" "prefetcht0 1024(%[d])\n\t" "prefetcht0 1088(%[d])\n\t"

#define DEF_P512_1(NAME, PF_CD, EPI) \
static __attribute__((noinline, aligned(64))) void NAME(const float *B, const float *ne, float *C, const float *next, int ldb, int skip) { \
    unsigned long ic = 64-skip, gc = 0; \
    const float *x = xi+2*skip, *a = A_str2+256*skip, *b = B + 160; \
    float *c = C+768*skip; \
    const float *pf = next ? next : B; \
    unsigned long pfstep = next ? (unsigned long)ldb * 4 : 0; \
    __asm__ __volatile__( \
        SP512_V6_CORE(PF_CD) \
        EPI \
        SP512_TAIL \
        "addq $3072, %[c]\n\t" \
        "decq %[ic]\n\t" "jnz 1b\n\t" \
        : [ic]"+&r"(ic), [b]"+&r"(b), [x]"+&r"(x), [c]"+&r"(c), [a]"+&r"(a), [pf]"+&r"(pf), [gc]"+&r"(gc) \
        : [ne]"r"(ne), [pfstep]"r"(pfstep) \
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7", \
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"); \
}

#define DEF_P512_2(NAME, PF_CD, EPI) \
static __attribute__((noinline, aligned(32))) void NAME(const float *B, const float *ne, float *C, float *D, const float *next, int ldb, int skip, int p2) { \
    unsigned long ic = 64-skip, gc = 0; \
    const float *x = (p2?SCR256.s.x12:xi)+2*skip, *a = (p2?SCR256.s.a12pack:A_str2)+256*skip, *b = B + 160; \
    float *c = C+768*skip, *d = D+512*skip; \
    const float *pf = next ? next : B; \
    unsigned long pfstep = next ? (unsigned long)ldb * 4 : 0; \
    __asm__ __volatile__( \
        SP512_V6_CORE(PF_CD) \
        EPI \
        SP512_TAIL \
        "addq $3072, %[c]\n\t" "addq $2048, %[d]\n\t" \
        "decq %[ic]\n\t" "jnz 1b\n\t" \
        : [ic]"+&r"(ic), [b]"+&r"(b), [x]"+&r"(x), [c]"+&r"(c), [a]"+&r"(a), [d]"+&r"(d), [pf]"+&r"(pf), [gc]"+&r"(gc) \
        : [ne]"r"(ne), [pfstep]"r"(pfstep) \
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7", \
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"); \
}

#define E5_ADDC(R, O) "vaddps " #O "(%[c]), %%ymm" #R ", %%ymm" #R "\n\t"
#define E5_STC(R, O)  "vmovaps %%ymm" #R ", " #O "(%[c])\n\t"
#define E5_STD(R, O)  "vmovups %%ymm" #R ", " #O "(%[d])\n\t"
#define EPI5_ALL(E) E(0, 0) E(1, 32) E(4, 1024) E(5, 1056) E(2, 64) E(3, 96) E(6, 1088) E(7, 1120)
#define EPI_SCR(E) E(0, 0) E(1, 32) E(4, 1536) E(5, 1568) E(2, 64) E(3, 96) E(6, 1600) E(7, 1632)
#define EPI5_STORE   EPI_SCR(E5_STC) SP512_XB
#define EPI5_ACC     EPI5_ADD1(E5_STD)
#define EPI5_ADD1(ST) EPI_SCR(E5_ADDC) SP512_XB EPI5_ALL(ST)

#define PF5_ACC "prefetcht1 0(%[c])\n\t" "prefetcht1 64(%[c])\n\t" "prefetcht1 1536(%[c])\n\t" "prefetcht1 1600(%[c])\n\t" \
    "prefetchw 1024(%[d])\n\t" "prefetchw 1088(%[d])\n\t" "prefetchw 0(%[d])\n\t" "prefetchw 64(%[d])\n\t"
DEF_P512_2(p128_acc,  PF5_ACC, EPI5_ACC)
#define E5_NTD(R, O) "vmovntps %%ymm" #R ", " #O "(%[d])\n\t"
#define PF5_NTD PF5_T0
#define EPI5_NTD EPI5_ADD1(E5_NTD)
DEF_P512_2(p128_acc_nt, PF5_NTD, EPI5_NTD)
#define FINISH(...) do { \
    if (__builtin_expect(((uintptr_t)C & 31) == 0, 1)) p128_acc_nt(__VA_ARGS__); \
    else p128_acc(__VA_ARGS__); \
} while (0)
DEF_P512_1(p128_store, PF5_W1,  EPI5_STORE)

#define T31_ROW(I,OFF) do { \
    const float *src = x + (I) * s + j; \
    V v = _mm256_loadu_ps(src); \
    __asm__("" : "+x"(v)); \
    V u = _mm256_sub_ps(_mm256_loadu_ps(src + H * s), v); \
    V t = _mm256_sub_ps(v, _mm256_load_ps(y + (OFF))); \
    _mm256_store_ps(d + (OFF), u); \
    _mm256_store_ps(y + (OFF), t); \
} while (0)
#define T31_COL(J,P,E,F) do { \
    const int j = (J); \
    V x0 = _mm256_loadu_ps(x + j), x1 = _mm256_loadu_ps(x + s + j); \
    __asm__("" : "+x"(x0), "+x"(x1)); \
    V u0 = _mm256_sub_ps(_mm256_loadu_ps(x + H*s + j), x0); \
    V u1 = _mm256_sub_ps(_mm256_loadu_ps(x + (H+1)*s + j), x1); \
    V t0 = _mm256_sub_ps(x0, _mm256_load_ps(y + P)); \
    V t1 = _mm256_sub_ps(x1, _mm256_load_ps(y + P + 8)); \
    _mm256_store_ps(d + P, u0); _mm256_store_ps(d + P + 8, u1); \
    _mm256_store_ps(y + P, t0); _mm256_store_ps(y + P + 8, t1); \
    E = _mm256_fnmadd_ps(u0, u1, E); \
    F = _mm256_fnmadd_ps(t0, t1, F); \
    T31_ROW(64,j); T31_ROW(65,j+64); \
} while (0)
static __attribute__((noinline, hot, aligned(64), optimize("Os"))) void prep_b_t31(
    const float *restrict x, int ld, float *restrict y, float *restrict bias) {
    const ptrdiff_t s = ld;
    float *d = Bp;
    V e0 = _mm256_setzero_ps(), e1 = e0, e2 = e0, e3 = e0;
    V f0 = e0, f1 = e0, f2 = e0, f3 = e0;
    for (int g = 0; g < H/4; ++g) {
        T31_COL(0,32,e0,f0); T31_COL(8,48,e1,f1);
        T31_COL(16,96,e2,f2); T31_COL(24,112,e3,f3);
        d += 128; y += 128; x += 2*s;
    }
    _mm256_store_ps(ne_buf,e0); _mm256_store_ps(ne_buf+8,e1);
    _mm256_store_ps(ne_buf+16,e2); _mm256_store_ps(ne_buf+24,e3);
    _mm256_store_ps(bias,f0); _mm256_store_ps(bias+8,f1);
    _mm256_store_ps(bias+16,f2); _mm256_store_ps(bias+24,f3);
}
#undef T31_COL
#undef T31_ROW

/* P1, P7 and P5 at byte offsets 0, 512 and 1024 in each scratch row. */
#define P6_PAIR(R,O,S,P,D,F) \
    "vaddps " #O "+512(%[c]), %%ymm" #R ", %%ymm14\n\t" \
    "vaddps " #P "+512(%[c]), %%ymm" #S ", %%ymm15\n\t" \
    "vmovaps " #O "+1024(%[c]), %%ymm12\n\t" \
    "vmovaps " #P "+1024(%[c]), %%ymm13\n\t" \
    "vmovaps %%ymm14, " #O "+512(%[c])\n\t" \
    "vmovaps %%ymm15, " #P "+512(%[c])\n\t" \
    "vaddps %%ymm12, %%ymm" #R ", %%ymm" #R "\n\t" \
    "vaddps %%ymm13, %%ymm" #S ", %%ymm" #S "\n\t" \
    "vaddps %%ymm12, %%ymm14, %%ymm12\n\t" \
    "vaddps %%ymm13, %%ymm15, %%ymm13\n\t" \
    "vmovaps %%ymm" #R ", " #O "+1024(%[c])\n\t" \
    "vmovaps %%ymm" #S ", " #P "+1024(%[c])\n\t" \
    STORE22 " %%ymm12, " #D "(%[d])\n\t" \
    STORE22 " %%ymm13, " #F "(%[d])\n\t"
#define EPI_P6 EPI_SCR(E5_ADDC) P6_PAIR(0,0,4,1536,0,1024) P6_PAIR(1,32,5,1568,32,1056) \
    P6_PAIR(2,64,6,1600,64,1088) P6_PAIR(3,96,7,1632,96,1120) SP512_XB
#define PF_P6 PF5_T0 \
    "prefetcht0 1024(%[c])\n\t" "prefetcht0 1088(%[c])\n\t" "prefetcht0 2560(%[c])\n\t" "prefetcht0 2624(%[c])\n\t" \
    "prefetcht1 512(%[c])\n\t" "prefetcht1 576(%[c])\n\t" "prefetcht1 2048(%[c])\n\t" "prefetcht1 2112(%[c])\n\t"
#define STORE22 "vmovups"
DEF_P512_2(p128_p6, PF_P6, EPI_P6)
#undef STORE22
#define STORE22 "vmovntps"
DEF_P512_2(p128_p6_nt, PF_P6, EPI_P6)
#undef STORE22
#undef FMA_I
#undef INIT8_512

/* Match each leaf epilogue for rows 0 and 1, including unaligned C.
 * Only final quadrants are eligible for streaming stores. */
enum { STORE, FIN };
static inline __attribute__((always_inline)) void first_out(
        const First *first, float *c, float *d, int op, int stream) {
    for(int r=0;r<2;++r)
        for(int l=0;l<4;++l) {
            int i=r*384+8*l;
            V t=first->v[r][l];
            if(op==FIN) t+=_mm256_load_ps(c+i);
            float *p=op==STORE?c+i:d+r*256+8*l;
            if(stream) _mm256_stream_ps(p,t);
            else _mm256_storeu_ps(p,t);
        }
}
static __attribute__((noinline,noclone,aligned(64),optimize("O2"))) void wino256(
        const float * restrict A, const float * restrict B, float * restrict C) {
    const int h=H*256;
    float *t11=SCR256.s.tmp,*t21=t11+H;
    float *t22=t21+H;
    const int nt=((uintptr_t)C&31)==0;
    First first;
    prep_a_copy(A,256);
    for(int j=96;j>=0;j-=32) {
        float *y=Y[j/32], *n=ny[j/32];
        first_copy(&first,B+j,y,n,NULL,NULL);
        first_out(&first,t11+j,NULL,STORE,0);
        p128_store(y,n,t11+j,j?B+j-32:B+H+96,256,1);
    }
    prep_a_omx(A+h,256);
    for(int j=96;j>=0;j-=32) {
        prep_b_t31(B+H+j,256,Y[j/32],ny[j/32]);
        p128_store(Bp,ne_buf,t21+j,j?B+H+j-32:A+h,256,0);
    }
    prep_a_sum(A+h,A+h+H,256);
    for(int j=0;j<H;j+=32)
        p128_store(Y[j/32],ny[j/32],t22+j,j<96?Y[j/32+1]:A+96,j<96?32:256,0);
    prep_a_omx(A,256);
    for(int j=96;j>=0;j-=32) {
        float *y=Y[j/32], *n=ny[j/32];
        if(j) first_xmo(&first,B+h+H+j,y,n,NULL,NULL);
        else first_save(&first,B+h+H,y,n,Bp,ne_buf);
        #define P6_HEAD(STORE_C) do { \
            _Pragma("GCC unroll 2") \
            for(int r=0;r<2;++r) { \
                _Pragma("GCC unroll 4") \
                for(int l=0;l<4;++l) { \
                    int k=j+384*r+8*l, out=j+256*r+8*l; \
                    V u2=first.v[r][l]+_mm256_load_ps(t11+k); \
                    V u3=u2+_mm256_load_ps(t21+k); \
                    V p5=_mm256_load_ps(t22+k); \
                    _mm256_store_ps(t21+k,u3); \
                    _mm256_store_ps(t22+k,u2+p5); \
                    STORE_C(C+h+H+out,u3+p5); \
                } \
            } \
        } while(0)
        if(nt) {
            P6_HEAD(_mm256_stream_ps);
            p128_p6_nt(y,n,t11+j,C+h+H+j,A+H+j,256,1,0);
        } else {
            P6_HEAD(_mm256_storeu_ps);
            p128_p6(y,n,t11+j,C+h+H+j,A+H+j,256,1,0);
        }
        #undef P6_HEAD
    }
    pack_s4_a12(A+H);
    for(int j=0;j<H;j+=32) {
        if(j) {
            first_copy(&first,B+h+H+j,Bp,ne_buf,NULL,NULL);
            first_out(&first,t22+j,C+H+j,FIN,nt);
        }
        FINISH(Bp,ne_buf,t22+j,C+H+j,j<96?B+h+H+j+32:B+h,256,j!=0,0);
    }
    /* P2 reads A12 saved with S4. */
    for(int j=0;j<H;j+=32) {
        first_b21(&first,B+h+j,Y[j/32],ny[j/32]);
        first_out(&first,t11+j,C+j,FIN,nt);
        FINISH(Bp,ne_buf,t11+j,C+j,j<96?B+h+j+32:A+h+H,256,1,1);
    }
    prep_a_copy(A+h+H,256);
    for(int j=96;j>=0;j-=32)
        FINISH(Y[j/32],ny[j/32],t21+j,C+h+j,j?Y[j/32-1]+16:NULL,j?32:0,0,0);
}

#endif

__attribute__((aligned(16)))
void challenge_gemm(const float * restrict A, const float * restrict B, float * restrict C,
                    int M, int N, int K) {
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 256) | (N ^ 256) | (K ^ 256)) == 0, 1)) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        static int hp_done;
        if (__builtin_expect(!hp_done, 0)) {
            hp_done = 1;
            madvise(&SCR256, sizeof SCR256, MADV_HUGEPAGE);
            madvise(&SCR256, sizeof SCR256, 23);  /* MADV_POPULATE_WRITE */
        }
#endif
        wino256(A, B, C);
        _mm_sfence();  /* Finish streaming stores to C12 before returning. */
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}

