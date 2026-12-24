/* v25 (vvariahb, MIT): Derived from #23933 (tcb_dna, MIT, 165.304); EXACT SP512_GRPR/p128_* preserved + sa_s312/sa_tail O3 + P5->T2 + C+cp+528->T1. */
/* Derived from autoprize entry #22567 by SohaibAli9, MIT-licensed. */
/* Derived from autoprize entry #14386 by apullin, MIT-licensed. */
/* SPDX-License-Identifier: MIT
 * Adapt the early B loads of champ_n32_v7 to packed Winograd sums.
 * Keep the eight accumulators in ymm8..15. The top FMA for columns
 * 16..23 releases ymm0/1. Fetch columns 24..31 there and finish the
 * bottom factors in place in ymm4/5.
 * In group zero, one bottom add precedes the loads. The other three
 * groups issue both loads immediately after the top FMA.
 * In the first tile, load columns 16..23 as soon as ymm14 is free.
 * Issue both high loads before the first direct FMA for these columns.
 * Based on apullin champ_n1024_v6 and the six-slot layout of
 * apullin #11974 and tcb_dna #13254 (MIT). The B producers write
 * B21 straight to slot six. The panels of each right-side pair
 * share a stride, so the existing fused T3 and T4 reads still work.
 * The next panel is prefetched into L1 by the leaf kernels.
 * Zen 3 N = 1024, based on tcb_dna #11220 and saatvik-viniak #11590 (MIT).
 * Share the A11 correction routine across five packers. Request huge pages
 * before the first pack and use the 32-column product strips of tugay
 * #12269. Adapt the raw B path of tcb_dna #12357, including the
 * 2x32 P5 tail, to both direct and subtracted inputs. Compute the B22
 * correction in the T3/T1 transform. Prefetch the output strips into L1.
 */
/* Derived from autoprize entries #8826/#8804/#5825/#5771/#5709/#5647/#5577/#7676/#7652/#5908/#5893 by apullin, #6455 by Lexovian,
 * #5739/#5630 by tugay, #5700/#3673/#7572 by saatvik-viniak, #8507/#2311 by CubeJerry,
 * and #8401/#8540/#8691/#8467/#5821/#5762/#5635/#3515/#7829/#6991/#5892 by tcb_dna, #6314 by antoine-olivier, MIT-licensed.
 * On #9081 by zi7fa-agent (#8983 by tcb_dna), fold seven P1 corrections into the A producers. */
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

static __attribute__((noinline, cold, optimize("O3"))) void gemm_fallback(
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

#define H 128
#define LDT 528
#define PAIR_GAP 272
#define PAD_STRIDE 272
/* Keep the B pitch independent of the 128 x 32 product panel pitch.
 * RT and DN are in floats. The U3 epilogue uses RT in bytes. */
#define PANEL_C 4272
#define CP(k) ((k) * PANEL_C)
#define RT (4 * PANEL_C)
#define DN (8 * PANEL_C)
#define CIDX(i,j) (((i) >> 7)*DN + ((i) & 127)*32 + CP((j) >> 5))
#define PBUF (69776)
_Static_assert(PBUF >= PAD_STRIDE*256 && PBUF % 16 == 0, "T2 and alignment");
_Static_assert(16*PANEL_C <= PBUF && PANEL_C >= 4096, "C panel spacing");
_Static_assert(RT*sizeof(float) == 68352, "U3 displacement");
#define BUF __attribute__((aligned(64)))
typedef __m256 V;

static union {
    struct {
        float Y[H / 32][4272] BUF;
        float Bp[H * 32 + 112] BUF;
        float xi[H + 8] BUF;
        float ne_buf[32] BUF;
        float ny[H / 32][32] BUF;
        float A_str2[H * H + 64] BUF;
        float SA[7][PBUF];
        /* Six right-side slots. The first two hold T2 and, after
         * packing, the P5 result. Two 528-wide pairs hold B11/T1
         * and B22/B21, with B21 in the sixth slot. */
        float TB[2][PBUF];
        float pair[2*256*LDT + PAIR_GAP];
        float saved22[4][4272] BUF;
        float p1_corr[7 * (H + 16)] BUF; /* P1 row corrections, one line of padding per panel. */
        float x2[H+8] BUF, x4[H+8] BUF, x3[H+8] BUF, x7[H+8] BUF;
    } s;
    char _hp[4194304];
} POOL4M __attribute__((aligned(2097152)));
#define POOL   (POOL4M.s)
#define xi     (POOL4M.s.xi)
#define ne_buf (POOL4M.s.ne_buf)
#define ny     (POOL4M.s.ny)
#define Bp     (POOL4M.s.Bp)
#define Y      (POOL4M.s.Y)
#define A_str2 (POOL4M.s.A_str2)

#define T31_ROW(I, OFF) do { \
    const float *src = x + (I) * s + j; \
    V v = _mm256_loadu_ps(src); if (neg) v -= _mm256_loadu_ps(neg+(I)*528+j); \
    __asm__("" : "+x"(v)); \
    V b = _mm256_loadu_ps(src + H * s); if (neg) b -= _mm256_loadu_ps(neg+((I)+H)*528+j); \
    _mm256_store_ps(panel + (OFF), b); \
    V u = _mm256_sub_ps(b, v); \
    _mm256_store_ps(d + (OFF), u); \
    _mm256_store_ps(y + (OFF), _mm256_sub_ps(v, _mm256_load_ps(y + (OFF)))); \
} while (0)
#define T31_PAIR(I, OFF, E, F, G) do { \
    const float *src = x + (I) * s + j; \
    V v0 = _mm256_loadu_ps(src), v1 = _mm256_loadu_ps(src + s); \
    if (neg) { v0 -= _mm256_loadu_ps(neg+(I)*528+j); v1 -= _mm256_loadu_ps(neg+((I)+1)*528+j); } \
    __asm__("" : "+x"(v0), "+x"(v1)); \
    V b0 = _mm256_loadu_ps(src + H * s), b1 = _mm256_loadu_ps(src + (H + 1)*s); \
    if (neg) { b0 -= _mm256_loadu_ps(neg+((I)+H)*528+j); b1 -= _mm256_loadu_ps(neg+((I)+H+1)*528+j); } \
    _mm256_store_ps(panel + (OFF), b0); _mm256_store_ps(panel + (OFF) + 8, b1); \
    __asm__("" : "+x"(b0), "+x"(b1)); \
    (G) = _mm256_fnmadd_ps(b0, b1, (G)); \
    V u0 = _mm256_sub_ps(b0, v0); \
    V u1 = _mm256_sub_ps(b1, v1); \
    (E) = _mm256_fnmadd_ps(u0, u1, (E)); \
    _mm256_store_ps(d + (OFF), u0); _mm256_store_ps(d + (OFF) + 8, u1); \
    V w0 = _mm256_sub_ps(v0, _mm256_load_ps(y + (OFF))); \
    V w1 = _mm256_sub_ps(v1, _mm256_load_ps(y + (OFF) + 8)); \
    (F) = _mm256_fnmadd_ps(w0, w1, (F)); \
    _mm256_store_ps(y + (OFF), w0); _mm256_store_ps(y + (OFF) + 8, w1); \
} while (0)

static inline __attribute__((always_inline)) void t31_impl(
    const float * restrict x, int ld, float *restrict panel, float * restrict y, float * restrict bias, const float *restrict neg) {
    const ptrdiff_t s = ld;
    V e0 = _mm256_setzero_ps(), e1 = e0, e2 = e0, e3 = e0;
    V f0 = e0, f1 = e0, f2 = e0, f3 = e0;
    V h0=e0, h1=e0, h2=e0, h3=e0;
    float * restrict d = Bp;
    _Pragma("GCC unroll 2")
    for (int g = 0; g < H / 2; g += 2, d += 128, y += 128, panel += 128) {
        int j = 0;  T31_ROW(64 + g, 0);  T31_ROW(65 + g, 64); T31_PAIR(g, 32,  e0, f0, h0);
        j = 8;      T31_ROW(64 + g, 8);  T31_ROW(65 + g, 72); T31_PAIR(g, 48,  e1, f1, h1);
        j = 16;     T31_ROW(64 + g, 16); T31_ROW(65 + g, 80); T31_PAIR(g, 96,  e2, f2, h2);
        j = 24;     T31_ROW(64 + g, 24); T31_ROW(65 + g, 88); T31_PAIR(g, 112, e3, f3, h3);
    }
    _mm256_store_ps(panel, h0); _mm256_store_ps(panel+8, h1);
    _mm256_store_ps(panel+16, h2); _mm256_store_ps(panel+24, h3);
    _mm256_store_ps(ne_buf, e0); _mm256_store_ps(ne_buf + 8, e1);
    _mm256_store_ps(ne_buf + 16, e2); _mm256_store_ps(ne_buf + 24, e3);
    _mm256_store_ps(bias, f0); _mm256_store_ps(bias + 8, f1);
    _mm256_store_ps(bias + 16, f2); _mm256_store_ps(bias + 24, f3);
}
static __attribute__((noinline, hot, aligned(64), optimize("O3"))) void prep_b_t31_save(
    const float *x, int ld, float *panel, float *y, float *bias) {
    t31_impl(x,ld,panel,y,bias,NULL);
}
static __attribute__((noinline, hot, aligned(64), optimize("O3"))) void prep_b_t31_sub(
    const float *x, int ld, float *panel, float *y, float *bias, const float *neg) {
    t31_impl(x,ld,panel,y,bias,neg);
}
#undef T31_ROW
#undef T31_PAIR

#define PK_SEC(O,X,D,R) PK_RAW1(O,X,D,R) PK_ST(O,X,D,R)
#define PK_RAW1(O,X,D,R) "vmovups " #O "(%[" #X "],%[step]), %%ymm" #R "\n\t"
#define PK_RAW(O,X,D,R) \
    "vmovups " #O "(%[" #X "]), %%ymm" #R "\n\t"
#define PK_ST(O,X,D,R) \
    "vmovaps %%ymm" #R ", " #D "(%[d])\n\t"
#define PK_COPY(O,X,D,R) PK_RAW(O,X,D,R) PK_ST(O,X,D,R)
#define PK_NOTHING(D,R)

/* Each A pair starts on a 64-byte boundary. The head and tail
 * kernels take four 8-byte steps, then bit 5 requests the 96-byte
 * skip. Count eight full groups outside that short inner loop. */
_Static_assert(PBUF % 16 == 0, "A panel alignment");
#define PK_ACC(R,O) "vaddps " #O "(%[out]), %%ymm" #R ", %%ymm" #R "\n\t"
#define Z0
#define Z1 , const float *zp
#define ZADV "addq $4224, %[zp]\n\t"
#define ZREG , [zp]"+&r"(zp)
#define ZOFFxp "0"
#define ZOFFxs "135168"
#define ZSUB(O,X,R,N) "vsubps " #O "+" ZOFF##X "+" #N "(%[zp]), %%ymm" #R ", %%ymm" #R "\n\t"
#define SUB_COPY(O,X,D,R) PK_RAW(O,X,D,R) ZSUB(O,X,R,0) PK_ST(O,X,D,R)
#define SUB_SEC(O,X,D,R) PK_RAW1(O,X,D,R) ZSUB(O,X,R,2112) PK_ST(O,X,D,R)
#define PK_FIRST(NAME,LD,ODD,POST,YSTEP,YETA,AC,ZS,ZA,ZR) \
static __attribute__((noinline, aligned(64))) void NAME(float *out, const float *src, int ld, const float *ap, \
        float *dst, float *bias, float *ydst, float *ybias ZS) { \
    const float *xp=src, *xs=src+64*ld; \
    float *d=dst+32, *y=ydst?ydst+32:NULL; \
    unsigned long gc=8; \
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
    ".p2align 6\n\t" \
    "1:\n\t" \
    "vbroadcastss 64(%[ap]), %%ymm12\n\t" \
    "vbroadcastss 96(%[ap]), %%ymm13\n\t" \
    LD(0,xp,0,14) \
    LD(32,xp,64,15) \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t" \
    POST(0,14) \
    LD(64,xp,256,14) \
    "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t" \
    POST(64,15) \
    LD(96,xp,320,15) \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t" \
    POST(256,14) \
    "vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t" \
    POST(320,15) \
    "vbroadcastss 0(%[ap]), %%ymm12\n\t" \
    "vbroadcastss 32(%[ap]), %%ymm13\n\t" \
    LD(0,xs,-128,14) \
    LD(32,xs,-96,15) \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t" \
    POST(-128,14) \
    LD(64,xs,-64,14) \
    "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t" \
    POST(-96,15) \
    LD(96,xs,-32,15) \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t" \
    POST(-64,14) \
    "vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t" \
    POST(-32,15) \
    "vbroadcastss 68(%[ap]), %%ymm12\n\t" \
    "vbroadcastss 100(%[ap]), %%ymm13\n\t" \
    ODD(0,xp,32,14) \
    ODD(32,xp,96,15) \
    "vfnmadd231ps 0(%[d]), %%ymm14, %%ymm8\n\t" \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t" \
    POST(32,14) \
    ODD(64,xp,288,14) \
    "vfnmadd231ps 64(%[d]), %%ymm15, %%ymm9\n\t" \
    "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t" \
    POST(96,15) \
    ODD(96,xp,352,15) \
    "vfnmadd231ps 256(%[d]), %%ymm14, %%ymm10\n\t" \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t" \
    POST(288,14) \
    "vfnmadd231ps 320(%[d]), %%ymm15, %%ymm11\n\t" \
    "vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t" \
    POST(352,15) \
    "vbroadcastss 4(%[ap]), %%ymm12\n\t" \
    "vbroadcastss 36(%[ap]), %%ymm13\n\t" \
    ODD(0,xs,128,14) \
    ODD(32,xs,160,15) \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t" \
    POST(128,14) \
    ODD(64,xs,192,14) \
    "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t" \
    POST(160,15) \
    ODD(96,xs,224,15) \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t" \
    POST(192,14) \
    "vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t" \
    POST(224,15) \
    "addq $512, %[d]\n\t" \
    YSTEP ZA \
    "leaq (%[xp],%[step],2), %[xp]\n\t" \
    "leaq (%[xs],%[step],2), %[xs]\n\t" \
    "addq $8, %[ap]\n\t" \
    "testb $32, %b[ap]\n\t" "jz 1b\n\t" "addq $96, %[ap]\n\t" "decl %k[gc]\n\t" "jnz 1b\n\t" \
    "vmovaps %%ymm8, 0(%[bias])\n\t" \
    "vmovaps %%ymm9, 32(%[bias])\n\t" \
    "vmovaps %%ymm10, 64(%[bias])\n\t" \
    "vmovaps %%ymm11, 96(%[bias])\n\t" \
    AC(0,0) "vmovaps %%ymm0, 0(%[out])\n\t" \
    AC(1,32) "vmovaps %%ymm1, 32(%[out])\n\t" \
    AC(2,64) "vmovaps %%ymm2, 64(%[out])\n\t" \
    AC(3,96) "vmovaps %%ymm3, 96(%[out])\n\t" \
    AC(4,128) "vmovaps %%ymm4, 128(%[out])\n\t" \
    AC(5,160) "vmovaps %%ymm5, 160(%[out])\n\t" \
    AC(6,192) "vmovaps %%ymm6, 192(%[out])\n\t" \
    AC(7,224) "vmovaps %%ymm7, 224(%[out])\n\t" \
    YETA \
        : [xp]"+&r"(xp),[xs]"+&r"(xs),[ap]"+&r"(ap),[d]"+&r"(d),[y]"+&r"(y),[gc]"+&r"(gc) ZR \
        : [out]"r"(out),[bias]"r"(bias),[ybias]"r"(ybias),[step]"r"((ptrdiff_t)ld*4) \
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7", \
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"); \
}
PK_FIRST(first_copy,PK_COPY,PK_SEC,PK_NOTHING,"","",PK_NOTHING,Z0,Z0,Z0)
PK_FIRST(first_copy_sub,SUB_COPY,SUB_SEC,PK_NOTHING,"","",PK_NOTHING,Z1,ZADV,ZREG)
/* D and Y point at the paired rows. S is the relative offset of
 * the first ordinary row, since its column halves are adjacent. */
#define D16_FMA(B,C,D) \
    "vfmadd231ps %%ymm" #B ", %%ymm12, %%ymm" #C "\n\t" \
    "vfmadd231ps %%ymm" #B ", %%ymm13, %%ymm" #D "\n\t"
#define D16_PACK(O,B,T) \
    "vmovaps %%ymm" #B ", " #O "(%[d])\n\t" \
    "vsubps " #O "(%[y]), %%ymm" #B ", %%ymm" #T "\n\t" \
    "vmovaps %%ymm" #T ", " #O "(%[y])\n\t"
#define D16_STD(O,B,T) \
    "vmovaps %%ymm" #B ", " #O "(%[d],%[off])\n\t" \
    "vsubps " #O "(%[y],%[off]), %%ymm" #B ", %%ymm" #T "\n\t" \
    "vmovaps %%ymm" #T ", " #O "(%[y],%[off])\n\t"
#define D16_BCAST(O) \
    "vbroadcastss " #O "(%[ap]), %%ymm12\n\t" \
    "vbroadcastss 32+" #O "(%[ap]), %%ymm13\n\t"
#define RAW_SUB(O,X,D,R) PK_RAW(O,X,D,R) ZSUB(O,X,R,0)
#define RAW1_SUB(O,X,D,R) PK_RAW1(O,X,D,R) ZSUB(O,X,R,2112)
#define D16_HALF(COL,S,EV,OD,ZA,ZR) do { \
    const float *xp=src+(COL), *xs=xp+64*ld, *ap=a; \
    float *d=Bp+32+4*(COL), *y=ydst+32+4*(COL); \
    unsigned long gc=8; \
    __asm__ __volatile__( \
    "vxorps %%xmm0, %%xmm0, %%xmm0\n\t" \
    "vxorps %%xmm1, %%xmm1, %%xmm1\n\t" \
    "vxorps %%xmm2, %%xmm2, %%xmm2\n\t" \
    "vxorps %%xmm3, %%xmm3, %%xmm3\n\t" \
    "vxorps %%xmm4, %%xmm4, %%xmm4\n\t" \
    "vxorps %%xmm5, %%xmm5, %%xmm5\n\t" \
    "vxorps %%xmm6, %%xmm6, %%xmm6\n\t" \
    "vxorps %%xmm7, %%xmm7, %%xmm7\n\t" \
    ".p2align 5\n\t1:\n\t" \
    D16_BCAST(64) \
    EV(0,xp,0,8) EV(32,xp,64,9) \
    D16_FMA(8,0,2) D16_FMA(9,1,3) \
    D16_PACK(0,8,10) D16_PACK(64,9,11) \
    D16_BCAST(0) \
    EV(0,xs,0,14) EV(32,xs,0,15) \
    D16_FMA(14,0,2) D16_FMA(15,1,3) \
    D16_STD(0,14,14) D16_STD(32,15,15) \
    D16_BCAST(68) \
    OD(0,xp,0,14) OD(32,xp,0,15) \
    "vfnmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfnmadd231ps %%ymm9, %%ymm15, %%ymm5\n\t" \
    D16_FMA(14,0,2) D16_FMA(15,1,3) \
    D16_PACK(32,14,14) D16_PACK(96,15,15) \
    "vfnmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t" \
    "vfnmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t" \
    D16_BCAST(4) \
    OD(0,xs,0,14) OD(32,xs,0,15) \
    D16_FMA(14,0,2) D16_FMA(15,1,3) \
    D16_STD(256,14,14) D16_STD(288,15,15) \
    "addq $512, %[d]\n\t" "addq $512, %[y]\n\t" ZA \
    "leaq (%[xp],%[step],2), %[xp]\n\t" \
    "leaq (%[xs],%[step],2), %[xs]\n\t" \
    "addq $8, %[ap]\n\t" \
    "testb $32, %b[ap]\n\t" "jz 1b\n\t" "addq $96, %[ap]\n\t" "decl %k[gc]\n\t" "jnz 1b\n\t" \
    PK_ACC(0,0) PK_ACC(1,32) PK_ACC(2,128) PK_ACC(3,160) \
    "vmovaps %%ymm4, 0(%[bias])\n\t" "vmovaps %%ymm5, 32(%[bias])\n\t" \
    "vmovaps %%ymm6, 0(%[ybias])\n\t" "vmovaps %%ymm7, 32(%[ybias])\n\t" \
    "vmovaps %%ymm0, 0(%[out])\n\t" "vmovaps %%ymm1, 32(%[out])\n\t" \
    "vmovaps %%ymm2, 128(%[out])\n\t" "vmovaps %%ymm3, 160(%[out])\n\t" \
        : [xp]"+&r"(xp),[xs]"+&r"(xs),[ap]"+&r"(ap),[d]"+&r"(d),[y]"+&r"(y),[gc]"+&r"(gc) ZR \
        : [off]"r"((ptrdiff_t)(S)),[out]"r"(out+(COL)),[bias]"r"(ne_buf+(COL)),[ybias]"r"(ybias+(COL)),[step]"r"((ptrdiff_t)ld*4) \
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7", \
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"); \
} while (0)
static __attribute__((noinline, aligned(64))) void first_dual(float *out, const float *src, int ld,
        const float *a, float *ydst, float *ybias) {
    _Pragma("GCC unroll 1")
    for (int col=0; col<32; col+=16)
        D16_HALF(col,-128-12*col,PK_RAW,PK_RAW1,Z0,Z0);
}
static __attribute__((noinline, aligned(64))) void first_dual_sub(float *out, const float *src, int ld,
        const float *a, float *ydst, float *ybias, const float *neg) {
    _Pragma("GCC unroll 1")
    for (int col=0; col<32; col+=16) {
        const float *zp = neg + col;
        D16_HALF(col,-128-12*col,RAW_SUB,RAW1_SUB,ZADV,ZREG);
    }
}
#undef PK_FIRST

/* Direct last two rows of P5. Store T2 over T1 after both FMAs.
 * The ordinary row separates each paired store from its bias load. */
#define T32_LANE(O,C,D,EXTRA) \
    "vmovaps " #O "(%[yp]), %%ymm14\n\t" \
    "vmovaps " #O "(%[xp]), %%ymm15\n\t" \
    D16_FMA(14,C,D) \
    "vsubps %%ymm14, %%ymm15, %%ymm15\n\t" \
    EXTRA \
    "vmovaps %%ymm15, " #O "(%[yp])\n\t"
#define T32_BIAS(O,R) "vfnmadd231ps " #O "(%[yp]), %%ymm15, %%ymm" #R "\n\t"
#define T32_ROW(A,O,P,Q,R) \
    D16_BCAST(A) \
    T32_LANE(O,0,4,"") T32_LANE(P,1,5,"") \
    T32_LANE(Q,2,6,"") T32_LANE(R,3,7,"")
static __attribute__((noinline,hot,aligned(128))) void tail_p5_t2(
        float *out, const float *panel, float *py, float *bias, const float *ap) {
    const float *xp=panel+32;
    float *yp=py+32;
    unsigned long gc=8;
    __asm__ __volatile__(
        "vxorps %%xmm0, %%xmm0, %%xmm0\n\t"
        "vxorps %%xmm1, %%xmm1, %%xmm1\n\t"
        "vxorps %%xmm2, %%xmm2, %%xmm2\n\t"
        "vxorps %%xmm3, %%xmm3, %%xmm3\n\t"
        "vxorps %%xmm4, %%xmm4, %%xmm4\n\t"
        "vxorps %%xmm5, %%xmm5, %%xmm5\n\t"
        "vxorps %%xmm6, %%xmm6, %%xmm6\n\t"
        "vxorps %%xmm7, %%xmm7, %%xmm7\n\t"
        "vxorps %%xmm8, %%xmm8, %%xmm8\n\t"
        "vxorps %%xmm9, %%xmm9, %%xmm9\n\t"
        "vxorps %%xmm10, %%xmm10, %%xmm10\n\t"
        "vxorps %%xmm11, %%xmm11, %%xmm11\n\t"
        ".p2align 5\n\t1:\n\t"
        T32_ROW(64,0,64,256,320)
        T32_ROW(0,-128,-96,-64,-32)
        D16_BCAST(68)
        T32_LANE(32,0,4,T32_BIAS(0,8))
        T32_LANE(96,1,5,T32_BIAS(64,9))
        T32_LANE(288,2,6,T32_BIAS(256,10))
        T32_LANE(352,3,7,T32_BIAS(320,11))
        T32_ROW(4,128,160,192,224)
        "addq $512, %[xp]\n\t" "addq $512, %[yp]\n\t"
        "addq $8, %[ap]\n\t" "testb $32, %b[ap]\n\t" "jz 1b\n\t" "addq $96, %[ap]\n\t" "decl %k[gc]\n\t" "jnz 1b\n\t"
        "vmovaps %%ymm8, 0(%[bias])\n\t" "vmovaps %%ymm9, 32(%[bias])\n\t"
        "vmovaps %%ymm10, 64(%[bias])\n\t" "vmovaps %%ymm11, 96(%[bias])\n\t"
        "vmovaps %%ymm0, 0(%[out])\n\t" "vmovaps %%ymm1, 32(%[out])\n\t"
        "vmovaps %%ymm2, 64(%[out])\n\t" "vmovaps %%ymm3, 96(%[out])\n\t"
        "vmovaps %%ymm4, 128(%[out])\n\t" "vmovaps %%ymm5, 160(%[out])\n\t"
        "vmovaps %%ymm6, 192(%[out])\n\t" "vmovaps %%ymm7, 224(%[out])\n\t"
        : [xp]"+&r"(xp),[yp]"+&r"(yp),[ap]"+&r"(ap),[gc]"+&r"(gc)
        : [out]"r"(out),[bias]"r"(bias)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory");
}
#undef T32_ROW
#undef T32_BIAS
#undef T32_LANE

#define PFHD "prefetcht2 (%[pf])\n\t" "prefetcht2 (%[pf],%[pfstep])\n\t" "leaq (%[pf],%[pfstep],2), %[pf]\n\t"
#define FMA_I "vfmadd231ps "
#define INIT8_512 \
"vsubps %%ymm0, %%ymm4, %%ymm8\n\t" "vsubps %%ymm1, %%ymm4, %%ymm12\n\t" \
"vsubps %%ymm0, %%ymm5, %%ymm9\n\t" "vsubps %%ymm1, %%ymm5, %%ymm13\n\t" \
"vmovaps 64(%[ne]), %%ymm4\n\t" "vmovaps 96(%[ne]), %%ymm5\n\t" \
"vsubps %%ymm0, %%ymm4, %%ymm10\n\t" "vsubps %%ymm1, %%ymm4, %%ymm14\n\t" \
PFHD \
"vsubps %%ymm0, %%ymm5, %%ymm11\n\t" "vsubps %%ymm1, %%ymm5, %%ymm15\n\t"
#define SP512_GRPR(BOFF, OFF, NOFF, TAIL) \
"vmovaps " #BOFF "+0(%[b]), %%ymm4\n\t" "vmovaps " #BOFF "+32(%[b]), %%ymm5\n\t" \
"vaddps %%ymm5, %%ymm6, %%ymm0\n\t" "vaddps %%ymm4, %%ymm2, %%ymm1\n\t" \
FMA_I "%%ymm1, %%ymm0, %%ymm8\n\t" \
"vaddps %%ymm5, %%ymm7, %%ymm0\n\t" "vaddps %%ymm4, %%ymm3, %%ymm1\n\t" \
"vmovaps " #BOFF "+64(%[b]), %%ymm4\n\t" "vmovaps " #BOFF "+96(%[b]), %%ymm5\n\t" \
FMA_I "%%ymm1, %%ymm0, %%ymm12\n\t" \
"vaddps %%ymm5, %%ymm6, %%ymm0\n\t" "vaddps %%ymm4, %%ymm2, %%ymm1\n\t" \
FMA_I "%%ymm1, %%ymm0, %%ymm9\n\t" \
"vaddps %%ymm5, %%ymm7, %%ymm0\n\t" "vaddps %%ymm4, %%ymm3, %%ymm1\n\t" \
"vbroadcastss 0+" #OFF "(%[a]), %%ymm4\n\t" "vbroadcastss 32+" #OFF "(%[a]), %%ymm5\n\t" \
FMA_I "%%ymm1, %%ymm0, %%ymm13\n\t" \
"vmovaps " #BOFF "+-64(%[b]), %%ymm0\n\t" "vmovaps " #BOFF "+-32(%[b]), %%ymm1\n\t" \
FMA_I "%%ymm0, %%ymm4, %%ymm10\n\t" FMA_I "%%ymm0, %%ymm5, %%ymm14\n\t" \
FMA_I "%%ymm1, %%ymm4, %%ymm11\n\t" FMA_I "%%ymm1, %%ymm5, %%ymm15\n\t" \
"vmovaps " #BOFF "+-128(%[b]), %%ymm0\n\t" "vmovaps " #BOFF "+-96(%[b]), %%ymm1\n\t" \
FMA_I "%%ymm0, %%ymm4, %%ymm8\n\t" FMA_I "%%ymm0, %%ymm5, %%ymm12\n\t" \
FMA_I "%%ymm1, %%ymm4, %%ymm9\n\t" FMA_I "%%ymm1, %%ymm5, %%ymm13\n\t" \
"vmovaps " #BOFF "+256(%[b]), %%ymm4\n\t" "vmovaps " #BOFF "+288(%[b]), %%ymm5\n\t" \
"vaddps %%ymm5, %%ymm6, %%ymm0\n\t" "vaddps %%ymm4, %%ymm2, %%ymm1\n\t" \
FMA_I "%%ymm1, %%ymm0, %%ymm10\n\t" \
".if " #OFF " == 0\n\t" \
"vaddps %%ymm5, %%ymm7, %%ymm5\n\t" \
".endif\n\t" \
"vmovaps " #BOFF "+320(%[b]), %%ymm0\n\t" "vmovaps " #BOFF "+352(%[b]), %%ymm1\n\t" \
".if " #OFF " != 0\n\t" \
"vaddps %%ymm5, %%ymm7, %%ymm5\n\t" \
".endif\n\t" \
"vaddps %%ymm4, %%ymm3, %%ymm4\n\t" \
FMA_I "%%ymm4, %%ymm5, %%ymm14\n\t" \
"vaddps %%ymm1, %%ymm6, %%ymm4\n\t" "vaddps %%ymm0, %%ymm2, %%ymm5\n\t" \
FMA_I "%%ymm5, %%ymm4, %%ymm11\n\t" \
"vaddps %%ymm1, %%ymm7, %%ymm1\n\t" "vaddps %%ymm0, %%ymm3, %%ymm0\n\t" \
"vbroadcastss 4+" #OFF "(%[a]), %%ymm4\n\t" \
"vbroadcastss 96+" #NOFF "(%[a]), %%ymm7\n\t" \
FMA_I "%%ymm0, %%ymm1, %%ymm15\n\t" \
"vbroadcastss 68+" #NOFF "(%[a]), %%ymm2\n\t" \
"vbroadcastss 36+" #OFF "(%[a]), %%ymm5\n\t" \
"vmovaps " #BOFF "+160(%[b]), %%ymm1\n\t" \
"vmovaps " #BOFF "+128(%[b]), %%ymm0\n\t" \
FMA_I "%%ymm0, %%ymm4, %%ymm8\n\t" FMA_I "%%ymm0, %%ymm5, %%ymm12\n\t" \
FMA_I "%%ymm1, %%ymm4, %%ymm9\n\t" FMA_I "%%ymm1, %%ymm5, %%ymm13\n\t" \
"vmovaps " #BOFF "+192(%[b]), %%ymm0\n\t" \
"vbroadcastss 100+" #NOFF "(%[a]), %%ymm3\n\t" \
FMA_I "%%ymm0, %%ymm4, %%ymm10\n\t" FMA_I "%%ymm0, %%ymm5, %%ymm14\n\t" \
"vmovaps " #BOFF "+224(%[b]), %%ymm1\n\t" \
FMA_I "%%ymm1, %%ymm4, %%ymm11\n\t" FMA_I "%%ymm1, %%ymm5, %%ymm15\n\t" \
"vbroadcastss 64+" #NOFF "(%[a]), %%ymm6\n\t" \
TAIL

#define SP512_4GRPR_BLOCK \
SP512_GRPR( -192, 0, 8, "") \
SP512_GRPR(  320, 8, 16, "") \
SP512_GRPR(  832, 16, 24, "") \
SP512_GRPR( 1344, 24, 128, "decq %[gc]\n\t" "leaq 2048(%[b]), %[b]\n\t" "leaq 128(%[a]), %[a]\n\t")

#define NEXT_XI "vbroadcastss 8(%[x]), %%ymm0\n\t" "vbroadcastss 12(%[x]), %%ymm1\n\t"
#define SP512_V6_CORE(PF_CD, NEXT) \
"vbroadcastss 0(%[x]), %%ymm0\n\t" "vbroadcastss 4(%[x]), %%ymm1\n\t" \
"vbroadcastss 64(%[a]), %%ymm6\n\t" "vbroadcastss 68(%[a]), %%ymm2\n\t" \
"vbroadcastss 96(%[a]), %%ymm7\n\t" "vbroadcastss 100(%[a]), %%ymm3\n\t" \
".p2align 5\n\t" "1:\n\t" \
"vmovaps 0(%[ne]), %%ymm4\n\t" "vmovaps 32(%[ne]), %%ymm5\n\t" \
"movq $8, %[gc]\n\t" \
PF_CD \
INIT8_512 \
"jmp 2f\n\t.p2align 5\n\t.nops 28\n\t2:\n\t" \
SP512_4GRPR_BLOCK \
"jnz 2b\n\t" \
NEXT \
"addq $8, %[x]\n\t" \
"subq $16384, %[b]\n\t"

#define PF5_W1 "prefetcht0 0(%[c])\n\t" "prefetcht0 64(%[c])\n\t" "prefetcht0 128(%[c])\n\t" "prefetcht0 192(%[c])\n\t"
#define PF5_T0 "prefetchw 0(%[c])\n\t" "prefetchw 64(%[c])\n\t" "prefetchw 128(%[c])\n\t" "prefetchw 192(%[c])\n\t"
#define PF5_W12 PF5_T0 "prefetcht0 0(%[d])\n\t" "prefetcht0 64(%[d])\n\t" "prefetcht0 128(%[d])\n\t" "prefetcht0 192(%[d])\n\t"

#define DEF_P512_1(NAME, PF_CD, EPI) \
static __attribute__((noinline, hot, aligned(64))) void NAME(const float *B, const float *ne, float *C, const float *next, int ldb, const float *a, const float *x, unsigned long ic) { \
    unsigned long gc = 0; \
    const float *b = B + 80; \
    float *c = C; \
    const float *pf = next ? next : B; \
    unsigned long pfstep = next ? (unsigned long)ldb * 4 : 0; \
    __asm__ __volatile__( \
    SP512_V6_CORE(PF_CD, NEXT_XI) \
    EPI \
    "addq $256, %[c]\n\t" \
    "decq %[ic]\n\t" "jnz 1b\n\t" \
    : [ic]"+&r"(ic), [b]"+&r"(b), [x]"+&r"(x), [c]"+&r"(c), [a]"+&r"(a), [pf]"+&r"(pf), [gc]"+&r"(gc) \
    : [ne]"r"(ne), [pfstep]"r"(pfstep) \
    : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7", \
    "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"); \
}

#define DEF_P512_2(NAME, PF_CD, EPI, AL) \
static __attribute__((noinline, hot, aligned(AL))) void NAME(const float *B, const float *ne, float *C, float *D, const float *next, int ldb) { \
    unsigned long ic = 64, gc = 0; \
    const float *x = xi, *a = A_str2, *b = B + 80; \
    float *c = C, *d = D; \
    const float *pf = next ? next : B; \
    unsigned long pfstep = next ? (unsigned long)ldb * 4 : 0; \
    __asm__ __volatile__( \
    SP512_V6_CORE(PF_CD, "") \
    EPI "vbroadcastss 0(%[x]), %%ymm0\n\t" "vbroadcastss 4(%[x]), %%ymm1\n\t" \
    "addq $256, %[c]\n\t" "addq $256, %[d]\n\t" \
    "decq %[ic]\n\t" "jnz 1b\n\t" \
    : [ic]"+&r"(ic), [b]"+&r"(b), [x]"+&r"(x), [c]"+&r"(c), [a]"+&r"(a), [d]"+&r"(d), [pf]"+&r"(pf), [gc]"+&r"(gc) \
    : [ne]"r"(ne), [pfstep]"r"(pfstep) \
    : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7", \
    "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"); \
}

#define E5_ST1(R, O) "vmovaps %%ymm" #R ", " #O "(%[c])\n\t"
#define E5_STD(R, O) "vmovaps %%ymm" #R ", " #O "(%[d])\n\t"
#define E5_ADDC(R, O) "vaddps " #O "(%[c]), %%ymm" #R ", %%ymm" #R "\n\t"
#define E5_ADDD(R, O) "vaddps " #O "(%[d]), %%ymm" #R ", %%ymm" #R "\n\t"
#define EPI5_ALL(E) E(8, 0) E(9, 32) E(12, 128) E(13, 160) E(10, 64) E(11, 96) E(14, 192) E(15, 224)
#define EPI5_ADD1 EPI5_ALL(E5_ADDC) EPI5_ALL(E5_ST1)

/* c = C11 (P1), d = C21 (P7). C22 still contains P5. */
#define U3_PAIR(R,O,S,P) \
"vmovaps " #O "+68352(%[d]), %%ymm4\n\t" "vmovaps " #P "+68352(%[d]), %%ymm5\n\t" \
"vaddps %%ymm4, %%ymm" #R ", %%ymm0\n\t" "vaddps %%ymm5, %%ymm" #S ", %%ymm1\n\t" \
E5_ADDD(R,O) E5_ADDD(S,P) \
"vmovaps %%ymm0, " #O "+68352(%[c])\n\t" "vmovaps %%ymm1, " #P "+68352(%[c])\n\t" \
E5_STD(R,O) E5_STD(S,P) \
"vaddps %%ymm4, %%ymm" #R ", %%ymm" #R "\n\t" "vaddps %%ymm5, %%ymm" #S ", %%ymm" #S "\n\t" \
"vmovaps %%ymm" #R ", " #O "+68352(%[d])\n\t" "vmovaps %%ymm" #S ", " #P "+68352(%[d])\n\t"
#define EPI_U3 EPI5_ALL(E5_ADDC) U3_PAIR(8,0,9,32) U3_PAIR(12,128,13,160) U3_PAIR(10,64,11,96) U3_PAIR(14,192,15,224)
#define PF_U3 PF5_W12 \
"prefetcht0 68352(%[d])\n\t" "prefetcht0 68416(%[d])\n\t" "prefetcht0 68480(%[d])\n\t" "prefetcht0 68544(%[d])\n\t" \
"prefetchw 68352(%[c])\n\t" "prefetchw 68416(%[c])\n\t" "prefetchw 68480(%[c])\n\t" "prefetchw 68544(%[c])\n\t"
DEF_P512_2(p128_u3, PF_U3, EPI_U3, 64)
DEF_P512_1(p128_store, PF5_W1, EPI5_ALL(E5_ST1))
DEF_P512_1(p128_add, PF5_T0, EPI5_ADD1)
#undef FMA_I
#undef INIT8_512

/* Each SA quadrant is already in the leaf's 2-row x 128 layout.
 * The guard also covers the last group's speculative next-row loads. */
#define SAQ (H * H + 272)
_Static_assert(SAQ % 16 == 0, "A quadrant alignment");
_Static_assert(3*SAQ + H*H + 32 <= PBUF, "packed panel guard");
_Static_assert(sizeof POOL <= sizeof POOL4M._hp, "hugepage storage");
static inline void sa_finish(float *dst, V a, V b) {
    V t = _mm256_add_ps(a,b);
    __m128 l = _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t,1));
    _mm_storel_pi((__m64 *)dst, _mm_add_ps(_mm_shuffle_ps(l,l,0x88),_mm_shuffle_ps(l,l,0xdd)));
}
static inline void sa_twins(float *dst, float *other, V p, V q) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(p), _mm256_extractf128_ps(p,1));
    __m128 b = _mm_add_ps(_mm256_castps256_ps128(q), _mm256_extractf128_ps(q,1));
    __m128 sums = _mm_add_ps(_mm_shuffle_ps(a,b,0x88),_mm_shuffle_ps(a,b,0xdd));
    _mm_storel_pi((__m64 *)dst,sums);
    _mm_storeh_pi((__m64 *)other,sums);
}
static inline V sa_dot(V a, V b, V c) {
    return _mm256_fmadd_ps(_mm256_shuffle_ps(a,b,0x88),_mm256_shuffle_ps(a,b,0xdd),c);
}
static __attribute__((noinline,hot,aligned(64),optimize("O3"))) void sa_s312(
        float *restrict a, float *restrict b, const float *restrict c) {
    for (int r = 0; r < H; r += 2) {
        V z = _mm256_setzero_ps(), p=z, q=z, t=z, d=z;
        _Pragma("GCC unroll 2")
        for (int i = r*H; i < (r+2)*H; i += 32) {
                V x = _mm256_load_ps(c+i+16), y = _mm256_load_ps(c+i+24);
                V u = _mm256_load_ps(b+i+16), v = _mm256_load_ps(b+i+24);
                __asm__("" : "+x"(x), "+x"(y), "+x"(u), "+x"(v));
                t = sa_dot(x,y,t);
                V f = _mm256_add_ps(u,x), g = _mm256_add_ps(v,y);
                V a0 = _mm256_load_ps(a+i+16), a1 = _mm256_load_ps(a+i+24);
                V m = _mm256_sub_ps(a0,u), n = _mm256_sub_ps(a1,v);
                _mm256_store_ps(b+i+16,m); _mm256_store_ps(b+i+24,n);
                _mm256_store_ps(a+i+16,f); _mm256_store_ps(a+i+24,g);
                p = sa_dot(m,n,p);
                V s0 = _mm256_sub_ps(f,a0), s1 = _mm256_sub_ps(g,a1);
                _mm256_store_ps(A_str2+i+16,s0);
                _mm256_store_ps(A_str2+i+24,s1);
                q = sa_dot(f,g,q);
                d = sa_dot(s0,s1,d);
                _Pragma("GCC unroll 2")
                for (int h = i; h < i+16; h += 8) {
                    V w = _mm256_load_ps(b+h), x0 = _mm256_load_ps(a+h);
                    V s1 = _mm256_add_ps(w,_mm256_load_ps(c+h));
                    _mm256_store_ps(b+h,_mm256_sub_ps(x0,w));
                    _mm256_store_ps(a+h,s1);
                    _mm256_store_ps(A_str2+h,_mm256_sub_ps(s1,x0));
                }
        }
        sa_twins(POOL.x7+r,POOL.x3+r,p,q);
        sa_twins(xi+r,POOL.x4+r,d,t);
    }
}
static __attribute__((noinline,hot,aligned(64),optimize("O3"))) void sa_tail(const float *restrict a12) {
    for (int r=0; r<H; r+=2) {
        V z=_mm256_setzero_ps(), p[2]={z,z}, q[2]={z,z};
        for (int j=r*H;j<(r+2)*H;j+=64) {
            _Pragma("GCC unroll 2")
            for(int k=0; k<2; ++k) {
                int i=j+32*k;
                V u=_mm256_load_ps(a12+i+16),v=_mm256_load_ps(a12+i+24);
                V f=u-_mm256_load_ps(A_str2+i+16),g=v-_mm256_load_ps(A_str2+i+24);
                _mm256_store_ps(A_str2+i+16,f); _mm256_store_ps(A_str2+i+24,g);
                p[k]=sa_dot(u,v,p[k]); q[k]=sa_dot(f,g,q[k]);
                for(int h=i; h<i+16; h+=8)
                    _mm256_store_ps(A_str2+h,_mm256_load_ps(a12+h)-_mm256_load_ps(A_str2+h));
            }
        }
        sa_twins(POOL.x2+r,xi+r,p[0]+p[1],q[0]+q[1]);
    }
}

static __attribute__((noinline, noclone, hot, aligned(64), optimize("O2"))) void wino256(
    float *A, const float *B, int lb, float *C,
    const float *next_b, int next_lb, const float *neg, int k) {
    float *a11 = A, *a12 = A + SAQ;
    const float *x1 = POOL.p1_corr + k*(H+16);
    float *a21 = A + 2*SAQ, *a22 = a21 + SAQ;
    const float *b11 = B, *b12 = B + H, *b21 = B + H * lb;
    float *c11 = C, *c12 = C + RT, *c21 = C + DN, *c22 = c21 + RT;

    for (int j = H - 32; j >= 0; j -= 32) {
        float *py = Y[j / 32], *pny = ny[j / 32];
        if (neg) first_copy_sub(c11+CP(j/32), b11+j, lb, a11, py, pny, NULL, NULL, neg+j);
        else first_copy(c11+CP(j/32), b11+j, lb, a11, py, pny, NULL, NULL);
        p128_store(py, pny, c11+CP(j/32) + 2*32, j ? b11 + j - 32 : b12 + H - 32, lb, a11+2*H, x1+2, 63);
    }

    sa_s312(a11, a21, a22);
    for (int j = H - 32; j >= 0; j -= 32) {
        if (neg) prep_b_t31_sub(b12+j, lb, POOL.saved22[j/32], Y[j/32], ny[j/32], neg+H+j);
        else prep_b_t31_save(b12 + j, lb, POOL.saved22[j/32], Y[j / 32], ny[j / 32]);
        p128_store(Bp, ne_buf, c21+CP(j/32), j > 0 ? b12 + j - 32 : Y[0], j > 0 ? lb : 32, a21, POOL.x7, 64);
    }
    for (int j = 0; j < H; j += 32) {
        p128_store(Y[j/32], ny[j/32], c22+CP(j/32), POOL.saved22[j/32], 32, a11, POOL.x3, 63);
        tail_p5_t2(c22+CP(j/32)+126*32, POOL.saved22[j/32], Y[j/32], ny[j/32], a11+126*H);
    }
    for (int j = H-32; j>=0; j-=32) {
        p128_u3(Y[j/32], ny[j/32], c11+CP(j/32), c21+CP(j/32),
                j ? Y[j/32-1] : a12, 32);
    }
    sa_tail(a12);
    for (int j = 0; j<H; j+=32) {
        float *panel = POOL.saved22[j/32];
        p128_add(panel, panel+H*32, c12+CP(j/32),
                 j<96 ? POOL.saved22[j/32+1] : b21, j<96 ? 32 : lb, A_str2, xi, 64);
    }
    for (int j = 0; j<H; j+=32) {
        if (neg) first_dual_sub(c11+CP(j/32), b21+j, lb, a12, Y[j/32], ny[j/32], neg+H*528+j);
        else first_dual(c11+CP(j/32), b21+j, lb, a12, Y[j/32], ny[j/32]);
        p128_add(Bp, ne_buf, c11+CP(j/32) + 2*32, j + 32 < H ? b21 + j + 32 : Y[3], j + 32 < H ? lb : 32, a12+2*H, POOL.x2+2, 63);
    }
    for (int j = H - 32; j >= 0; j -= 32) {
        p128_add(Y[j / 32], ny[j / 32], c21+CP(j/32), j > 0 ? Y[j / 32 - 1] : next_b, j > 0 ? 32 : next_lb, a22, POOL.x4, 64);
    }
}

/* The odd row shares a cache line with its even predecessor. */
static inline int sa_base(int i,int h) {
    return ((i>>7)*2+(h>>7))*SAQ+(i&126)*H+(i&1)*8+((h&64)?0:16);
}
static inline __attribute__((always_inline)) void put_sa(float (*S)[PBUF],int o,V a,V b,V c,V d) {
    V u=c+d, v=u-a;
    _mm256_store_ps(S[0]+o,u);
    _mm256_store_ps(S[1]+o,v);
    _mm256_store_ps(S[2]+o,a-c);
    _mm256_store_ps(S[3]+o,b-v);
    _mm256_store_ps(S[4]+o,d);
    _mm256_store_ps(S[5]+o,a);
    _mm256_store_ps(S[6]+o,b);
}

#define CMB_PFC_1Q(HINT) \
    _mm_prefetch((const char *)(c0 + 2 * sc), (HINT)); \
    _mm_prefetch((const char *)(c0 + 2 * sc + 256), (HINT)); \
    _mm_prefetch((const char *)(c0 + q_c + 2 * sc + 16), (HINT)); \
    _mm_prefetch((const char *)(c0 + q_c + 2 * sc + 272), (HINT)); \
    _mm_prefetch((const char *)(c0 + 2 * sc + 16), (HINT)); \
    _mm_prefetch((const char *)(c0 + 2 * sc + 272), (HINT)); \
    _mm_prefetch((const char *)(c0 + q_c + 2 * sc), (HINT)); \
    _mm_prefetch((const char *)(c0 + q_c + 2 * sc + 256), (HINT))
#define CMB_WR1(p, v)     _mm256_storeu_ps((p), (v))
#define CMB_WR1_ADD(p, v) _mm256_storeu_ps((p), _mm256_add_ps(_mm256_loadu_ps(p), (v)))
#define CMB_WR1_SUB(p, v) _mm256_storeu_ps((p), _mm256_sub_ps(_mm256_loadu_ps(p), (v)))
#define DEF_CMB512(NAME, PFC_CODE, WR_OP) \
static __attribute__((noinline, aligned(64), optimize("O3"))) void NAME(float * restrict C, int ldc) { \
    float * restrict Cr = C; \
    const float * restrict P1 = POOL.SA[4], * restrict P2 = POOL.SA[5], * restrict P3 = POOL.SA[2]; \
    const float * restrict P4 = POOL.SA[3], * restrict P5 = POOL.TB[1],  * restrict P6 = POOL.SA[0], * restrict P7 = POOL.SA[1]; \
    const ptrdiff_t sc = ldc, q_c = (ptrdiff_t)256 * sc; \
    for (int i = 0; i < 256; i++) { \
        int base = CIDX(i,0); \
        const int pfc = (i + 2 < 256); \
        int nb = CIDX(i + 1,0); \
        const int pfn = (i + 1 < 256); \
        for (int j = 0; j < 256; j += 32) { \
            if (pfn) { \
                int pf0 = nb + CP(j/32); \
                _mm_prefetch((const char *)(P1 + pf0), _MM_HINT_T1); \
                _mm_prefetch((const char *)(P2 + pf0), _MM_HINT_T2); \
                _mm_prefetch((const char *)(P3 + pf0), _MM_HINT_T1); \
                _mm_prefetch((const char *)(P4 + pf0), _MM_HINT_T0); \
                _mm_prefetch((const char *)(P5 + pf0), _MM_HINT_T2); \
                _mm_prefetch((const char *)(P6 + pf0), _MM_HINT_T2); \
                _mm_prefetch((const char *)(P7 + pf0), _MM_HINT_T1); \
            } \
            int t0 = base + CP(j/32); \
            float *c0 = Cr + (size_t)i * sc + j; \
            if (pfc) { PFC_CODE; } \
            for (int k = 0; k <= 8; k += 8) { \
                int t = t0 + k, t2 = t0 + 16 + k; \
                float *c = c0 + k, *d2 = c0 + 16 + k + q_c; \
                float *c2 = c0 + 16 + k, *d1 = c0 + k + q_c; \
                V p1 = _mm256_load_ps(P1 + t), u2 = _mm256_add_ps(p1, _mm256_load_ps(P6 + t)), p5 = _mm256_load_ps(P5 + t); \
                WR_OP(c,       _mm256_add_ps(p1, _mm256_load_ps(P2 + t))); \
                WR_OP(c + 256, _mm256_add_ps(_mm256_add_ps(u2, p5), _mm256_load_ps(P3 + t))); \
                V r1 = _mm256_load_ps(P1 + t2), x2 = _mm256_add_ps(r1, _mm256_load_ps(P6 + t2)), r5 = _mm256_load_ps(P5 + t2); \
                V u3b = _mm256_add_ps(x2, _mm256_load_ps(P7 + t2)); \
                WR_OP(d2,       _mm256_sub_ps(u3b, _mm256_load_ps(P4 + t2))); \
                WR_OP(d2 + 256, _mm256_add_ps(u3b, r5)); \
                WR_OP(c2,       _mm256_add_ps(r1, _mm256_load_ps(P2 + t2))); \
                WR_OP(c2 + 256, _mm256_add_ps(_mm256_add_ps(x2, r5), _mm256_load_ps(P3 + t2))); \
                V u3a = _mm256_add_ps(u2, _mm256_load_ps(P7 + t)); \
                WR_OP(d1,       _mm256_sub_ps(u3a, _mm256_load_ps(P4 + t))); \
                WR_OP(d1 + 256, _mm256_add_ps(u3a, p5)); \
            } \
        } \
    } \
}
DEF_CMB512(cmb512_sub1,    CMB_PFC_1Q(_MM_HINT_T0), CMB_WR1_SUB)
DEF_CMB512(cmb512_add1,    CMB_PFC_1Q(_MM_HINT_T0), CMB_WR1_ADD)
DEF_CMB512(cmb512_store,   CMB_PFC_1Q(_MM_HINT_T0), CMB_WR1)

static __attribute__((noinline, aligned(64), optimize("O3"))) void cmb512_u3(float * restrict C, int ldc) {
    const float * restrict P1 = POOL.SA[4], * restrict P2 = POOL.SA[5], * restrict P3 = POOL.SA[2];
    const float * restrict P4 = POOL.SA[3], * restrict P5 = POOL.TB[1],  * restrict P6 = POOL.SA[0], * restrict P7 = POOL.SA[1];
    const ptrdiff_t sc = ldc, q_c = (ptrdiff_t)256 * sc, q512 = (ptrdiff_t)512 * sc;
    float * restrict C12 = C + 512, * restrict C21 = C + q512, * restrict C22 = C + q512 + 512;
#define U3_UPD(OFF, V6) do { \
    ptrdiff_t _p = (OFF); \
    V _p1 = _mm256_loadu_ps(C + _p), _p7 = _mm256_loadu_ps(C21 + _p), _p5 = _mm256_loadu_ps(C22 + _p); \
    V _u2 = _mm256_add_ps(_p1, (V6)), _u3 = _mm256_add_ps(_u2, _p7); \
    _mm256_storeu_ps(C12 + _p, _mm256_add_ps(_u2, _p5)); \
    _mm256_storeu_ps(C21 + _p, _u3); \
    _mm256_storeu_ps(C22 + _p, _mm256_add_ps(_u3, _p5)); \
} while (0)
    for (int i = 255; i >= 0; --i) {
        {
            int base = CIDX(i,0);
            const int pfc = (i >= 2);
            ptrdiff_t row = (ptrdiff_t)i * sc;
            for (int j = 0; j < 256; j += 32) {
                _mm_prefetch((const char *)(P4 + base + CP(j/32)), _MM_HINT_T0);
                _mm_prefetch((const char *)(P7 + base + CP(j/32)), _MM_HINT_T1);
                if (pfc) {
                    ptrdiff_t cp = row - 2 * sc + j;
                    _mm_prefetch((const char *)(C + cp), _MM_HINT_T0);
                    _mm_prefetch((const char *)(C + cp + 16), _MM_HINT_T1);
                    _mm_prefetch((const char *)(C + cp + 512), _MM_HINT_T0);
                    _mm_prefetch((const char *)(C + cp + 528), _MM_HINT_T1);
                    __builtin_prefetch(C12 + cp, 1, 3);
                    __builtin_prefetch(C12 + cp + 16, 1, 3);
                    __builtin_prefetch(C12 + cp + 256, 1, 3);
                    __builtin_prefetch(C12 + cp + 272, 1, 3);
                    __builtin_prefetch(C21 + cp, 1, 3);
                    __builtin_prefetch(C21 + cp + 16, 1, 3);
                    __builtin_prefetch(C21 + cp + 256, 1, 3);
                    __builtin_prefetch(C21 + cp + 272, 1, 3);
                    __builtin_prefetch(C22 + cp, 1, 3);
                    __builtin_prefetch(C22 + cp + 16, 1, 3);
                    __builtin_prefetch(C22 + cp + 256, 1, 3);
                    __builtin_prefetch(C22 + cp + 272, 1, 3);
                }
                int t0 = base + CP(j/32);
                ptrdiff_t ro = row + j;
                for (int k = 0; k <= 8; k += 8) {
                    int t = t0 + k, t2 = t0 + 16 + k;
                    ptrdiff_t o = ro + k, o2 = ro + 16 + k;
                    V p1 = _mm256_load_ps(P1 + t);
                    V u2 = _mm256_add_ps(p1, _mm256_load_ps(P6 + t));
                    V p5 = _mm256_load_ps(P5 + t);
                    U3_UPD(o,       _mm256_add_ps(p1, _mm256_load_ps(P2 + t)));
                    U3_UPD(o + 256, _mm256_add_ps(_mm256_add_ps(u2, p5), _mm256_load_ps(P3 + t)));
                    V r1 = _mm256_load_ps(P1 + t2);
                    V x2 = _mm256_add_ps(r1, _mm256_load_ps(P6 + t2));
                    V r5 = _mm256_load_ps(P5 + t2);
                    U3_UPD(o2,       _mm256_add_ps(r1, _mm256_load_ps(P2 + t2)));
                    U3_UPD(o2 + 256, _mm256_add_ps(_mm256_add_ps(x2, r5), _mm256_load_ps(P3 + t2)));
                }
            }
        }
        {
            int base = CIDX(i,0);
            const int pfc = (i >= 2);
            int nb = CIDX(i - 1,0);
            ptrdiff_t row = (ptrdiff_t)i * sc + q_c;
            for (int j = 0; j < 256; j += 32) {
                if (i) {
                    int pf0 = nb + CP(j/32);
                    _mm_prefetch((const char *)(P1 + pf0), _MM_HINT_T2);
                    _mm_prefetch((const char *)(P2 + pf0), _MM_HINT_T1);
                    _mm_prefetch((const char *)(P3 + pf0), _MM_HINT_T1);
                    _mm_prefetch((const char *)(P5 + pf0), _MM_HINT_T1);
                    _mm_prefetch((const char *)(P6 + pf0), _MM_HINT_T1);
                }
                if (pfc) {
                    ptrdiff_t cp = row - 2 * sc + j;
                    _mm_prefetch((const char *)(C + cp), _MM_HINT_T0);
                    _mm_prefetch((const char *)(C + cp + 16), _MM_HINT_T0);
                    _mm_prefetch((const char *)(C + cp + 512), _MM_HINT_T0);
                    _mm_prefetch((const char *)(C + cp + 528), _MM_HINT_T0);
                    __builtin_prefetch(C12 + cp, 1, 3);
                    __builtin_prefetch(C12 + cp + 16, 1, 3);
                    __builtin_prefetch(C12 + cp + 256, 1, 3);
                    __builtin_prefetch(C12 + cp + 272, 1, 3);
                    __builtin_prefetch(C21 + cp, 1, 3);
                    __builtin_prefetch(C21 + cp + 16, 1, 3);
                    __builtin_prefetch(C21 + cp + 256, 1, 3);
                    __builtin_prefetch(C21 + cp + 272, 1, 3);
                    __builtin_prefetch(C22 + cp, 1, 3);
                    __builtin_prefetch(C22 + cp + 16, 1, 3);
                    __builtin_prefetch(C22 + cp + 256, 1, 3);
                    __builtin_prefetch(C22 + cp + 272, 1, 3);
                }
                int t0 = base + CP(j/32);
                ptrdiff_t ro = row + j;
                for (int k = 0; k <= 8; k += 8) {
                    int t = t0 + k, t2 = t0 + 16 + k;
                    ptrdiff_t o = ro + k, o2 = ro + 16 + k;
                    V p1 = _mm256_load_ps(P1 + t);
                    V u2 = _mm256_add_ps(p1, _mm256_load_ps(P6 + t));
                    V p5 = _mm256_load_ps(P5 + t);
                    V u3a = _mm256_add_ps(u2, _mm256_load_ps(P7 + t));
                    U3_UPD(o,       _mm256_sub_ps(u3a, _mm256_load_ps(P4 + t)));
                    U3_UPD(o + 256, _mm256_add_ps(u3a, p5));
                    V r1 = _mm256_load_ps(P1 + t2);
                    V x2 = _mm256_add_ps(r1, _mm256_load_ps(P6 + t2));
                    V r5 = _mm256_load_ps(P5 + t2);
                    V u3b = _mm256_add_ps(x2, _mm256_load_ps(P7 + t2));
                    U3_UPD(o2,       _mm256_sub_ps(u3b, _mm256_load_ps(P4 + t2)));
                    U3_UPD(o2 + 256, _mm256_add_ps(u3b, r5));
                }
            }
        }
    }
#undef U3_UPD
}

static __attribute__((noinline, noclone, hot, aligned(64))) void outer512(const float *B, int ldb, float *C, int ldc, int cmb_mode, const float *raw) {
    const float *b22 = B + (size_t)ldb * 256 + PAIR_GAP, *b21 = b22 + 256;
    const float *b12 = B + 256;
    wino256(POOL.SA[0], b12,        ldb, POOL.TB[1],  POOL.TB[0] + 96, 272, NULL, 0);
    const float *t3 = raw ? B : POOL.TB[0];
    const float *r11 = raw ? raw : B;
    int lt = raw ? ldb : 272, lr = raw ? 1024 : ldb;
    wino256(POOL.SA[1], POOL.TB[0], 272, POOL.SA[0], t3 + 96,    lt, NULL, 1);
    wino256(POOL.SA[2], t3,          lt, POOL.SA[1], b22 + 96,   ldb, raw ? NULL : B, 2);
    wino256(POOL.SA[3], b22,        ldb, POOL.SA[2], POOL.TB[0] + 96, 272, NULL, 3);
    wino256(POOL.SA[4], POOL.TB[0], 272, POOL.SA[3], r11 + 96,    lr, b21, 4);
    wino256(POOL.SA[5], r11,         lr, POOL.SA[4], b21 + 96,   ldb, NULL, 5);
    wino256(POOL.SA[6], b21,        ldb, POOL.SA[5], POOL.SA[4], 32, NULL, 6);

    if (cmb_mode == 1) { cmb512_sub1(C, ldc); return; }
    if (cmb_mode == 2) { cmb512_add1(C, ldc); return; }
    if (cmb_mode == 3) { cmb512_u3(C, ldc); return; }
    cmb512_store(C, ldc);
}

/* The top level needs one A temporary. The B panels live in POOL. */
#define Q1024 (512 * LDT + 144)
static union { float f[Q1024]; char _hp[2097152]; } TOP1024 __attribute__((aligned(2097152)));
static int hp_top1024;

/* The B-side d12 slot carries middle T1 through outer differences. */
static inline void store_t2(V t1, V z22, float *s1, int off) {
    _mm256_store_ps(s1 + off, _mm256_sub_ps(z22, t1));
}

/* Pack paired columns of A11 while summing adjacent products in even lanes.
 * op 0 copies u, 1 adds v, 2 subtracts v, 3 subtracts u from v. */
static __attribute__((noinline,noclone,hot,optimize("O3"))) void sa_head(
        float (*S)[PBUF], int i, const float *u, int su, const float *v, int sv,
        float *dst, int op) {
    V z=_mm256_setzero_ps(), x0=z,x1=z,x2=z,x3=z,x4=z,x5=z,x6=z;
    int off=sa_base(i,0);
    _Pragma("GCC unroll 1")
    for (int j=0; j<64; j+=8) {
#define HEAD_IN(R,C) do { \
    V w = _mm256_loadu_ps(u+(R)*su+(C)+j); \
    if (op) { \
        V y = _mm256_loadu_ps(v+(R)*sv+(C)+j); \
        if (op==1) w+=y; else if (op==2) w-=y; else w=y-w; \
    } \
    if (dst) _mm256_store_ps(dst+(R)*LDT+(C)+j,w); \
    val=w; \
} while(0)
        V val;
        HEAD_IN(0,0); V a=val;
        HEAD_IN(0,256); V b=val;
        HEAD_IN(256,0); V c=val;
        HEAD_IN(256,256); V d=val;
#undef HEAD_IN
        V s=c+d, t=s-a;
#define HEAD_OUT(K,W) do { \
    V w=(W); _mm256_store_ps(S[K]+off+4*j,w); \
    x##K=_mm256_fmadd_ps(w,_mm256_movehdup_ps(w),x##K); \
} while(0)
        HEAD_OUT(0,s); HEAD_OUT(1,t); HEAD_OUT(2,a-c); HEAD_OUT(3,b-t);
        HEAD_OUT(4,d); HEAD_OUT(5,a); HEAD_OUT(6,b);
#undef HEAD_OUT
    }
#define HEAD_SUM(K) do { \
    __m128 l=_mm256_castps256_ps128(x##K)+_mm256_extractf128_ps(x##K,1); \
    _mm_store_ss(POOL.p1_corr+(H+16)*K+i,_mm_add_ss(l,_mm_movehl_ps(l,l))); \
} while(0)
    HEAD_SUM(0); HEAD_SUM(1); HEAD_SUM(2); HEAD_SUM(3);
    HEAD_SUM(4); HEAD_SUM(5); HEAD_SUM(6);
#undef HEAD_SUM
}

static __attribute__((always_inline)) inline void fuse_pair_s4_impl(
    float * restrict dst, const float * restrict u, const float * restrict v, int ld,
    float (* restrict S)[PBUF], int op_sub, int bside, int write_d21) {
    const ptrdiff_t s = ld, q = (ptrdiff_t)256 * s;
    for (int i = 0; i < 256; i++) {
        const float *u11 = u + (size_t)i * s, *u12 = u11 + 256, *u21 = u11 + q, *u22 = u21 + 256;
        const float *v11 = v + (size_t)i * s, *v12 = v11 + 256, *v21 = v11 + q, *v22 = v21 + 256;
        float *d11 = dst + i * LDT, *d12 = d11 + 256, *d21 = d11 + 256 * LDT + (bside ? PAIR_GAP+256 : 0);
        float *d22 = d11 + 256 * LDT + (bside ? PAIR_GAP : 256);
        float *s1 = S[0] + i * PAD_STRIDE;
        const int pfr = (i + 1 < 256);
        int head = !bside && i>=2 && i<H;
        if (head) sa_head(S,i,u11,ld,v11,ld,op_sub ? NULL : d11,op_sub ? 2 : 1);
        for (int j = head ? 64 : 0; j < 256; j += 16) {
            if (pfr) {
                _mm_prefetch((const char *)(u11 + s + j), _MM_HINT_T0);
                _mm_prefetch((const char *)(u12 + s + j), _MM_HINT_T0);
                _mm_prefetch((const char *)(u21 + s + j), _MM_HINT_T0);
                _mm_prefetch((const char *)(u22 + s + j), _MM_HINT_T1);
                _mm_prefetch((const char *)(v11 + s + j), _MM_HINT_T0);
                _mm_prefetch((const char *)(v12 + s + j), _MM_HINT_T0);
                _mm_prefetch((const char *)(v21 + s + j), _MM_HINT_T0);
                _mm_prefetch((const char *)(v22 + s + j), _MM_HINT_T0);
            }
            for (int o = 0; o <= 8; o += 8) {
                int jo = j + o;
                V a11 = _mm256_loadu_ps(u11 + jo), b11 = _mm256_loadu_ps(v11 + jo);
                V a12 = _mm256_loadu_ps(u12 + jo), b12 = _mm256_loadu_ps(v12 + jo);
                V a21 = _mm256_loadu_ps(u21 + jo), b21 = _mm256_loadu_ps(v21 + jo);
                V a22 = _mm256_loadu_ps(u22 + jo), b22 = _mm256_loadu_ps(v22 + jo);
                V z11 = op_sub ? _mm256_sub_ps(a11, b11) : _mm256_add_ps(a11, b11);
                V z12 = op_sub ? _mm256_sub_ps(a12, b12) : _mm256_add_ps(a12, b12);
                V z21 = op_sub ? _mm256_sub_ps(a21, b21) : _mm256_add_ps(a21, b21);
                V z22 = op_sub ? _mm256_sub_ps(a22, b22) : _mm256_add_ps(a22, b22);
                __asm__("" : "+x"(z11), "+x"(z12), "+x"(z21), "+x"(z22));
                if (bside) z12 -= z11;
                if (bside || !op_sub) {
                    _mm256_store_ps(d11 + jo, z11);
                    _mm256_store_ps(d12 + jo, z12);
                    if (write_d21) _mm256_store_ps(d21 + jo, z21);
                    _mm256_store_ps(d22 + jo, z22);
                }
                if (bside) store_t2(z12, z22, s1, jo);
                else put_sa(S, sa_base(i, jo) + 4*(jo & 63), z11, z12, z21, z22);
            }
        }
    }
}

#define DEF_FUSE_PAIR(NAME, OP_SUB, BSIDE, WD21) \
static __attribute__((noinline, aligned(64), optimize("O2"))) void NAME( \
    float * restrict dst, const float * restrict u, const float * restrict v, int ld, \
    float (* restrict S)[PBUF]) { \
    fuse_pair_s4_impl(dst, u, v, ld, S, OP_SUB, BSIDE, WD21); \
}
DEF_FUSE_PAIR(fuse_pair_00, 0, 0, 1)
DEF_FUSE_PAIR(fuse_pair_11, 1, 1, 1)
DEF_FUSE_PAIR(fuse_pair_10, 1, 0, 0)

static __attribute__((always_inline)) inline void fuse_inpl_s4_impl(
    float * restrict dst, const float * restrict u, int ld,
    float (* restrict S)[PBUF], int u_minus_d, int bside, int write_d12, int write_d21) {
    const ptrdiff_t s = ld, q = (ptrdiff_t)256 * s;
    for (int i = 0; i < 256; i++) {
        const float *u11 = u + (size_t)i * s, *u12 = u11 + 256, *u21 = u11 + q, *u22 = u21 + 256;
        float *d11 = dst + i * LDT, *d12 = d11 + 256, *d21 = d11 + 256 * LDT + (bside ? PAIR_GAP+256 : 0);
        float *d22 = d11 + 256 * LDT + (bside ? PAIR_GAP : 256);
        float *s1 = S[0] + i * PAD_STRIDE;
        const int pfr = (i + 1 < 256);
        int head = !bside && i>=2 && i<H;
        if (head) sa_head(S,i,u11,ld,d11,LDT,u_minus_d ? NULL : d11,u_minus_d ? 2 : 3);
        for (int j = head ? 64 : 0; j < 256; j += 16) {
            if (pfr) {
                _mm_prefetch((const char *)(u11 + s + j), _MM_HINT_T1);
                _mm_prefetch((const char *)(u12 + s + j), _MM_HINT_T0);
                _mm_prefetch((const char *)(u21 + s + j), _MM_HINT_T0);
                _mm_prefetch((const char *)(u22 + s + j), _MM_HINT_T0);
                _mm_prefetch((const char *)(d11 + LDT + j), _MM_HINT_T0);
                _mm_prefetch((const char *)(d12 + LDT + j), _MM_HINT_T0);
                _mm_prefetch((const char *)(d21 + LDT + j), _MM_HINT_T0);
                _mm_prefetch((const char *)(d22 + LDT + j), _MM_HINT_T0);
            }
            for (int o = 0; o <= 8; o += 8) {
                int jo = j + o;
                V a11 = _mm256_loadu_ps(u11 + jo), x11 = _mm256_load_ps(d11 + jo);
                V a12 = _mm256_loadu_ps(u12 + jo), x12 = _mm256_load_ps(d12 + jo);
                V a21 = _mm256_loadu_ps(u21 + jo), x21 = _mm256_load_ps(d21 + jo);
                V a22 = _mm256_loadu_ps(u22 + jo), x22 = _mm256_load_ps(d22 + jo);
                V z11 = u_minus_d ? _mm256_sub_ps(a11, x11) : _mm256_sub_ps(x11, a11);
                if (bside) a12 -= a11;
                V z12 = u_minus_d ? _mm256_sub_ps(a12, x12) : _mm256_sub_ps(x12, a12);
                V z21 = u_minus_d ? _mm256_sub_ps(a21, x21) : _mm256_sub_ps(x21, a21);
                V z22 = u_minus_d ? _mm256_sub_ps(a22, x22) : _mm256_sub_ps(x22, a22);
                __asm__("" : "+x"(z11), "+x"(z12), "+x"(z21), "+x"(z22));
                if (bside || !u_minus_d) {
                    _mm256_store_ps(d11 + jo, z11);
                    if (write_d12) _mm256_store_ps(d12 + jo, z12);
                    if (write_d21) _mm256_store_ps(d21 + jo, z21);
                    _mm256_store_ps(d22 + jo, z22);
                }
                if (bside) store_t2(z12, z22, s1, jo);
                else put_sa(S, sa_base(i, jo) + 4*(jo & 63), z11, z12, z21, z22);
            }
        }
    }
}

#define DEF_FUSE_INPL(NAME, UMD, BSIDE, WD12, WD21) \
static __attribute__((noinline, aligned(64), optimize("O2"))) void NAME( \
    float * restrict dst, const float * restrict u, int ld, \
    float (* restrict S)[PBUF]) { \
    fuse_inpl_s4_impl(dst, u, ld, S, UMD, BSIDE, WD12, WD21); \
}
DEF_FUSE_INPL(fuse_inpl_00, 0, 0, 1, 1)
DEF_FUSE_INPL(fuse_inpl_11, 1, 1, 1, 1)
DEF_FUSE_INPL(fuse_inpl_01, 0, 1, 1, 1)
DEF_FUSE_INPL(fuse_inpl_10, 1, 0, 1, 0)

static __attribute__((noinline, hot, aligned(64), optimize("O2"))) void sums4_a(const float * restrict X, int ld, float (* restrict S)[PBUF]) {
    const ptrdiff_t s = ld, q = (ptrdiff_t)256 * s;
    /* The two A rows share each 64-byte output line. */
    const int nrows = 2;
    for (int ii = 0; ii < 256; ii += nrows) {
        int head = ii>=2 && ii<H;
        if (head) for (int i=ii; i<ii+2; ++i)
            sa_head(S,i,X+i*s,ld,NULL,0,NULL,0);
        for (int jo = head ? 64 : 0; jo < 256; jo += 8) {
            _Pragma("GCC unroll 2")
            for (int i = ii; i < ii + nrows; ++i) {
                const float *x11 = X + (size_t)i * s, *x12 = x11 + 256, *x21 = x11 + q, *x22 = x21 + 256;
                if (i + nrows < 256 && (jo & 8) == 0) {
                    _mm_prefetch((const char *)(x11 + nrows*s + jo), _MM_HINT_T0);
                    _mm_prefetch((const char *)(x12 + nrows*s + jo), _MM_HINT_T0);
                    _mm_prefetch((const char *)(x21 + nrows*s + jo), _MM_HINT_T0);
                    _mm_prefetch((const char *)(x22 + nrows*s + jo), _MM_HINT_T0);
                }
                V a11 = _mm256_loadu_ps(x11 + jo), a12 = _mm256_loadu_ps(x12 + jo);
                V a21 = _mm256_loadu_ps(x21 + jo), a22 = _mm256_loadu_ps(x22 + jo);
                put_sa(S, sa_base(i, jo) + 4*(jo & 63), a11, a12, a21, a22);
            }
        }
    }
}

static __attribute__((noinline,noclone, aligned(64),optimize("O2"))) void fuse_copy_sums4(
    float * restrict dst, const float * restrict u, int ld,
    float (* restrict S)[PBUF], int last) {
    const ptrdiff_t s = ld, q = (ptrdiff_t)256 * s;
    for (int i = 0; i < 256; i++) {
        const float *u11 = u + (size_t)i * s, *u12 = u11 + 256, *u21 = u11 + q, *u22 = u21 + 256;
        float *d11 = dst + i * LDT, *d12 = d11 + 256, *d22 = d11 + 256 * LDT + PAIR_GAP, *d21 = d22 + 256;
        float *s1 = S[0] + i * PAD_STRIDE;
        const int pfr = (i + 1 < 256);
        for (int j = 0; j < 256; j += 16) {
            if (pfr) {
                _mm_prefetch((const char *)(u11 + s + j), _MM_HINT_T0);
                _mm_prefetch((const char *)(u12 + s + j), _MM_HINT_T0);
                _mm_prefetch((const char *)(u21 + s + j), _MM_HINT_T0);
                _mm_prefetch((const char *)(u22 + s + j), _MM_HINT_T0);
            }
            for (int o = 0; o <= 8; o += 8) {
                int jo = j + o;
                V z11 = _mm256_loadu_ps(u11 + jo), z12 = _mm256_loadu_ps(u12 + jo);
                V z21 = _mm256_loadu_ps(u21 + jo), z22 = _mm256_loadu_ps(u22 + jo);
                V t3 = _mm256_sub_ps(z22, z12);
                z12 -= z11;
                _mm256_store_ps(d11 + jo, last ? t3 : z11);
                _mm256_store_ps(d12 + jo, z12);
                _mm256_store_ps(d21 + jo, z21);
                _mm256_store_ps(d22 + jo, z22);
                _mm256_store_ps(s1 + jo, last ? t3 + z11 : z22 - z12);
            }
        }
    }
}

static __attribute__((noinline, aligned(64))) void outer1024(
    const float * restrict A, int lda, const float * restrict B, int ldb, float * restrict C, int ldc) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (!hp_top1024) {
        hp_top1024 = 1;
        madvise(&POOL4M, sizeof POOL4M, MADV_HUGEPAGE);
        madvise(&TOP1024, sizeof TOP1024, MADV_HUGEPAGE);
        madvise(&POOL4M, sizeof POOL4M, 23);
        madvise(&TOP1024, sizeof TOP1024, 23);
    }
#else
    (void)hp_top1024;
#endif
    float *x_buf = TOP1024.f, *y_buf = POOL.pair;
    const float *a12 = A + 512, *a21 = A + (size_t)512 * lda, *a22 = a21 + 512;
    const float *b12 = B + 512, *b21 = B + (size_t)512 * ldb, *b22 = b21 + 512;
    float *c11 = C, *c12 = C + 512, *c21 = C + (size_t)512 * ldc, *c22 = c21 + 512;
    fuse_pair_10(x_buf, A, a21, lda, POOL.SA);
    fuse_pair_11(y_buf, b22, b12, ldb, POOL.TB);
    outer512(y_buf, LDT, c21, ldc, 0, NULL);
    sums4_a(A, lda, POOL.SA);
    fuse_copy_sums4(y_buf, B, ldb, POOL.TB, 0);
    outer512(y_buf, LDT, c11, ldc, 0, NULL);
    fuse_pair_00(x_buf, a21, a22, lda, POOL.SA);
    fuse_inpl_11(y_buf, b12, ldb, POOL.TB);
    outer512(y_buf, LDT, c22, ldc, 0, NULL);
    fuse_inpl_00(x_buf, A, lda, POOL.SA);
    fuse_inpl_11(y_buf, b22, ldb, POOL.TB);
    outer512(y_buf, LDT, C, ldc, 3, NULL);
    sums4_a(a22, lda, POOL.SA);
    fuse_inpl_01(y_buf, b21, ldb, POOL.TB);
    outer512(y_buf, LDT, c21, ldc, 1, NULL);
    fuse_inpl_10(x_buf, a12, lda, POOL.SA);
    fuse_copy_sums4(y_buf, b22, ldb, POOL.TB, 1);
    outer512(y_buf, LDT, c12, ldc, 2, b22);
    sums4_a(a12, lda, POOL.SA);
    fuse_copy_sums4(y_buf, b21, ldb, POOL.TB, 1);
    outer512(y_buf, LDT, c11, ldc, 2, b21);
}

#endif

__attribute__((hot, aligned(64)))
void challenge_gemm(const float * restrict A, const float * restrict B, float * restrict C,
                    int M, int N, int K) {
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 1024) | (N ^ 1024) | (K ^ 1024)) == 0, 1)) {
        outer1024(A, 1024, B, 1024, C, 1024);
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}

typedef int ap_auto_sniper4_23615_n1024_t;
