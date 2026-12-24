/* v5 (vvariahb): #16912 (Lexovian MIT) + 2B C5 VEX v6_ref SP512_GRPR (2523c, dep=16.73%) + oc_ent=45 (.p2align 6 .nops 1) + surgical PF5_W1/PF5_RD/PFHD=t1. */
/* SPDX-License-Identifier: MIT
 * Derived from autoprize entry #16797 by saatvik-viniak & #13562 by apullin, MIT-licensed.
 * WERR Zen 3 surgical pure-algorithmic upgrades by Lexovian:
 * 1) packed_t23 x4 loop collapse: eliminate 12 dead pointer-add/branch ops per iteration
 *    (always-zero testl $1536 + redundant addq $8/$512) with disp8-optimal i=128 centering.
 * 2) pack_right: cache x21 loads (p0/p1) to eliminate duplicate vector loads.
 * 3) 0-byte-shift Ping-Pong Destructive vaddps + Early B-Load in SP512_GRPR.
 * 4) Preserve #16797 exact LSU-balanced prefetch schedule (no prefetch-queue saturation). */
/* Derived from autoprize entry #13562 by apullin; changes by saatvik-viniak: adopt c6a-s3 frame (sa_s312 x2, PFHD next-row, packed_sums_a 1st-loop x2, sa_tail x2); t31_impl g-loop unrolled x2; packed_sums_a 2nd-loop PF-ahead j+8; packed_t23 DOT7_GROUP asm loop unrolled x4 (a/j/i schedule preserved); sa_tail further unrolled to j+=256 with 8 independent p/q dot chains (pairwise final sum, load/store order unchanged) */
#include <stddef.h>
#include <stdint.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <sys/mman.h>
#endif

static __attribute__((noinline, cold)) void cj_n512_v6_fallback(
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
#define PAD_STRIDE 32
/* The output pitch is independent of the B panel's bias and padding. */
#define CP(k) ((k)*4272)
#define DN CP(8)
#define RT CP(4)
_Static_assert(RT * sizeof(float) == 68352, "U3 displacement");
#define CIDX(i,j) (((i)/128)*DN + ((i)%128)*PAD_STRIDE + CP((j)/32))
#define PBUF 69136
_Static_assert(2*DN <= PBUF, "C panel guard");
#define BUF __attribute__((aligned(64)))
typedef __m256 V;

static union {
    struct {
        float Y[H / 32][4240] BUF;
        float Bp[H * 32 + 112] BUF;
        float xi[H + 8] BUF;
        float ne_buf[32] BUF;
        float ny[H / 32][32] BUF;
        float A_str2[H * H + 64] BUF;
        float p[1][PBUF];
        float SA[7][PBUF];
        float TB[6][PBUF];
        float saved22[4][4240] BUF;
        float x1[7][H + 16] BUF;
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
    for (int g = 0; g < H / 2; g += 4) {
        int j = 0;  T31_ROW(64 + g, 0);  T31_ROW(65 + g, 64); T31_PAIR(g, 32,  e0, f0, h0);
        j = 8;      T31_ROW(64 + g, 8);  T31_ROW(65 + g, 72); T31_PAIR(g, 48,  e1, f1, h1);
        j = 16;     T31_ROW(64 + g, 16); T31_ROW(65 + g, 80); T31_PAIR(g, 96,  e2, f2, h2);
        j = 24;     T31_ROW(64 + g, 24); T31_ROW(65 + g, 88); T31_PAIR(g, 112, e3, f3, h3);
        d += 128; y += 128; panel += 128;
        j = 0;  T31_ROW(66 + g, 0);  T31_ROW(67 + g, 64); T31_PAIR(g + 2, 32,  e0, f0, h0);
        j = 8;      T31_ROW(66 + g, 8);  T31_ROW(67 + g, 72); T31_PAIR(g + 2, 48,  e1, f1, h1);
        j = 16;     T31_ROW(66 + g, 16); T31_ROW(67 + g, 80); T31_PAIR(g + 2, 96,  e2, f2, h2);
        j = 24;     T31_ROW(66 + g, 24); T31_ROW(67 + g, 88); T31_PAIR(g + 2, 112, e3, f3, h3);
        d += 128; y += 128; panel += 128;
    }
    _mm256_store_ps(panel, h0); _mm256_store_ps(panel+8, h1);
    _mm256_store_ps(panel+16, h2); _mm256_store_ps(panel+24, h3);
    _mm256_store_ps(ne_buf, e0); _mm256_store_ps(ne_buf + 8, e1);
    _mm256_store_ps(ne_buf + 16, e2); _mm256_store_ps(ne_buf + 24, e3);
    _mm256_store_ps(bias, f0); _mm256_store_ps(bias + 8, f1);
    _mm256_store_ps(bias + 16, f2); _mm256_store_ps(bias + 24, f3);
}
static __attribute__((noinline, hot, aligned(64), optimize("Os"))) void prep_b_t31_save(
    const float *x, int ld, float *panel, float *y, float *bias) {
    t31_impl(x,ld,panel,y,bias,NULL);
}
#undef T31_ROW
#undef T31_PAIR

/* Each A pair starts on a 64-byte boundary. The head and tail
 * kernels take four 8-byte steps, then bit 5 requests the 96-byte
 * skip. Count eight full groups outside that short inner loop. */
_Static_assert(PBUF % 16 == 0, "A panel alignment");
#define PK_ACC(R,O) "vaddps " #O "(%[out]), %%ymm" #R ", %%ymm" #R "\n\t"
/* First pair of P2 uses B21 directly. The paired and ordinary
 * halves of K have different spacing for columns 16..31. */
#define T5_ROWS(A,Y0,Y1) \
    "vbroadcastss " #A "(%[ap]), %%ymm12\n\t" \
    "vbroadcastss 32+" #A "(%[ap]), %%ymm13\n\t" \
    "vmovaps " Y0 ", %%ymm14\n\t" "vmovaps " Y1 ", %%ymm15\n\t" \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" \
    "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm2\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm3\n\t"
#define T5_STD(A,O) \
    T5_ROWS(A,#O "(%[xs])","32+" #O "(%[xs])") \
    "vmovaps " #O "(%[ys]), %%ymm8\n\t" "vmovaps 32+" #O "(%[ys]), %%ymm9\n\t" \
    "vsubps %%ymm8, %%ymm14, %%ymm10\n\t" "vsubps %%ymm9, %%ymm15, %%ymm11\n\t" \
    "vmovaps %%ymm10, " #O "(%[ys])\n\t" "vmovaps %%ymm11, 32+" #O "(%[ys])\n\t"
static __attribute__((noinline,hot,aligned(64))) void first_panel_dual(
        float *out, float *panel, float *py, float *bias, const float *a) {
    _Pragma("GCC unroll 1")
    for (int h=0; h<32; h+=16) {
        const float *ap=a, *xp=panel+32+4*h, *xs=panel+h;
        float *yp=py+32+4*h, *ys=py+h;
        uint64_t gc=8;
        __asm__ __volatile__(
            "vxorps %%xmm1, %%xmm1, %%xmm1\n\t" "vxorps %%xmm0, %%xmm0, %%xmm0\n\t"
            "vxorps %%xmm2, %%xmm2, %%xmm2\n\t" "vxorps %%xmm3, %%xmm3, %%xmm3\n\t"
            "vxorps %%xmm5, %%xmm5, %%xmm5\n\t" "vxorps %%xmm4, %%xmm4, %%xmm4\n\t"
            "vxorps %%xmm7, %%xmm7, %%xmm7\n\t" "vxorps %%xmm6, %%xmm6, %%xmm6\n\t"
            ".p2align 5\n\t1:\n\t"
            T5_ROWS(64,"0(%[xp])","64(%[xp])")
            "vmovaps 0(%[yp]), %%ymm8\n\t" "vmovaps 64(%[yp]), %%ymm9\n\t"
            "vsubps %%ymm8, %%ymm14, %%ymm10\n\t" "vsubps %%ymm9, %%ymm15, %%ymm11\n\t"
            "vmovaps %%ymm10, 0(%[yp])\n\t" "vmovaps %%ymm11, 64(%[yp])\n\t"
            "vmovaps %%ymm14, %%ymm8\n\t" "vmovaps %%ymm15, %%ymm9\n\t"
            T5_ROWS(68,"32(%[xp])","96(%[xp])")
            "vmovaps 32(%[yp]), %%ymm12\n\t" "vmovaps 96(%[yp]), %%ymm13\n\t"
            "vfnmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t"
            "vfnmadd231ps %%ymm9, %%ymm15, %%ymm5\n\t"
            "vsubps %%ymm12, %%ymm14, %%ymm12\n\t" "vsubps %%ymm13, %%ymm15, %%ymm13\n\t"
            "vfnmadd231ps %%ymm10, %%ymm12, %%ymm6\n\t"
            "vfnmadd231ps %%ymm11, %%ymm13, %%ymm7\n\t"
            "vmovaps %%ymm12, 32(%[yp])\n\t" "vmovaps %%ymm13, 96(%[yp])\n\t"
            T5_STD(0,0) T5_STD(4,256)
            "addq $512, %[xp]\n\t" "addq $512, %[yp]\n\t"
            "addq $512, %[xs]\n\t" "addq $512, %[ys]\n\t"
            "addq $8, %[ap]\n\t" "testb $32, %b[ap]\n\t" "jz 1b\n\t" "addq $96, %[ap]\n\t" "decl %k[gc]\n\t" "jnz 1b\n\t"
            PK_ACC(0,0) PK_ACC(1,32) PK_ACC(2,128) PK_ACC(3,160)
            "vmovaps %%ymm4, 0(%[xs])\n\t" "vmovaps %%ymm5, 32(%[xs])\n\t"
            "vmovaps %%ymm6, 0(%[bias])\n\t" "vmovaps %%ymm7, 32(%[bias])\n\t"
            "vmovaps %%ymm0, 0(%[out])\n\t" "vmovaps %%ymm1, 32(%[out])\n\t"
            "vmovaps %%ymm2, 128(%[out])\n\t" "vmovaps %%ymm3, 160(%[out])\n\t"
            : [xp]"+&r"(xp),[xs]"+&r"(xs),[yp]"+&r"(yp),[ys]"+&r"(ys),[ap]"+&r"(ap),[gc]"+&r"(gc)
            : [out]"r"(out+h),[bias]"r"(bias+h)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory");
    }
}
#undef T5_ROWS
#undef T5_STD
/* As in the 128 kernel, pack the B panel on the first tile.
 * Use direct FMAs for rows 0 and 1 and accumulate the negative
 * column correction in YMM8..11 for the other 63 pairs. The
 * B21 also produces B21 minus T2 for P4. Interleave rows from
 * the two K halves so each pair starts a full row ahead of
 * the correction that reads its first member. */
#define PK_SEC(O,X,D,R) PK_RAW1(O,X,D,R) PK_ST(O,X,D,R)
#define PK_RAW1(O,X,D,R) "vmovups " #O "(%[" #X "],%[step]), %%ymm" #R "\n\t"
#define PK_RAW(O,X,D,R) \
    "vmovups " #O "(%[" #X "]), %%ymm" #R "\n\t"
#define PK_ST(O,X,D,R) \
    "vmovaps %%ymm" #R ", " #D "(%[d])\n\t"
#define PK_COPY(O,X,D,R) PK_RAW(O,X,D,R) PK_ST(O,X,D,R)
#define PK_NOTHING(D,R)

#define Z0
#define PK_PANEL(O,X,D,R) "vmovaps " #D "(%[d]), %%ymm" #R "\n\t"
#define PK_RAW_STEP \
    "leaq (%[xp],%[step],2), %[xp]\n\t" \
    "leaq (%[xs],%[step],2), %[xs]\n\t"
#define PK_FIRST(NAME,LD,ODD,POST,YSTEP,YETA,AC) \
static __attribute__((noinline, hot, aligned(64))) void NAME(float *out, const float *src, int ld, const float *ap, \
        float *dst, float *bias, float *ydst, float *ybias) { \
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
    "vbroadcastss 68(%[ap]), %%ymm12\n\t" \
    "vbroadcastss 100(%[ap]), %%ymm13\n\t" \
    ODD(0,xp,32,14) \
    ODD(32,xp,96,15) \
    "vfnmadd231ps 0(%[d]), %%ymm14, %%ymm8\n\t" \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t" \
    POST(32,14) \
    "vfnmadd231ps 64(%[d]), %%ymm15, %%ymm9\n\t" \
    "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t" \
    POST(96,15) \
    ODD(64,xp,288,14) \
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
    "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t" \
    POST(160,15) \
    ODD(64,xs,192,14) \
    ODD(96,xs,224,15) \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t" \
    POST(192,14) \
    "vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t" \
    POST(224,15) \
    "addq $512, %[d]\n\t" \
    YSTEP \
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
        : [xp]"+&r"(xp),[xs]"+&r"(xs),[ap]"+&r"(ap),[d]"+&r"(d),[y]"+&r"(y),[gc]"+&r"(gc) \
        : [out]"r"(out),[bias]"r"(bias),[ybias]"r"(ybias),[step]"r"((ptrdiff_t)ld*4) \
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7", \
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"); \
}
PK_FIRST(first_copy,PK_COPY,PK_SEC,PK_NOTHING,PK_RAW_STEP,"",PK_NOTHING)
PK_FIRST(first_panel,PK_PANEL,PK_PANEL,PK_NOTHING,"","",PK_NOTHING)
#undef PK_FIRST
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
#define D16_HALF(COL,S) do { \
    const float *xp=src+(COL), *xs=xp+64*ld, *ap=a; \
    float *d=Bp+32+4*(COL), *y=ydst+32+4*(COL); \
    uint64_t gc=8; \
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
    PK_RAW(0,xp,0,8) PK_RAW(32,xp,64,9) \
    D16_FMA(8,0,2) D16_FMA(9,1,3) \
    D16_PACK(0,8,10) D16_PACK(64,9,11) \
    D16_BCAST(0) \
    PK_RAW(0,xs,0,14) PK_RAW(32,xs,0,15) \
    D16_FMA(14,0,2) D16_FMA(15,1,3) \
    D16_STD(0,14,14) D16_STD(32,15,15) \
    D16_BCAST(68) \
    PK_RAW1(0,xp,0,14) PK_RAW1(32,xp,0,15) \
    "vfnmadd231ps %%ymm8, %%ymm14, %%ymm4\n\t" \
    "vfnmadd231ps %%ymm9, %%ymm15, %%ymm5\n\t" \
    D16_FMA(14,0,2) D16_FMA(15,1,3) \
    D16_PACK(32,14,14) D16_PACK(96,15,15) \
    "vfnmadd231ps %%ymm10, %%ymm14, %%ymm6\n\t" \
    "vfnmadd231ps %%ymm11, %%ymm15, %%ymm7\n\t" \
    D16_BCAST(4) \
    PK_RAW1(0,xs,0,14) PK_RAW1(32,xs,0,15) \
    D16_FMA(14,0,2) D16_FMA(15,1,3) \
    D16_STD(256,14,14) D16_STD(288,15,15) \
    "addq $512, %[d]\n\t" "addq $512, %[y]\n\t" \
    "leaq (%[xp],%[step],2), %[xp]\n\t" \
    "leaq (%[xs],%[step],2), %[xs]\n\t" \
    "addq $8, %[ap]\n\t" \
    "testb $32, %b[ap]\n\t" "jz 1b\n\t" "addq $96, %[ap]\n\t" "decl %k[gc]\n\t" "jnz 1b\n\t" \
    PK_ACC(0,0) PK_ACC(1,32) PK_ACC(2,128) PK_ACC(3,160) \
    "vmovaps %%ymm4, 0(%[bias])\n\t" "vmovaps %%ymm5, 32(%[bias])\n\t" \
    "vmovaps %%ymm6, 0(%[ybias])\n\t" "vmovaps %%ymm7, 32(%[ybias])\n\t" \
    "vmovaps %%ymm0, 0(%[out])\n\t" "vmovaps %%ymm1, 32(%[out])\n\t" \
    "vmovaps %%ymm2, 128(%[out])\n\t" "vmovaps %%ymm3, 160(%[out])\n\t" \
        : [xp]"+&r"(xp),[xs]"+&r"(xs),[ap]"+&r"(ap),[d]"+&r"(d),[y]"+&r"(y),[gc]"+&r"(gc) \
        : [off]"r"((ptrdiff_t)(S)),[out]"r"(out+(COL)),[bias]"r"(ne_buf+(COL)),[ybias]"r"(ybias+(COL)),[step]"r"((ptrdiff_t)ld*4) \
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7", \
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"); \
} while (0)
static __attribute__((noinline, hot, aligned(64))) void first_dual(float *out, const float *src, int ld,
        const float *a, float *ydst, float *ybias) {
    _Pragma("GCC unroll 1")
    for (int col=0; col<32; col+=16)
        D16_HALF(col,-128-12*col);
}

/* Fetch both cache lines of every other row from the next panel. */
#define PFHD "prefetcht1 (%[pf])\n\t" "prefetcht1 (%[pf],%[pfstep])\n\t" "leaq (%[pf],%[pfstep],2), %[pf]\n\t"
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
"vbroadcastss 96+" #NOFF "(%[a]), %%ymm7\n\t" \
"vbroadcastss 100+" #NOFF "(%[a]), %%ymm3\n\t" \
"vbroadcastss 4+" #OFF "(%[a]), %%ymm4\n\t" \
"vbroadcastss 36+" #OFF "(%[a]), %%ymm5\n\t" \
"vbroadcastss 64+" #NOFF "(%[a]), %%ymm6\n\t" \
"vbroadcastss 68+" #NOFF "(%[a]), %%ymm2\n\t" \
FMA_I "%%ymm0, %%ymm1, %%ymm15\n\t" \
"vmovaps " #BOFF "+128(%[b]), %%ymm0\n\t" \
"vmovaps " #BOFF "+160(%[b]), %%ymm1\n\t" \
FMA_I "%%ymm0, %%ymm4, %%ymm8\n\t" FMA_I "%%ymm0, %%ymm5, %%ymm12\n\t" \
FMA_I "%%ymm1, %%ymm4, %%ymm9\n\t" FMA_I "%%ymm1, %%ymm5, %%ymm13\n\t" \
"vmovaps " #BOFF "+192(%[b]), %%ymm0\n\t" \
"vmovaps " #BOFF "+224(%[b]), %%ymm1\n\t" \
FMA_I "%%ymm0, %%ymm4, %%ymm10\n\t" FMA_I "%%ymm0, %%ymm5, %%ymm14\n\t" \
FMA_I "%%ymm1, %%ymm4, %%ymm11\n\t" FMA_I "%%ymm1, %%ymm5, %%ymm15\n\t" \
TAIL

/* B points 640 bytes into the block. The displacements keep the
 * paired and ordinary loads in the same order for all three leaves. */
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
"jmp 2f\n\t.p2align 6\n\t.nops 1\n\t2:\n\t" \
SP512_4GRPR_BLOCK \
"jnz 2b\n\t" \
NEXT \
"addq $8, %[x]\n\t" \
"subq $16384, %[b]\n\t"

#define PF5_W1 "prefetchw 0(%[c])\n\t" "prefetchw 64(%[c])\n\t" "prefetchw 128(%[c])\n\t" "prefetchw 192(%[c])\n\t"
#define PF5_T0 "prefetchw 0(%[c])\n\t" "prefetchw 64(%[c])\n\t" "prefetchw 128(%[c])\n\t" "prefetchw 192(%[c])\n\t"
#define PF5_RD "prefetcht0 0(%[c])\n\t" "prefetcht0 64(%[c])\n\t" "prefetcht0 128(%[c])\n\t" "prefetcht0 192(%[c])\n\t"
#define PF5_W12 PF5_RD "prefetcht0 0(%[d])\n\t" "prefetcht0 64(%[d])\n\t" "prefetcht0 128(%[d])\n\t" "prefetcht0 192(%[d])\n\t"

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
static __attribute__((noinline,hot,aligned(64))) void tail_p5_t2(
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

#define SAQ (H * H + 176)
_Static_assert(SAQ % 16 == 0, "A quadrant alignment");
_Static_assert(3*SAQ + H*H + 32 <= PBUF, "packed panel guard");
_Static_assert(sizeof POOL <= sizeof POOL4M._hp, "hugepage storage");
static inline void sa_finish(float *dst, V a, V b) {
    V t = _mm256_add_ps(a,b);
    __m128 l = _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t,1));
    _mm_storel_pi((__m64 *)dst, _mm_add_ps(_mm_shuffle_ps(l,l,0x88),_mm_shuffle_ps(l,l,0xdd)));
}
/* Reduce two corrections with one horizontal shuffle pair. */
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
static __attribute__((noinline,hot,aligned(64),optimize("O2"))) void sa_s312(
        float *restrict a, float *restrict b, const float *restrict c) {
    for (int r = 0; r < H; r += 2) {
        V z = _mm256_setzero_ps(), p=z, q=z, t=z, d=z;
        _Pragma("GCC unroll 1")
        for (int i = r*H; i < (r+2)*H; i += 64) {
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
                V x2 = _mm256_load_ps(c+i+48), y2 = _mm256_load_ps(c+i+56);
                V u2 = _mm256_load_ps(b+i+48), v2 = _mm256_load_ps(b+i+56);
                __asm__("" : "+x"(x2), "+x"(y2), "+x"(u2), "+x"(v2));
                t = sa_dot(x2,y2,t);
                V f2 = _mm256_add_ps(u2,x2), g2 = _mm256_add_ps(v2,y2);
                V a02 = _mm256_load_ps(a+i+48), a12v = _mm256_load_ps(a+i+56);
                V m2 = _mm256_sub_ps(a02,u2), n2 = _mm256_sub_ps(a12v,v2);
                _mm256_store_ps(b+i+48,m2); _mm256_store_ps(b+i+56,n2);
                _mm256_store_ps(a+i+48,f2); _mm256_store_ps(a+i+56,g2);
                p = sa_dot(m2,n2,p);
                V s02 = _mm256_sub_ps(f2,a02), s12 = _mm256_sub_ps(g2,a12v);
                _mm256_store_ps(A_str2+i+48,s02);
                _mm256_store_ps(A_str2+i+56,s12);
                q = sa_dot(f2,g2,q);
                d = sa_dot(s02,s12,d);
                _Pragma("GCC unroll 2")
                for (int h = i+32; h < i+48; h += 8) {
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
static __attribute__((noinline,hot,aligned(64),optimize("O2"))) void sa_tail(const float *restrict a12) {
    for (int r=0; r<H; r+=2) {
        V z=_mm256_setzero_ps(), p[8]={z,z,z,z,z,z,z,z}, q[8]={z,z,z,z,z,z,z,z};
        for (int j=r*H;j<(r+2)*H;j+=256) {
#define SA_TAIL_BLK(OFF,B) { int i=j+(OFF); \
    V u=_mm256_load_ps(a12+i+16),v=_mm256_load_ps(a12+i+24); \
    V f=u-_mm256_load_ps(A_str2+i+16),g=v-_mm256_load_ps(A_str2+i+24); \
    _mm256_store_ps(A_str2+i+16,f); _mm256_store_ps(A_str2+i+24,g); \
    p[B]=sa_dot(u,v,p[B]); q[B]=sa_dot(f,g,q[B]); \
    for(int h=i; h<i+16; h+=8) \
        _mm256_store_ps(A_str2+h,_mm256_load_ps(a12+h)-_mm256_load_ps(A_str2+h)); }
            SA_TAIL_BLK(0,0)
            SA_TAIL_BLK(32,1)
            SA_TAIL_BLK(64,2)
            SA_TAIL_BLK(96,3)
            SA_TAIL_BLK(128,4)
            SA_TAIL_BLK(160,5)
            SA_TAIL_BLK(192,6)
            SA_TAIL_BLK(224,7)
#undef SA_TAIL_BLK
        }
        sa_twins(POOL.x2+r,xi+r,((p[0]+p[1])+(p[2]+p[3]))+((p[4]+p[5])+(p[6]+p[7])),((q[0]+q[1])+(q[2]+q[3]))+((q[4]+q[5])+(q[6]+q[7])));
    }
}

static __attribute__((noinline, noclone, hot, aligned(64), optimize("O2"))) void wino256(
    float *A, const float *B, int lb, float *C,
    const float *next_b, int next_lb, const float *p1xi) {
    float *a11 = A, *a12 = A + SAQ;
    float *a21 = A + 2*SAQ, *a22 = a21 + SAQ;
    const float *b11 = B, *b12 = B + H, *b21 = B + H * lb;
    float *c11 = C, *c12 = C + RT, *c21 = C + DN, *c22 = c21 + RT;

    for (int j = H - 32; j >= 0; j -= 32) {
        float *py = Y[j / 32], *pny = ny[j / 32];
        first_copy(c11+CP(j/32), b11+j, lb, a11, py, pny, NULL, NULL);
        p128_store(py, pny, c11+CP(j/32) + 2*PAD_STRIDE, j ? b11 + j - 32 : b12 + H - 32, lb, a11+2*H, p1xi+2, 63);
    }

    sa_s312(a11, a21, a22);
    for (int j = H - 32; j >= 0; j -= 32) {
        prep_b_t31_save(b12 + j, lb, POOL.saved22[j/32], Y[j / 32], ny[j / 32]);
        p128_store(Bp, ne_buf, c21+CP(j/32), j > 0 ? b12 + j - 32 : Y[0], j > 0 ? lb : 32, a21, POOL.x7, 64);
    }
    for (int j = 0; j < H; j += 32) {
        p128_store(Y[j/32], ny[j/32], c22+CP(j/32), POOL.saved22[j/32], 32, a11, POOL.x3, 63);
        tail_p5_t2(c22+CP(j/32)+126*PAD_STRIDE, POOL.saved22[j/32], Y[j/32], ny[j/32], a11+126*H);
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
        first_dual(c11+CP(j/32), b21+j, lb, a12, Y[j/32], ny[j/32]);
        p128_add(Bp, ne_buf, c11+CP(j/32) + 2*PAD_STRIDE, j + 32 < H ? b21 + j + 32 : Y[3], j + 32 < H ? lb : 32, a12+2*H, POOL.x2+2, 63);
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
    _mm256_store_ps(S[3]+o,(b-v)*0.5f);
    _mm256_store_ps(S[4]+o,d);
    _mm256_store_ps(S[5]+o,a);
    _mm256_store_ps(S[6]+o,b);
}

static __attribute__((noinline, hot, noclone, aligned(64), optimize("O2"))) void packed_sums_a(
    const float *restrict X, int ld, float (*restrict S)[PBUF]) {
    for (int i = 0; i < 256; i += 2) {
        if (i < H) {
            V z = _mm256_setzero_ps(), acc[7] = {z,z,z,z,z,z,z};
            for (int j=0; j<64; j+=16) {
                const float *x = X+i*ld+j;
                const float *pf = x + 2*ld + ((j & 8) ? ld - 8 : 0);
                _mm_prefetch((const char *)pf, _MM_HINT_T0);
                _mm_prefetch((const char *)(pf+256), _MM_HINT_T0);
                _mm_prefetch((const char *)(pf+256*ld), _MM_HINT_T0);
                _mm_prefetch((const char *)(pf+256*ld+256), _MM_HINT_T0);
                const float *pf1 = x + 2*ld + 8 + ((((j+8) & 8)) ? ld - 8 : 0);
                _mm_prefetch((const char *)pf1, _MM_HINT_T0);
                _mm_prefetch((const char *)(pf1+256), _MM_HINT_T0);
                _mm_prefetch((const char *)(pf1+256*ld), _MM_HINT_T0);
                _mm_prefetch((const char *)(pf1+256*ld+256), _MM_HINT_T0);
                V w[2][7];
                _Pragma("GCC unroll 2")
                for (int r=0; r<2; ++r) {
                    const float *p=x+r*ld;
                    V a=_mm256_loadu_ps(p), b=_mm256_loadu_ps(p+256);
                    V c=_mm256_loadu_ps(p+256*ld), d=_mm256_loadu_ps(p+256*ld+256);
                    w[r][0]=_mm256_add_ps(c,d);
                    w[r][1]=_mm256_sub_ps(w[r][0],a);
                    w[r][2]=_mm256_sub_ps(a,c);
                    w[r][3]=_mm256_sub_ps(b,w[r][1])*0.5f;
                    w[r][4]=d; w[r][5]=a; w[r][6]=b;
                }
                _Pragma("GCC unroll 7")
                for (int k=0; k<7; ++k) {
                    float *out = S[k]+i*H+j*4+16;
                    _mm256_store_ps(out,w[0][k]);
                    _mm256_store_ps(out+8,w[1][k]);
                    acc[k] = sa_dot(w[0][k],w[1][k],acc[k]);
                }
                const float *x1 = X+i*ld+j+8;
                _Pragma("GCC unroll 2")
                for (int r=0; r<2; ++r) {
                    const float *p=x1+r*ld;
                    V a=_mm256_loadu_ps(p), b=_mm256_loadu_ps(p+256);
                    V c=_mm256_loadu_ps(p+256*ld), d=_mm256_loadu_ps(p+256*ld+256);
                    w[r][0]=_mm256_add_ps(c,d);
                    w[r][1]=_mm256_sub_ps(w[r][0],a);
                    w[r][2]=_mm256_sub_ps(a,c);
                    w[r][3]=_mm256_sub_ps(b,w[r][1])*0.5f;
                    w[r][4]=d; w[r][5]=a; w[r][6]=b;
                }
                _Pragma("GCC unroll 7")
                for (int k=0; k<7; ++k) {
                    float *out = S[k]+i*H+(j+8)*4+16;
                    _mm256_store_ps(out,w[0][k]);
                    _mm256_store_ps(out+8,w[1][k]);
                    acc[k] = sa_dot(w[0][k],w[1][k],acc[k]);
                }
            }
            _Pragma("GCC unroll 7")
            for (int k=0; k<7; ++k) sa_finish(POOL.x1[k]+i,acc[k],z);
        }
        /* The first 64 columns above already supplied the P1 biases.
         * For every other block finish both halves of a packed line
         * before moving on to the next eight source columns. */
        for (int h = i < H ? 64 : 0; h < 256; h += 64) {
            const float *x = X + i*ld + h;
            const int base = sa_base(i,h);
            for (int j = 0; j < 64; j += 8) {
                if (i < 254) {
                    const float *pf = x + 2*ld + j + ((j & 8) ? ld - 8 : 0);
                    _mm_prefetch((const char *)pf, _MM_HINT_T0);
                    _mm_prefetch((const char *)(pf + 256), _MM_HINT_T0);
                    _mm_prefetch((const char *)(pf + 256*ld), _MM_HINT_T0);
                    _mm_prefetch((const char *)(pf + 256*ld + 256), _MM_HINT_T0);
                    const float *pfn = x + 2*ld + (j+8) + (((j+8) & 8) ? ld - 8 : 0);
                    _mm_prefetch((const char *)pfn, _MM_HINT_T0);
                    _mm_prefetch((const char *)(pfn + 256), _MM_HINT_T0);
                    _mm_prefetch((const char *)(pfn + 256*ld), _MM_HINT_T0);
                    _mm_prefetch((const char *)(pfn + 256*ld + 256), _MM_HINT_T0);
                }
                _Pragma("GCC unroll 2")
                for (int r = 0; r < 2; ++r) {
                    const float *p = x + r*ld + j;
                    V a = _mm256_loadu_ps(p), b = _mm256_loadu_ps(p + 256);
                    V c = _mm256_loadu_ps(p + 256*ld), d = _mm256_loadu_ps(p + 256*ld + 256);
                    put_sa(S, base + j*4 + r*8, a, b, c, d);
                }
            }
        }
    }
}
/* A transformed 256x256 right operand occupies 16 consecutive panels in TB. */
#define PANEL 4240
_Static_assert(PANEL >= 4128 && PANEL % 16 == 0, "panel correction and alignment");
_Static_assert(16 * PANEL <= PBUF, "packed operand exceeds TB");
/* B12 slots start as T1. After P5 reuse them for T2, with T3 = T2 - B11. */
/* Fuse a direct 2x16 product with each half of the transform.
 * 0..5 hold the B22, T2 and T3 corrections for the remaining leaf
 * kernels. 6..9 are row-major P7 accumulators. The paired slots
 * advance by 64 floats between halves, ordinary slots by 16. */
#define DOT7_LOAD(O,I) \
    "vmovaps " #O "(%[x],%[" #I "]), %%ymm10\n\t" \
    "vmovaps 32+" #O "(%[x],%[" #I "]), %%ymm11\n\t"
#define DOT7_DIFF(O,I,L) \
    "vsubps " #O "(%[" #L "],%[" #I "]), %%ymm10, %%ymm10\n\t" \
    "vsubps 32+" #O "(%[" #L "],%[" #I "]), %%ymm11, %%ymm11\n\t" \
    "vmovaps %%ymm10, " #O "(%[" #L "],%[" #I "])\n\t" \
    "vmovaps %%ymm11, 32+" #O "(%[" #L "],%[" #I "])\n\t"
#define DOT7_PLAIN(O,D) \
    DOT7_LOAD(O,i) \
    "vbroadcastss " #D "(%[a]), %%ymm12\n\t" \
    "vbroadcastss 32+" #D "(%[a]), %%ymm13\n\t" \
    DOT7_DIFF(O,i,y) DOT7_DIFF(O,i,p) \
    "vfmadd231ps %%ymm10, %%ymm12, %%ymm6\n\t" \
    "vfmadd231ps %%ymm11, %%ymm12, %%ymm7\n\t" \
    "vfmadd231ps %%ymm10, %%ymm13, %%ymm8\n\t" \
    "vfmadd231ps %%ymm11, %%ymm13, %%ymm9\n\t"
#define DOT7_PAIR(O,H,F,E,R,S) \
    DOT7_LOAD(O,j) \
    "vfnmadd231ps %%ymm10, %%ymm11, %%ymm" #H "\n\t" \
    DOT7_DIFF(O,j,y) \
    "vfnmadd231ps %%ymm10, %%ymm11, %%ymm" #F "\n\t" \
    DOT7_DIFF(O,j,p) \
    "vfnmadd231ps %%ymm10, %%ymm11, %%ymm" #E "\n\t" \
    "vfmadd231ps %%ymm10, %%ymm12, %%ymm" #R "\n\t" \
    "vfmadd231ps %%ymm10, %%ymm13, %%ymm" #S "\n\t" \
    "vfmadd231ps %%ymm11, %%ymm14, %%ymm" #R "\n\t" \
    "vfmadd231ps %%ymm11, %%ymm15, %%ymm" #S "\n\t"
#define DOT7_GROUP(O,D) \
    DOT7_PLAIN(O,D) \
    "vbroadcastss 64+" #D "(%[a]), %%ymm12\n\t" \
    "vbroadcastss 96+" #D "(%[a]), %%ymm13\n\t" \
    "vbroadcastss 68+" #D "(%[a]), %%ymm14\n\t" \
    "vbroadcastss 100+" #D "(%[a]), %%ymm15\n\t" \
    DOT7_PAIR(128+O,0,2,4,6,8) \
    DOT7_PAIR(192+O,1,3,5,7,9) \
    DOT7_PLAIN(256+O,4+D)
static __attribute__((noinline,hot,aligned(64),optimize("O2"))) void packed_t23(
        float *x, float *y, float *p, float *bias, const float *left, float *out) {
    for (long half=0; half<2; ++half) {
        /* Centre the addresses on one 512-byte group. The low bits of
         * i still identify the end of a four-group packed A block. */
        long i=128, j=192*half+128;
        const float *a=left;
        __asm__ volatile(
            "vxorps %%ymm0, %%ymm0, %%ymm0\n\t"
            "vxorps %%ymm1, %%ymm1, %%ymm1\n\t"
            "vxorps %%ymm2, %%ymm2, %%ymm2\n\t"
            "vxorps %%ymm3, %%ymm3, %%ymm3\n\t"
            "vxorps %%ymm4, %%ymm4, %%ymm4\n\t"
            "vxorps %%ymm5, %%ymm5, %%ymm5\n\t"
            "vxorps %%ymm6, %%ymm6, %%ymm6\n\t"
            "vxorps %%ymm7, %%ymm7, %%ymm7\n\t"
            "vxorps %%ymm8, %%ymm8, %%ymm8\n\t"
            "vxorps %%ymm9, %%ymm9, %%ymm9\n\t"
            ".p2align 5\n\t1:\n\t"
            DOT7_GROUP(-128, 0)
            DOT7_GROUP( 384, 8)
            DOT7_GROUP( 896, 16)
            DOT7_GROUP(1408, 24)
            "addq $128, %[a]\n\t"
            "addq $2048, %[j]\n\t"
            "addq $2048, %[i]\n\t"
            "cmpq $16512, %[i]\n\tjnz 1b\n\t"
            "vmovaps %%ymm0, 16384(%[x])\n\t"
            "vmovaps %%ymm1, 16416(%[x])\n\t"
            "vmovaps %%ymm2, (%[f])\n\t"
            "vmovaps %%ymm3, 32(%[f])\n\t"
            "vmovaps %%ymm4, (%[e])\n\t"
            "vmovaps %%ymm5, 32(%[e])\n\t"
            "vmovaps %%ymm6, (%[c])\n\t"
            "vmovaps %%ymm7, 32(%[c])\n\t"
            "vmovaps %%ymm8, 128(%[c])\n\t"
            "vmovaps %%ymm9, 160(%[c])\n\t"
            : [i]"+&r"(i), [j]"+&r"(j), [a]"+&r"(a)
            : [x]"r"(x+16*half), [y]"r"(y+16*half), [p]"r"(p+16*half),
              [f]"r"(bias+16*half), [e]"r"(ne_buf+16*half), [c]"r"(out+16*half)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory");
    }
}
#undef DOT7_GROUP
#undef DOT7_PAIR
#undef DOT7_PLAIN
#undef DOT7_DIFF
#undef DOT7_LOAD

static __attribute__((noinline,noclone,hot,aligned(64),optimize("O2"))) void packed256(
    float *A, float *B, float *C, const float *next_b, int next_lb, const float *p1xi) {
    float *a11=A, *a12=A+SAQ, *a21=A+2*SAQ, *a22=A+3*SAQ;
    float *b12=B+4*PANEL, *b21=B+8*PANEL, *b22=B+12*PANEL;
    float *c12=C+RT, *c21=C+DN, *c22=c21+RT;
    for (int k=3; k>=0; --k) {
        float *p=B+k*PANEL;
        first_panel(C+CP(k),p,0,a11,p,p+4096,NULL,NULL);
        p128_store(p,p+4096,C+CP(k)+2*PAD_STRIDE,k?p-PANEL:b12+3*PANEL,32,a11+2*H,p1xi+2,63);
    }
    sa_s312(a11,a21,a22);
    for (int k=3; k>=0; --k) {
        float *t=b12+k*PANEL;
        first_panel(c22+CP(k),t,0,a11,t,ny[k],NULL,NULL);
        p128_store(t,ny[k],c22+CP(k)+2*PAD_STRIDE,k?t-PANEL:b22,32,a11+2*H,POOL.x3+2,63);
    }
    for (int k=0; k<4; ++k) {
        packed_t23(b22+k*PANEL,b12+k*PANEL,B+k*PANEL,ny[k],a21,c21+CP(k));
        p128_store(B+k*PANEL,ne_buf,c21+CP(k)+2*PAD_STRIDE,k<3?b22+(k+1)*PANEL:b12+3*PANEL,32,a21+2*H,POOL.x7+2,63);
    }
    for (int k=3; k>=0; --k)
        p128_u3(b12+k*PANEL,ny[k],C+CP(k),c21+CP(k),k?b12+(k-1)*PANEL:a12,32);
    sa_tail(a12);
    for (int k=0; k<4; ++k) {
        float *p=b22+k*PANEL;
        p128_add(p,p+4096,c12+CP(k),k<3?p+PANEL:b21,32,A_str2,xi,64);
    }
    for (int k=0; k<4; ++k) {
        float *p=b21+k*PANEL;
        first_panel_dual(C+CP(k),p,b12+k*PANEL,ny[k],a12);
        p128_add(p,p+4096,C+CP(k)+2*PAD_STRIDE,k<3?p+PANEL:b12+3*PANEL,32,a12+2*H,POOL.x2+2,63);
    }
    for (int k=3; k>=0; --k)
        p128_add(b12+k*PANEL,ny[k],c21+CP(k),k?b12+(k-1)*PANEL:next_b,k?32:next_lb,a22,POOL.x4,64);
}

static inline __attribute__((always_inline)) void pack_t1_pair(
        const float *x, float (*S)[PBUF], int o) {
    const size_t q=256*512;
    V a=_mm256_loadu_ps(x), b=_mm256_loadu_ps(x+256);
    V c=_mm256_loadu_ps(x+q), d=_mm256_loadu_ps(x+q+256);
    V t1=b-a, t2=d-t1;
    _mm256_store_ps(S[0]+o,t1);
    _mm256_store_ps(S[1]+o,t2);
    _mm256_store_ps(S[2]+o,d-b);
    _mm256_store_ps(S[3]+o,(t2-c)*0.5f);
    _mm256_store_ps(S[4]+o,a);
    _mm256_store_ps(S[5]+o,c);
    V e=_mm256_loadu_ps(x+128)-a, f=_mm256_loadu_ps(x+384)-b;
    V g=_mm256_loadu_ps(x+q+128)-c, h=_mm256_loadu_ps(x+q+384)-d;
    __asm__("" : "+x"(e), "+x"(f), "+x"(g), "+x"(h));
    o+=4*PANEL;
    V u1=f-e, u2=h-u1;
    _mm256_store_ps(S[0]+o,u1);
    _mm256_store_ps(S[1]+o,u2);
    _mm256_store_ps(S[2]+o,h-f);
    _mm256_store_ps(S[3]+o,(u2-g)*0.5f);
    _mm256_store_ps(S[4]+o,e);
    _mm256_store_ps(S[5]+o,g);
}
static __attribute__((noinline,hot,aligned(64))) void pack_right(const float *restrict X, float (*restrict S)[PBUF]) {
    const ptrdiff_t s = 512, q = (ptrdiff_t)256 * s;
    for (int i=0; i<H; ++i) {
        const float *x=X+i*s;
        int off=((i&63)/2)*128;
        for (int k=0; k<4; ++k) {
            for (int h=0; h<32; h+=8) {
                int j=k*32+h;
                int z=j+2*s+(h&8)*(s/8)-(h&8);
                for (int m=0; m<512; m+=128) {
                    _mm_prefetch((const char *)(x+z+m),_MM_HINT_T0);
                    _mm_prefetch((const char *)(x+q+z+m),_MM_HINT_T0);
                }
                if (i<64) {
                    int d=off+k*PANEL+32+(h&16)*4+(h&8)*2;
                    pack_t1_pair(x+j,S,d);
                    pack_t1_pair(x+j+s,S,d+8);
                } else {
                    pack_t1_pair(x+j,S,off+k*PANEL+(i&1)*64+h);
                }
            }
        }
        if (i<64) ++i;
    }
    for (int i = H; i < 256; i++) {
        const float *x11 = X + (size_t)i * s, *x12 = x11 + 256, *x21 = x11 + q, *x22 = x21 + 256;
        const int pfr = (i + 1 < 256);
        {
            int off = (i / H) * 8 * PANEL + ((i & 63) / 2) * 128;
            if (!(i & 64)) {
                for (int k = 0; k < 8; ++k) {
                    for (int h = 0; h < 32; h += 8) {
                        int j = k*32+h;
                        int z = j + 2*s + (h & 8) * (s/8) - (h & 8);
                        _mm_prefetch((const char *)(x11 + z), _MM_HINT_T0);
                        _mm_prefetch((const char *)(x12 + z), _MM_HINT_T1);
                        _mm_prefetch((const char *)(x21 + z), _MM_HINT_T0);
                        _mm_prefetch((const char *)(x22 + z), _MM_HINT_T0);
                        int d = off + k*PANEL + 32 + (h & 16)*4 + (h & 8)*2;
                        V u = _mm256_loadu_ps(x12+j), v = _mm256_loadu_ps(x12+j+s);
                        V l = _mm256_loadu_ps(x11+j), r = _mm256_loadu_ps(x11+j+s);
                        V a = _mm256_sub_ps(u,l);
                        V b = _mm256_sub_ps(v,r);
                        _mm256_store_ps(S[0]+d,a); _mm256_store_ps(S[0]+d+8,b);
                        V w = _mm256_loadu_ps(x22+j), x = _mm256_loadu_ps(x22+j+s);
                        V p0 = _mm256_loadu_ps(x21+j), p1 = _mm256_loadu_ps(x21+j+s);
                        _mm256_store_ps(S[4]+d,l); _mm256_store_ps(S[4]+d+8,r);
                        _mm256_store_ps(S[5]+d,p0); _mm256_store_ps(S[5]+d+8,p1);
                        V c = _mm256_sub_ps(w,a), e = _mm256_sub_ps(x,b);
                        _mm256_store_ps(S[1]+d,c); _mm256_store_ps(S[1]+d+8,e);
                        _mm256_store_ps(S[2]+d,_mm256_sub_ps(w,u));
                        _mm256_store_ps(S[2]+d+8,_mm256_sub_ps(x,v));
                        _mm256_store_ps(S[3]+d,_mm256_sub_ps(c,p0)*0.5f);
                        _mm256_store_ps(S[3]+d+8,_mm256_sub_ps(e,p1)*0.5f);
                    }
                }
                ++i;
                continue;
            }
            off += (i & 1) * 64;
            for (int k = 0; k < 8; ++k) {
                int j = k * 32;
                if (pfr) for (int z = j; z < j + 32; z += 16) {
                    _mm_prefetch((const char *)(x11 + s + z), _MM_HINT_T0);
                    _mm_prefetch((const char *)(x12 + s + z), _MM_HINT_T0);
                    _mm_prefetch((const char *)(x21 + s + z), _MM_HINT_T0);
                    _mm_prefetch((const char *)(x22 + s + z), _MM_HINT_T0);
                }
#define PACK_T(J,D) do { \
    V b11 = _mm256_loadu_ps(x11+j+(J)), b12 = _mm256_loadu_ps(x12+j+(J)); \
    V b21 = _mm256_loadu_ps(x21+j+(J)), b22 = _mm256_loadu_ps(x22+j+(J)); \
    V t1 = _mm256_sub_ps(b12,b11), t2 = _mm256_sub_ps(b22,t1); \
    _mm256_store_ps(S[4]+k*PANEL+off+(D),b11); \
    _mm256_store_ps(S[5]+k*PANEL+off+(D),b21); \
    _mm256_store_ps(S[0]+k*PANEL+off+(D),t1); \
    _mm256_store_ps(S[1]+k*PANEL+off+(D),t2); \
    _mm256_store_ps(S[2]+k*PANEL+off+(D),_mm256_sub_ps(b22,b12)); \
    _mm256_store_ps(S[3]+k*PANEL+off+(D),_mm256_sub_ps(t2,b21)*0.5f); \
} while (0)
                PACK_T(0,0); PACK_T(8,8); PACK_T(16,16); PACK_T(24,24);
#undef PACK_T
            }
        }
    }
}
static int hp_done;
__attribute__((hot, aligned(64))) static void outer512(const float *A, const float *B, float *C) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (!hp_done) { hp_done = 1; madvise(&POOL4M, sizeof POOL4M, MADV_HUGEPAGE); madvise(&POOL4M, sizeof POOL4M, 23); }
#else
    (void)hp_done;
#endif
    const int ldb = 512;
    const float *b21 = B+256*512;
    packed_sums_a(A, 512, POOL.SA);
    pack_right(B, POOL.TB);
    packed256(POOL.SA[0], POOL.TB[0], POOL.p[0], POOL.TB[1]+3*PANEL, 32, POOL.x1[0]);
    packed256(POOL.SA[1], POOL.TB[1], POOL.SA[0], POOL.TB[2]+3*PANEL, 32, POOL.x1[1]);
    packed256(POOL.SA[2], POOL.TB[2], POOL.TB[0], b21+256+96, ldb, POOL.x1[2]);
    wino256(POOL.SA[3], b21+256, ldb, POOL.SA[1], POOL.TB[3]+3*PANEL, 32, POOL.x1[3]);
    packed256(POOL.SA[4], POOL.TB[3], POOL.SA[3], POOL.TB[4]+3*PANEL, 32, POOL.x1[4]);
    packed256(POOL.SA[5], POOL.TB[4], POOL.SA[2], POOL.TB[5]+3*PANEL, 32, POOL.x1[5]);
    packed256(POOL.SA[6], POOL.TB[5], POOL.TB[2], POOL.SA[2],       32, POOL.x1[6]);

    float * restrict Cr = C;
    const float * restrict P1 = POOL.SA[2], * restrict P2 = POOL.TB[2], * restrict P3 = POOL.SA[1];
    const float * restrict P4 = POOL.SA[3], * restrict P5 = POOL.p[0],  * restrict P6 = POOL.SA[0], * restrict P7 = POOL.TB[0];
    const ptrdiff_t sc = 512, q_c = 256 * sc;
    for (int i = 0; i < 256; i++) {

        const int pfc = (i + 2 < 256);

        const int pfn = (i + 1 < 256);
        for (int j = 0; j < 256; j += 32) {
            if (pfn) {
                int pf0 = CIDX(i+1,j);
                _mm_prefetch((const char *)(P1 + pf0), _MM_HINT_T0);
                _mm_prefetch((const char *)(P2 + pf0), _MM_HINT_T0);
                _mm_prefetch((const char *)(P3 + pf0), _MM_HINT_T0);
                _mm_prefetch((const char *)(P4 + pf0), _MM_HINT_T0);
                _mm_prefetch((const char *)(P5 + pf0), _MM_HINT_T0);
                _mm_prefetch((const char *)(P6 + pf0), _MM_HINT_T0);
                _mm_prefetch((const char *)(P7 + pf0), _MM_HINT_T0);
            }
            int t0 = CIDX(i,j);
            float *c0 = Cr + (size_t)i * sc + j;
            if (pfc) {
                __builtin_prefetch(c0 + 2 * sc, 1, 3);
                __builtin_prefetch(c0 + 2 * sc + 256, 1, 3);
                __builtin_prefetch(c0 + q_c + 2 * sc + 16, 1, 3);
                __builtin_prefetch(c0 + q_c + 2 * sc + 272, 1, 3);
                __builtin_prefetch(c0 + 2 * sc + 16, 1, 3);
                __builtin_prefetch(c0 + 2 * sc + 272, 1, 3);
                __builtin_prefetch(c0 + q_c + 2 * sc, 1, 3);
                __builtin_prefetch(c0 + q_c + 2 * sc + 256, 1, 3);
            }
            int t0a = t0, t0b = t0 + 8, t2a = t0 + 16, t2b = t0 + 24;
            float *c = c0, *c2 = c0 + 16;
            V p1a = _mm256_load_ps(P1 + t0a), u2a = _mm256_add_ps(p1a, _mm256_load_ps(P6 + t0a)), p5a = _mm256_load_ps(P5 + t0a);
            V p1b = _mm256_load_ps(P1 + t0b), u2b = _mm256_add_ps(p1b, _mm256_load_ps(P6 + t0b)), p5b = _mm256_load_ps(P5 + t0b);
            _mm256_storeu_ps(c,           _mm256_add_ps(p1a, _mm256_load_ps(P2 + t0a)));
            _mm256_storeu_ps(c + 8,       _mm256_add_ps(p1b, _mm256_load_ps(P2 + t0b)));
            _mm256_storeu_ps(c + 256,     _mm256_add_ps(_mm256_add_ps(u2a, p5a), (2.f*_mm256_load_ps(P3 + t0a))));
            _mm256_storeu_ps(c + 264,     _mm256_add_ps(_mm256_add_ps(u2b, p5b), (2.f*_mm256_load_ps(P3 + t0b))));
            V u3a = _mm256_add_ps(u2a, _mm256_load_ps(P7 + t0a));
            V u3b = _mm256_add_ps(u2b, _mm256_load_ps(P7 + t0b));
            _mm256_storeu_ps(c + q_c,       _mm256_sub_ps(u3a, (2.f*_mm256_load_ps(P4 + t0a))));
            _mm256_storeu_ps(c + q_c + 8,   _mm256_sub_ps(u3b, (2.f*_mm256_load_ps(P4 + t0b))));
            _mm256_storeu_ps(c + q_c + 256, _mm256_add_ps(u3a, p5a));
            _mm256_storeu_ps(c + q_c + 264, _mm256_add_ps(u3b, p5b));

            V r1a = _mm256_load_ps(P1 + t2a), x2a = _mm256_add_ps(r1a, _mm256_load_ps(P6 + t2a)), r5a = _mm256_load_ps(P5 + t2a);
            V r1b = _mm256_load_ps(P1 + t2b), x2b = _mm256_add_ps(r1b, _mm256_load_ps(P6 + t2b)), r5b = _mm256_load_ps(P5 + t2b);
            V u3c = _mm256_add_ps(x2a, _mm256_load_ps(P7 + t2a));
            V u3d = _mm256_add_ps(x2b, _mm256_load_ps(P7 + t2b));
            _mm256_storeu_ps(c2 + q_c,       _mm256_sub_ps(u3c, (2.f*_mm256_load_ps(P4 + t2a))));
            _mm256_storeu_ps(c2 + q_c + 8,   _mm256_sub_ps(u3d, (2.f*_mm256_load_ps(P4 + t2b))));
            _mm256_storeu_ps(c2 + q_c + 256, _mm256_add_ps(u3c, r5a));
            _mm256_storeu_ps(c2 + q_c + 264, _mm256_add_ps(u3d, r5b));
            _mm256_storeu_ps(c2,             _mm256_add_ps(r1a, _mm256_load_ps(P2 + t2a)));
            _mm256_storeu_ps(c2 + 8,         _mm256_add_ps(r1b, _mm256_load_ps(P2 + t2b)));
            _mm256_storeu_ps(c2 + 256,       _mm256_add_ps(_mm256_add_ps(x2a, r5a), (2.f*_mm256_load_ps(P3 + t2a))));
            _mm256_storeu_ps(c2 + 264,       _mm256_add_ps(_mm256_add_ps(x2b, r5b), (2.f*_mm256_load_ps(P3 + t2b))));
        }
    }
}

#endif

__attribute__((hot, aligned(64)))
void challenge_gemm(const float * restrict A, const float * restrict B, float * restrict C,
                    int M, int N, int K) {
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 512) | (N ^ 512) | (K ^ 512)) == 0, 1)) {
        outer512(A, B, C);
        return;
    }
#endif
    cj_n512_v6_fallback(A, B, C, M, N, K);
}


