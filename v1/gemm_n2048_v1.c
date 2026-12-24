/* SPDX-License-Identifier: MIT
 * Structural fusion upgrade by vvariahb (2026) over MIT-licensed AutoPrize #16885 (Lexovian):
 * - Eliminates S1 materialization/reload AND fuses sa_xi into top_sums_a_fuse for all 6 outer1024w calls.
 * - Eliminates T1 reload by fusing TB[0..1] packing directly into paired-row top_sums_b_fuse.
 * - Adds pre&4 fast path in outer512_p to skip redundant sa_xi passes (~26 MB L2/L3 traffic saved at N=2048).
 */
/* SPDX-License-Identifier: MIT
 * Derived from autoprize entries #11847 by tcb_dna, #16797 by saatvik-viniak, and #13562 by apullin, MIT-licensed.
 * WERR Zen 3 N=2048 L3-optimal compute upgrade by Lexovian: preserve #11847 L2/L3-optimal 2-panel TB & fused lin512s,
 * integrate zero-spill c6a-s3 compute upgrades across all 49 leaf outer512 calls (t31_impl x2, sa_s312 x2 + sa_twins,
 * sa_tail j+=256 8-chain + sa_twins, packed_sums_a 1st-loop x2 + 2nd-loop PF-ahead j+8). */
/* Derived from autoprize entries #9439/#5709/#8804/#8826/#7676/#7652/#5647/#5893/#5825/#5908/#5771/#5577 by apullin, #9058/#5821/#9129/#8290/#8230/#7829/#7360/#6991/#5892/#5762/#5635/#3515 by tcb_dna, #9018/#7572/#7550/#5700/#3673 by saatvik-viniak, #9088/#2311 by CubeJerry, #6455 by Lexovian, #6314 by antoine-olivier, #5739/#5630 by tugay, MIT-licensed.
* Use demand reads for C in strassen_finish. Prefetch study inspired by #11505 by saatvik-viniak, MIT-licensed. */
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
#define H 128
#define PAD_STRIDE 272
#define PBUF (256 * PAD_STRIDE + 208)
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
float TB[3][PBUF];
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
V v = _mm256_loadu_ps(src); if (neg) v -= _mm256_loadu_ps(neg+(I)*nz+j); \
__asm__("" : "+x"(v)); \
V b = _mm256_loadu_ps(src + H * s); if (neg) b -= _mm256_loadu_ps(neg+((I)+H)*nz+j); \
_mm256_store_ps(panel + (OFF), b); \
V u = _mm256_sub_ps(b, v); \
_mm256_store_ps(d + (OFF), u); \
_mm256_store_ps(y + (OFF), _mm256_sub_ps(v, _mm256_load_ps(y + (OFF)))); \
} while (0)
#define T31_PAIR(I, OFF, E, F, G) do { \
const float *src = x + (I) * s + j; \
V v0 = _mm256_loadu_ps(src), v1 = _mm256_loadu_ps(src + s); \
if (neg) { v0 -= _mm256_loadu_ps(neg+(I)*nz+j); v1 -= _mm256_loadu_ps(neg+((I)+1)*nz+j); } \
__asm__("" : "+x"(v0), "+x"(v1)); \
V b0 = _mm256_loadu_ps(src + H * s), b1 = _mm256_loadu_ps(src + (H + 1)*s); \
if (neg) { b0 -= _mm256_loadu_ps(neg+((I)+H)*nz+j); b1 -= _mm256_loadu_ps(neg+((I)+H+1)*nz+j); } \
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
const float * restrict x, int ld, float *restrict panel, float * restrict y, float * restrict bias, const float *restrict neg, int nz) {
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
static __attribute__((noinline, hot, aligned(16), optimize("Os"))) void prep_b_t31_save(
const float *x, int ld, float *panel, float *y, float *bias) {
t31_impl(x,ld,panel,y,bias,NULL,0);
}
static __attribute__((noinline, hot, optimize("Os"))) void sub31(
const float *x, float *panel, float *y, float *bias, const float *neg, int nz) {
t31_impl(x,272,panel,y,bias,neg,nz);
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
static __attribute__((noinline, aligned(32))) void NAME(float *out, const float *src, int ld, const float *ap, \
float *dst, float *bias, float *ydst, float *ybias ZS) { \
const float *xp=src, *xs=src+64*ld; \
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
YSTEP ZA \
"leaq (%[xp],%[step],2), %[xp]\n\t" \
"leaq (%[xs],%[step],2), %[xs]\n\t" \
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
AC(0,0) "vmovaps %%ymm0, 0(%[out])\n\t" \
AC(1,32) "vmovaps %%ymm1, 32(%[out])\n\t" \
AC(2,64) "vmovaps %%ymm2, 64(%[out])\n\t" \
AC(3,96) "vmovaps %%ymm3, 96(%[out])\n\t" \
AC(4,1088) "vmovaps %%ymm4, 1088(%[out])\n\t" \
AC(5,1120) "vmovaps %%ymm5, 1120(%[out])\n\t" \
AC(6,1152) "vmovaps %%ymm6, 1152(%[out])\n\t" \
AC(7,1184) "vmovaps %%ymm7, 1184(%[out])\n\t" \
YETA \
: [xp]"+&r"(xp),[xs]"+&r"(xs),[ap]"+&r"(ap),[d]"+&r"(d),[y]"+&r"(y),[gc]"+&r"(gc) ZR \
: [out]"r"(out),[bias]"r"(bias),[ybias]"r"(ybias),[step]"r"((ptrdiff_t)ld*4) \
: "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7", \
"ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"); \
}
PK_FIRST(first_copy,PK_COPY,PK_SEC,PK_NOTHING,"","",PK_NOTHING,Z0,Z0,Z0)
PK_FIRST(first_copy_sub,SUB_COPY,SUB_SEC,PK_NOTHING,"","",PK_NOTHING,Z1,ZADV,ZREG)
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
uint64_t gc=32; \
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
"decl %k[gc]\n\t" "jz 3f\n\t" \
"testb $3, %b[gc]\n\t" "jnz 1b\n\t" \
"addq $96, %[ap]\n\t" "jmp 1b\n\t3:\n\t" \
PK_ACC(0,0) PK_ACC(1,32) PK_ACC(2,1088) PK_ACC(3,1120) \
"vmovaps %%ymm4, 0(%[bias])\n\t" "vmovaps %%ymm5, 32(%[bias])\n\t" \
"vmovaps %%ymm6, 0(%[ybias])\n\t" "vmovaps %%ymm7, 32(%[ybias])\n\t" \
"vmovaps %%ymm0, 0(%[out])\n\t" "vmovaps %%ymm1, 32(%[out])\n\t" \
"vmovaps %%ymm2, 1088(%[out])\n\t" "vmovaps %%ymm3, 1120(%[out])\n\t" \
: [xp]"+&r"(xp),[xs]"+&r"(xs),[ap]"+&r"(ap),[d]"+&r"(d),[y]"+&r"(y),[gc]"+&r"(gc) ZR \
: [off]"r"((ptrdiff_t)(S)),[out]"r"(out+(COL)),[bias]"r"(ne_buf+(COL)),[ybias]"r"(ybias+(COL)),[step]"r"((ptrdiff_t)ld*4) \
: "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7", \
"ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"); \
} while (0)
static __attribute__((noinline, aligned(32))) void first_dual(float *out, const float *src, int ld,
const float *a, float *ydst, float *ybias) {
_Pragma("GCC unroll 1")
for (int col=0; col<32; col+=16)
D16_HALF(col,-128-12*col,PK_RAW,PK_RAW1,Z0,Z0);
}
static __attribute__((noinline, aligned(32))) void first_dual_sub(float *out, const float *src,
const float *a, float *ydst, float *ybias, const float *neg) {
const int ld = 272;
_Pragma("GCC unroll 1")
for (int col=0; col<32; col+=16) {
const float *zp = neg + col;
D16_HALF(col,-128-12*col,RAW_SUB,RAW1_SUB,ZADV,ZREG);
}
}
#undef ZADV
#undef ZOFFxs
#undef SUB_SEC
#undef RAW1_SUB
#define ZADV "addq $8320, %[zp]\n\t"
#define ZOFFxs "266240"
#define SUB_SEC(O,X,D,R) PK_RAW1(O,X,D,R) ZSUB(O,X,R,4160) PK_ST(O,X,D,R)
#define RAW1_SUB(O,X,D,R) PK_RAW1(O,X,D,R) ZSUB(O,X,R,4160)
PK_FIRST(copy_wide,SUB_COPY,SUB_SEC,PK_NOTHING,"","",PK_NOTHING,Z1,ZADV,ZREG)
static __attribute__((noinline, aligned(32))) void dual_wide(float *out, const float *src,
const float *a, float *ydst, float *ybias, const float *neg) {
const int ld = 272;
_Pragma("GCC unroll 1")
for (int col=0; col<32; col+=16) {
const float *zp = neg + col;
D16_HALF(col,-128-12*col,RAW_SUB,RAW1_SUB,ZADV,ZREG);
}
}
#undef PK_FIRST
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
static __attribute__((noinline,hot,aligned(32))) void tail_p5_t2(
float *out, const float *panel, float *py, float *bias, const float *ap) {
const float *xp=panel+32;
float *yp=py+32;
unsigned long gc=32;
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
"addq $8, %[ap]\n\t" "decl %k[gc]\n\t" "jz 2f\n\t"
"testb $3, %b[gc]\n\t" "jnz 1b\n\t"
"addq $96, %[ap]\n\t" "jmp 1b\n\t2:\n\t"
"vmovaps %%ymm8, 0(%[bias])\n\t" "vmovaps %%ymm9, 32(%[bias])\n\t"
"vmovaps %%ymm10, 64(%[bias])\n\t" "vmovaps %%ymm11, 96(%[bias])\n\t"
"vmovaps %%ymm0, 0(%[out])\n\t" "vmovaps %%ymm1, 32(%[out])\n\t"
"vmovaps %%ymm2, 64(%[out])\n\t" "vmovaps %%ymm3, 96(%[out])\n\t"
"vmovaps %%ymm4, 1088(%[out])\n\t" "vmovaps %%ymm5, 1120(%[out])\n\t"
"vmovaps %%ymm6, 1152(%[out])\n\t" "vmovaps %%ymm7, 1184(%[out])\n\t"
: [xp]"+&r"(xp),[yp]"+&r"(yp),[ap]"+&r"(ap),[gc]"+&r"(gc)
: [out]"r"(out),[bias]"r"(bias)
: "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
"ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory");
}
#undef T32_ROW
#undef T32_BIAS
#undef T32_LANE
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
"vmovaps " #BOFF "+0(%[b]), %%ymm12\n\t" "vmovaps " #BOFF "+32(%[b]), %%ymm13\n\t" \
"vaddps %%ymm13, %%ymm8, %%ymm14\n\t" "vaddps %%ymm12, %%ymm9, %%ymm15\n\t" \
FMA_I "%%ymm15, %%ymm14, %%ymm0\n\t" \
"vaddps %%ymm13, %%ymm10, %%ymm14\n\t" "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
"vmovaps " #BOFF "+64(%[b]), %%ymm12\n\t" "vmovaps " #BOFF "+96(%[b]), %%ymm13\n\t" \
FMA_I "%%ymm15, %%ymm14, %%ymm4\n\t" \
"vaddps %%ymm13, %%ymm8, %%ymm14\n\t" "vaddps %%ymm12, %%ymm9, %%ymm15\n\t" \
FMA_I "%%ymm15, %%ymm14, %%ymm1\n\t" \
"vaddps %%ymm13, %%ymm10, %%ymm14\n\t" "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
"vbroadcastss 0+" #OFF "(%[a]), %%ymm12\n\t" "vbroadcastss 32+" #OFF "(%[a]), %%ymm13\n\t" \
FMA_I "%%ymm15, %%ymm14, %%ymm5\n\t" \
"vmovaps " #BOFF "+-64(%[b]), %%ymm14\n\t" "vmovaps " #BOFF "+-32(%[b]), %%ymm15\n\t" \
FMA_I "%%ymm14, %%ymm12, %%ymm2\n\t" FMA_I "%%ymm14, %%ymm13, %%ymm6\n\t" \
FMA_I "%%ymm15, %%ymm12, %%ymm3\n\t" FMA_I "%%ymm15, %%ymm13, %%ymm7\n\t" \
"vmovaps " #BOFF "+-128(%[b]), %%ymm14\n\t" "vmovaps " #BOFF "+-96(%[b]), %%ymm15\n\t" \
FMA_I "%%ymm14, %%ymm12, %%ymm0\n\t" FMA_I "%%ymm14, %%ymm13, %%ymm4\n\t" \
FMA_I "%%ymm15, %%ymm12, %%ymm1\n\t" FMA_I "%%ymm15, %%ymm13, %%ymm5\n\t" \
"vmovaps " #BOFF "+256(%[b]), %%ymm12\n\t" "vmovaps " #BOFF "+288(%[b]), %%ymm13\n\t" \
"vaddps %%ymm13, %%ymm8, %%ymm14\n\t" "vaddps %%ymm12, %%ymm9, %%ymm15\n\t" \
FMA_I "%%ymm15, %%ymm14, %%ymm2\n\t" \
"vaddps %%ymm13, %%ymm10, %%ymm14\n\t" "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
"vmovaps " #BOFF "+320(%[b]), %%ymm12\n\t" "vmovaps " #BOFF "+352(%[b]), %%ymm13\n\t" \
FMA_I "%%ymm15, %%ymm14, %%ymm6\n\t" \
"vaddps %%ymm13, %%ymm8, %%ymm14\n\t" "vaddps %%ymm12, %%ymm9, %%ymm15\n\t" \
FMA_I "%%ymm15, %%ymm14, %%ymm3\n\t" \
"vaddps %%ymm13, %%ymm10, %%ymm14\n\t" "vaddps %%ymm12, %%ymm11, %%ymm15\n\t" \
"vbroadcastss 4+" #OFF "(%[a]), %%ymm12\n\t" \
"vbroadcastss 96+" #NOFF "(%[a]), %%ymm10\n\t" \
FMA_I "%%ymm15, %%ymm14, %%ymm7\n\t" \
"vbroadcastss 68+" #NOFF "(%[a]), %%ymm9\n\t" \
"vbroadcastss 36+" #OFF "(%[a]), %%ymm13\n\t" \
"vmovaps " #BOFF "+160(%[b]), %%ymm15\n\t" \
"vmovaps " #BOFF "+128(%[b]), %%ymm14\n\t" \
FMA_I "%%ymm14, %%ymm12, %%ymm0\n\t" FMA_I "%%ymm14, %%ymm13, %%ymm4\n\t" \
FMA_I "%%ymm15, %%ymm12, %%ymm1\n\t" FMA_I "%%ymm15, %%ymm13, %%ymm5\n\t" \
"vmovaps " #BOFF "+192(%[b]), %%ymm14\n\t" \
"vbroadcastss 100+" #NOFF "(%[a]), %%ymm11\n\t" \
FMA_I "%%ymm14, %%ymm12, %%ymm2\n\t" FMA_I "%%ymm14, %%ymm13, %%ymm6\n\t" \
"vmovaps " #BOFF "+224(%[b]), %%ymm15\n\t" \
FMA_I "%%ymm15, %%ymm12, %%ymm3\n\t" FMA_I "%%ymm15, %%ymm13, %%ymm7\n\t" \
"vbroadcastss 64+" #NOFF "(%[a]), %%ymm8\n\t" \
TAIL
#define SP512_4GRPR_BLOCK \
SP512_GRPR( -512, 0, 8, "") \
SP512_GRPR(    0, 8, 16, "") \
SP512_GRPR(  512, 16, 24, "") \
SP512_GRPR( 1024, 24, 128, "decq %[gc]\n\t" "leaq 2048(%[b]), %[b]\n\t" "leaq 128(%[a]), %[a]\n\t")
#define NEXT_XI "vbroadcastss 8(%[x]), %%ymm14\n\t" "vbroadcastss 12(%[x]), %%ymm15\n\t"
#define SP512_V6_CORE(PF_CD, NEXT) \
"vbroadcastss 0(%[x]), %%ymm14\n\t" "vbroadcastss 4(%[x]), %%ymm15\n\t" \
"vbroadcastss 64(%[a]), %%ymm8\n\t" "vbroadcastss 68(%[a]), %%ymm9\n\t" \
"vbroadcastss 96(%[a]), %%ymm10\n\t" "vbroadcastss 100(%[a]), %%ymm11\n\t" \
".p2align 5\n\t" "1:\n\t" \
"vmovaps 0(%[ne]), %%ymm12\n\t" "vmovaps 32(%[ne]), %%ymm13\n\t" \
"movq $8, %[gc]\n\t" \
PF_CD \
INIT8_512 \
".p2align 5\n\t" "2:\n\t" \
SP512_4GRPR_BLOCK \
"jnz 2b\n\t" \
NEXT \
"addq $8, %[x]\n\t" \
"subq $16384, %[b]\n\t"
#define PF5_W1 "prefetchw 0(%[c])\n\t" "prefetchw 64(%[c])\n\t" "prefetchw 1088(%[c])\n\t" "prefetchw 1152(%[c])\n\t"
#define PF5_T0 "prefetcht0 0(%[c])\n\t" "prefetcht0 64(%[c])\n\t" "prefetcht0 1088(%[c])\n\t" "prefetcht0 1152(%[c])\n\t"
#define PF5_W12 PF5_T0 "prefetcht0 0(%[d])\n\t" "prefetcht0 64(%[d])\n\t" "prefetcht0 1088(%[d])\n\t" "prefetcht0 1152(%[d])\n\t"
#define DEF_P512_1(NAME, PF_CD, EPI) \
static __attribute__((noinline, hot, aligned(64))) void NAME(const float *B, const float *ne, float *C, const float *next, int ldb, const float *a, const float *x, unsigned long ic) { \
unsigned long gc = 0; \
const float *b = B + 160; \
float *c = C; \
const float *pf = next ? next : B; \
unsigned long pfstep = next ? (unsigned long)ldb * 4 : 0; \
__asm__ __volatile__( \
SP512_V6_CORE(PF_CD, NEXT_XI) \
EPI \
"addq $2176, %[c]\n\t" \
"decq %[ic]\n\t" "jnz 1b\n\t" \
: [ic]"+&r"(ic), [b]"+&r"(b), [x]"+&r"(x), [c]"+&r"(c), [a]"+&r"(a), [pf]"+&r"(pf), [gc]"+&r"(gc) \
: [ne]"r"(ne), [pfstep]"r"(pfstep) \
: "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7", \
"ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"); \
}
#define DEF_P512_2(NAME, PF_CD, EPI, AL) \
static __attribute__((noinline, hot, aligned(AL))) void NAME(const float *B, const float *ne, float *C, float *D, const float *next, int ldb) { \
unsigned long ic = 64, gc = 0; \
const float *x = xi, *a = A_str2, *b = B + 160; \
float *c = C, *d = D; \
const float *pf = next ? next : B; \
unsigned long pfstep = next ? (unsigned long)ldb * 4 : 0; \
__asm__ __volatile__( \
SP512_V6_CORE(PF_CD, "") \
EPI "vbroadcastss 0(%[x]), %%ymm14\n\t" "vbroadcastss 4(%[x]), %%ymm15\n\t" \
"addq $2176, %[c]\n\t" "addq $2176, %[d]\n\t" \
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
#define EPI5_ALL(E) E(0, 0) E(1, 32) E(4, 1088) E(5, 1120) E(2, 64) E(3, 96) E(6, 1152) E(7, 1184)
#define EPI5_ADD1 EPI5_ALL(E5_ADDC) EPI5_ALL(E5_ST1)
#define U3_PAIR(R,O,S,P) \
"vmovaps " #O "+512(%[d]), %%ymm12\n\t" "vmovaps " #P "+512(%[d]), %%ymm13\n\t" \
"vaddps %%ymm12, %%ymm" #R ", %%ymm14\n\t" "vaddps %%ymm13, %%ymm" #S ", %%ymm15\n\t" \
E5_ADDD(R,O) E5_ADDD(S,P) \
"vmovaps %%ymm14, " #O "+512(%[c])\n\t" "vmovaps %%ymm15, " #P "+512(%[c])\n\t" \
E5_STD(R,O) E5_STD(S,P) \
"vaddps %%ymm12, %%ymm" #R ", %%ymm" #R "\n\t" "vaddps %%ymm13, %%ymm" #S ", %%ymm" #S "\n\t" \
"vmovaps %%ymm" #R ", " #O "+512(%[d])\n\t" "vmovaps %%ymm" #S ", " #P "+512(%[d])\n\t"
#define EPI_U3 EPI5_ALL(E5_ADDC) U3_PAIR(0,0,1,32) U3_PAIR(4,1088,5,1120) U3_PAIR(2,64,3,96) U3_PAIR(6,1152,7,1184)
#define PF_U3 PF5_W12 \
"prefetcht0 512(%[d])\n\t" "prefetcht0 576(%[d])\n\t" "prefetcht0 1600(%[d])\n\t" "prefetcht0 1664(%[d])\n\t" \
"prefetchw 512(%[c])\n\t" "prefetchw 576(%[c])\n\t" "prefetchw 1600(%[c])\n\t" "prefetchw 1664(%[c])\n\t"
DEF_P512_2(p128_u3, PF_U3, EPI_U3, 64)
DEF_P512_1(p128_store, PF5_W1, EPI5_ALL(E5_ST1))
DEF_P512_1(p128_add, PF5_T0, EPI5_ADD1)
#undef FMA_I
#undef INIT8_512
#define SAQ (H * H + 272)
_Static_assert(3*SAQ + H*H + 32 <= PBUF, "packed panel guard");
_Static_assert(sizeof POOL <= sizeof POOL4M._hp, "hugepage storage");
static inline void sa_finish(float *dst, V a, V b) {
V t = _mm256_add_ps(a,b);
__m128 l = _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t,1));
_mm_storel_pi((__m64 *)dst, _mm_add_ps(_mm_shuffle_ps(l,l,0x88),_mm_shuffle_ps(l,l,0xdd)));
}
static inline V sa_dot(V a, V b, V c) {
return _mm256_fmadd_ps(_mm256_shuffle_ps(a,b,0x88),_mm256_shuffle_ps(a,b,0xdd),c);
}
static __attribute__((noinline,hot,optimize("Os"))) void sa_xi(const float *a, float *corr) {
for (int r=0;r<H;r+=2) {
V p=_mm256_setzero_ps(),q=p;
for (int j=r*H+16;j<(r+2)*H;j+=64) {
p=sa_dot(_mm256_load_ps(a+j),_mm256_load_ps(a+j+8),p);
q=sa_dot(_mm256_load_ps(a+j+32),_mm256_load_ps(a+j+40),q);
}
sa_finish(corr+r,p,q);
}
}
static inline void sa_twins(float *dst, float *other, V p, V q) {
__m128 a = _mm_add_ps(_mm256_castps256_ps128(p), _mm256_extractf128_ps(p,1));
__m128 b = _mm_add_ps(_mm256_castps256_ps128(q), _mm256_extractf128_ps(q,1));
__m128 sums = _mm_add_ps(_mm_shuffle_ps(a,b,0x88),_mm_shuffle_ps(a,b,0xdd));
_mm_storel_pi((__m64 *)dst,sums);
_mm_storeh_pi((__m64 *)other,sums);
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
const float *next_b, int next_lb, const float *p1xi, const float *neg, int nz) {
float *a11 = A, *a12 = A + SAQ;
float *a21 = A + 2*SAQ, *a22 = a21 + SAQ;
const float *b11 = B, *b12 = B + H, *b21 = B + H * lb;
float *c11 = C, *c12 = C + H, *c21 = C + H * PAD_STRIDE + 96, *c22 = c21 + H;
for (int j = H - 32; j >= 0; j -= 32) {
float *py = Y[j / 32], *pny = ny[j / 32];
if (neg) {
if(nz==528) first_copy_sub(c11+j,b11+j,lb,a11,py,pny,NULL,NULL,neg+j);
else copy_wide(c11+j,b11+j,lb,a11,py,pny,NULL,NULL,neg+j);
} else first_copy(c11+j, b11+j, lb, a11, py, pny, NULL, NULL);
p128_store(py, pny, c11 + j + 2*PAD_STRIDE, j ? b11 + j - 32 : b12 + H - 32, lb, a11+2*H, p1xi+2, 63);
}
sa_s312(a11, a21, a22);
for (int j = H - 32; j >= 0; j -= 32) {
if(neg) sub31(b12+j,POOL.saved22[j/32],Y[j/32],ny[j/32],neg+H+j,nz);
else prep_b_t31_save(b12 + j, lb, POOL.saved22[j/32], Y[j / 32], ny[j / 32]);
p128_store(Bp, ne_buf, c21 + j, j > 0 ? b12 + j - 32 : Y[0], j > 0 ? lb : 32, a21, POOL.x7, 64);
}
for (int j = 0; j < H; j += 32) {
p128_store(Y[j/32], ny[j/32], c22+j, POOL.saved22[j/32], 32, a11, POOL.x3, 63);
tail_p5_t2(c22+j+126*PAD_STRIDE, POOL.saved22[j/32], Y[j/32], ny[j/32], a11+126*H);
}
for (int j = H-32; j>=0; j-=32) {
p128_u3(Y[j/32], ny[j/32], c11+j, c21+j,
j ? Y[j/32-1] : a12, 32);
}
sa_tail(a12);
for (int j = 0; j<H; j+=32) {
float *panel = POOL.saved22[j/32];
p128_add(panel, panel+H*32, c12+j,
j<96 ? POOL.saved22[j/32+1] : b21, j<96 ? 32 : lb, A_str2, xi, 64);
}
for (int j = 0; j<H; j+=32) {
if (neg) {
if(nz==528) first_dual_sub(c11+j,b21+j,a12,Y[j/32],ny[j/32],neg+H*528+j);
else dual_wide(c11+j,b21+j,a12,Y[j/32],ny[j/32],neg+H*1040+j);
} else first_dual(c11+j, b21+j, lb, a12, Y[j/32], ny[j/32]);
p128_add(Bp, ne_buf, c11 + j + 2*PAD_STRIDE, j + 32 < H ? b21 + j + 32 : Y[3], j + 32 < H ? lb : 32, a12+2*H, POOL.x2+2, 63);
}
for (int j = H - 32; j >= 0; j -= 32) {
p128_add(Y[j / 32], ny[j / 32], c21 + j, j > 0 ? Y[j / 32 - 1] : next_b, j > 0 ? 32 : next_lb, a22, POOL.x4, 64);
}
}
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
#define LD1 528
#define LD2 1040
static __attribute__((noinline, noclone, aligned(32))) void cmb512_store(float * restrict C, int ldc, int start, int stop) {
float * restrict Cr = C;
const float * restrict P1 = POOL.SA[2], * restrict P2 = POOL.TB[2], * restrict P3 = POOL.SA[1];
const float * restrict P4 = POOL.SA[3], * restrict P5 = POOL.p[0],  * restrict P6 = POOL.SA[0], * restrict P7 = POOL.TB[0];
const ptrdiff_t sc = ldc, q_c = (ptrdiff_t)256 * sc;
for (int i = start; i < stop; ++i) {
int base = i * PAD_STRIDE + (i >= 128 ? 96 : 0);
int nb = (i + 1) * PAD_STRIDE + ((i + 1) >= 128 ? 96 : 0);
const int pfn = (i + 1 < 256);
for (int j = 0; j < 256; j += 32) {
if (pfn) {
int pf0 = nb + j;
_mm_prefetch((const char *)(P1 + pf0), _MM_HINT_T0);
_mm_prefetch((const char *)(P2 + pf0), _MM_HINT_T0);
_mm_prefetch((const char *)(P3 + pf0), _MM_HINT_T0);
_mm_prefetch((const char *)(P4 + pf0), _MM_HINT_T0);
_mm_prefetch((const char *)(P5 + pf0), _MM_HINT_T0);
_mm_prefetch((const char *)(P6 + pf0), _MM_HINT_T0);
_mm_prefetch((const char *)(P7 + pf0), _MM_HINT_T0);
}
int t0 = base + j;
float *c0 = Cr + (size_t)(i - start) * sc + j;
#define CMB_STAG8(k) do { \
int t = t0 + (k), t2 = t0 + 16 + (k); \
float *c = c0 + (k), *c2 = c0 + 16 + (k); \
V p1 = _mm256_load_ps(P1 + t); \
V u2 = _mm256_add_ps(p1, _mm256_load_ps(P6 + t)); \
V p5 = _mm256_load_ps(P5 + t); \
_mm256_storeu_ps(c,       _mm256_add_ps(p1, _mm256_load_ps(P2 + t))); \
_mm256_storeu_ps(c + 256, _mm256_add_ps(_mm256_add_ps(u2, p5), (_mm256_load_ps(P3 + t)*2.f))); \
V r1 = _mm256_load_ps(P1 + t2); \
V x2 = _mm256_add_ps(r1, _mm256_load_ps(P6 + t2)); \
V r5 = _mm256_load_ps(P5 + t2); \
V u3b = _mm256_add_ps(x2, _mm256_load_ps(P7 + t2)); \
_mm256_storeu_ps(c2 + q_c,       _mm256_sub_ps(u3b, (_mm256_load_ps(P4 + t2)))); \
_mm256_storeu_ps(c2 + q_c + 256, _mm256_add_ps(u3b, r5)); \
_mm256_storeu_ps(c2,       _mm256_add_ps(r1, _mm256_load_ps(P2 + t2))); \
_mm256_storeu_ps(c2 + 256, _mm256_add_ps(_mm256_add_ps(x2, r5), (_mm256_load_ps(P3 + t2)*2.f))); \
V u3a = _mm256_add_ps(u2, _mm256_load_ps(P7 + t)); \
_mm256_storeu_ps(c + q_c,       _mm256_sub_ps(u3a, (_mm256_load_ps(P4 + t)))); \
_mm256_storeu_ps(c + q_c + 256, _mm256_add_ps(u3a, p5)); \
} while (0)
_Pragma("GCC unroll 2")
for (int lane = 0; lane < 16; lane += 8) CMB_STAG8(lane);
#undef CMB_STAG8
}
}
}
static __attribute__((noinline, noclone, hot, aligned(32))) void pack_b(
float *restrict R, float (*restrict S)[PBUF], const float *restrict X, int ld) {
const ptrdiff_t s = ld, q = (ptrdiff_t)256 * s;
for (int i = 0; i < 256; i++) {
const float *x11 = X + (size_t)i * s, *x12 = x11 + 256, *x21 = x11 + q, *x22 = x21 + 256;
float *s1 = S[0] + i * PAD_STRIDE, *s2 = S[1] + i * PAD_STRIDE;
const int pfr = (i + 1 < 256);
for (int j = 0; j < 256; j += 16) {
if (pfr) {
_mm_prefetch((const char *)(x11 + s + j), _MM_HINT_T0);
_mm_prefetch((const char *)(x12 + s + j), _MM_HINT_T0);
if (R) _mm_prefetch((const char *)(x21 + s + j), _MM_HINT_T0);
_mm_prefetch((const char *)(x22 + s + j), _MM_HINT_T0);
}
for (int o = 0; o < 16; o += 8) {
int jo = j + o;
V a11 = _mm256_loadu_ps(x11 + jo), a12 = _mm256_loadu_ps(x12 + jo);
V a21 = _mm256_loadu_ps(x21 + jo), a22 = _mm256_loadu_ps(x22 + jo);
if (R) {
float *r = R + i*LD1 + jo;
_mm256_store_ps(r, a11);
_mm256_store_ps(r + 256*LD1, a21);
_mm256_store_ps(r + 256*LD1 + 256, a22);
}
{
V t1 = _mm256_sub_ps(a12, a11), t2 = _mm256_sub_ps(a22, t1);
_mm256_store_ps(s1 + jo, t1);
_mm256_store_ps(s2 + jo, t2);
}
}
}
}
}
static int hp_done;
static __attribute__((noinline, noclone)) void outer512_p(const float *A, int lda, const float *B, int ldb, float *C, int pre) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
if (!hp_done) {
hp_done = 1;
madvise(&POOL4M, sizeof POOL4M, MADV_HUGEPAGE);
madvise(&POOL4M, sizeof POOL4M, 23);
madvise(&POOL4M, sizeof POOL4M, 25);
}
#else
(void)hp_done;
#endif
const float *b21 = B + (size_t)ldb * 256, *b22 = b21 + 256;
if (!(pre & 2)) pack_b(NULL, POOL.TB, B, ldb);
if (!(pre & 1)) packed_sums_a(A, lda, POOL.SA);
else if (!(pre & 4)) {
for (int k = 0; k < 7; ++k) sa_xi(POOL.SA[k], POOL.x1[k]);
}
wino256(POOL.SA[0], POOL.TB[0], 272, POOL.p[0],  POOL.TB[1] + 96, 272, POOL.x1[0],NULL,0);
wino256(POOL.SA[1], POOL.TB[1], 272, POOL.SA[0], POOL.TB[1] + 96, 272, POOL.x1[1],NULL,0);
wino256(POOL.SA[2], POOL.TB[1], 272, POOL.TB[0], b22 + 96,        ldb, POOL.x1[2],B,ldb);
wino256(POOL.SA[3], b22,        ldb, POOL.SA[1], POOL.TB[1] + 96, 272, POOL.x1[3],NULL,0);
wino256(POOL.SA[4], POOL.TB[1], 272, POOL.SA[3], B + 96,          ldb, POOL.x1[4],b21,ldb);
wino256(POOL.SA[5], B,          ldb, POOL.SA[2], b21 + 96,        ldb, POOL.x1[5],NULL,0);
wino256(POOL.SA[6], b21,        ldb, POOL.TB[2], POOL.SA[2],      272, POOL.x1[6],NULL,0);
if (C) cmb512_store(C, LD1, 0, 256);
}
static __attribute__((noinline, noclone)) void outer512(const float *A, int lda, const float *B, int ldb, float *C) { outer512_p(A, lda, B, ldb, C, 0); }
#define Q1 (512 * LD1 + 144)
#define Q2 (1024 * LD2 + 144)
static union { float f[9][Q1]; char _hp[10485760]; } TOP1 __attribute__((aligned(2097152)));
static union { float f[8][Q2]; char _hp[35651584]; } TOP2 __attribute__((aligned(2097152)));
static int hp_top;
static __attribute__((always_inline)) inline void top_sums_impl(const float * restrict X, int ld, int h, float * restrict S1, float * restrict S2, float * restrict S3, float * restrict S4, int bside, int nt) {
const V half = _mm256_set1_ps(0.5f);
const ptrdiff_t s = ld;
const size_t ldo = nt ? LD2 : LD1;
for (int i = 0; i < h; i++) {
const float *x11 = X + (size_t)i * s, *x12 = x11 + h, *x21 = x11 + (size_t)h * s, *x22 = x21 + h;
size_t o = (size_t)i * ldo;
float *s1 = S1 + o, *s2 = S2 + o, *s3 = S3 + o, *s4 = S4 + o;
const int pfr = (i + 3 < h);
for (int j = 0; j < h; j += 16) {
if (pfr) {
_mm_prefetch((const char *)(x11 + s * 3 + j), _MM_HINT_T1);
_mm_prefetch((const char *)(x12 + s * 3 + j), _MM_HINT_T1);
_mm_prefetch((const char *)(x21 + s * 3 + j), _MM_HINT_T1);
_mm_prefetch((const char *)(x22 + s * 3 + j), _MM_HINT_T1);
}
_Pragma("GCC unroll 1")
for (int k = 0; k < 16; k += 8) {
int jk = j + k;
V a11 = _mm256_loadu_ps(x11 + jk), a12 = _mm256_loadu_ps(x12 + jk);
V a21 = _mm256_loadu_ps(x21 + jk), a22 = _mm256_loadu_ps(x22 + jk);
V r1, r2, r3, r4;
if (!bside) {
r1 = _mm256_add_ps(a21, a22); r2 = _mm256_sub_ps(r1, a11);
r3 = _mm256_sub_ps(a11, a21); r4 = _mm256_mul_ps(_mm256_sub_ps(a12, r2), half);
} else {
r1 = _mm256_sub_ps(a12, a11); r2 = _mm256_sub_ps(a22, r1);
r3 = _mm256_sub_ps(a22, a12); r4 = _mm256_mul_ps(_mm256_sub_ps(r2, a21), half);
}
if (nt) { _mm256_stream_ps(s1 + jk, r1); _mm256_stream_ps(s2 + jk, r2); _mm256_stream_ps(s3 + jk, r3); _mm256_stream_ps(s4 + jk, r4); }
else    { _mm256_store_ps(s1 + jk, r1);  _mm256_store_ps(s2 + jk, r2);  _mm256_store_ps(s3 + jk, r3);  _mm256_store_ps(s4 + jk, r4); }
}
}
}
if (nt) _mm_sfence();
}
static __attribute__((noinline, noclone, aligned(16), optimize("Os"))) void top_sums(const float * restrict X, int ld, int h, float * restrict S1, float * restrict S2, float * restrict S3, float * restrict S4, int bside) {
if (!bside) top_sums_impl(X, ld, h, S1, S2, S3, S4, 0, 0);
else        top_sums_impl(X, ld, h, S1, S2, S3, S4, 1, 0);
}
static __attribute__((noinline, noclone, aligned(16), optimize("O3"))) void top_sums_nt(const float * restrict X, int ld, int h, float * restrict S1, float * restrict S2, float * restrict S3, float * restrict S4, int bside) {
if (!bside) top_sums_impl(X, ld, h, S1, S2, S3, S4, 0, 1);
else        top_sums_impl(X, ld, h, S1, S2, S3, S4, 1, 1);
}
static inline __attribute__((always_inline)) V p7_vec(int bot, int right, int t) {
V q1 = _mm256_load_ps(POOL.SA[2] + t);
if (!bot && !right) return q1 + _mm256_load_ps(POOL.TB[2] + t);
V u2 = q1 + _mm256_load_ps(POOL.SA[0] + t);
if (!bot) return (u2 + _mm256_load_ps(POOL.p[0] + t)) + 2.f * _mm256_load_ps(POOL.SA[1] + t);
V u3 = u2 + _mm256_load_ps(POOL.TB[0] + t);
if (!right) return u3 - _mm256_load_ps(POOL.SA[3] + t);
return u3 + _mm256_load_ps(POOL.p[0] + t);
}
static inline __attribute__((always_inline)) void combine_quarter(int r, int bot, int right, int add, float * restrict C, int ldc, const float * restrict P1, const float * restrict P2, const float * restrict P3,
const float * restrict P4, const float * restrict P5, const float * restrict P6) {
const int h = 512, row = r + bot * 256, col = right * 256;
const int base = r * PAD_STRIDE + (r >= 128 ? 96 : 0);
const int nb = (r+1) * PAD_STRIDE + (r+1 >= 128 ? 96 : 0);
float *c11 = C + (size_t)row * ldc + col, *c12 = c11 + h;
float *c21 = c11 + (size_t)h * ldc, *c22 = c21 + h;
size_t o = (size_t)row * LD1 + col;
const int pfc = row + 1 < h;
for (int j = 0; j < 256; j += 16) {
if (r < 255) {
int t = nb + j;
if (!bot && !right) {
__builtin_prefetch(POOL.SA[2] + t, 0, 3);
__builtin_prefetch(POOL.TB[2] + t, 0, 3);
} else if (!bot) {
__builtin_prefetch(POOL.SA[0] + t, 0, 3);
__builtin_prefetch(POOL.p[0] + t, 0, 3);
__builtin_prefetch(POOL.SA[1] + t, 0, 3);
} else if (!right) {
__builtin_prefetch(POOL.TB[0] + t, 0, 3);
__builtin_prefetch(POOL.SA[3] + t, 0, 3);
}
}
if (pfc || col + j + 64 < h) {
size_t pm = o + j + 64;
__builtin_prefetch(P1 + pm, 0, 3); __builtin_prefetch(P2 + pm, 0, 3); __builtin_prefetch(P3 + pm, 0, 3);
__builtin_prefetch(P4 + pm, 0, 3); __builtin_prefetch(P5 + pm, 0, 3); __builtin_prefetch(P6 + pm, 0, 3);
}
if (pfc) {
__builtin_prefetch(c11 + ldc + j, 0, 3); __builtin_prefetch(c12 + ldc + j, 0, 3);
__builtin_prefetch(c21 + ldc + j, 0, 3); __builtin_prefetch(c22 + ldc + j, 0, 3);
}
_Pragma("GCC unroll 1")
for (int k = 0; k < 16; k += 8) {
int jk = j + k;
V p1 = _mm256_load_ps(P1 + o + jk);
V u2 = _mm256_add_ps(p1, _mm256_load_ps(P6 + o + jk));
V p5 = _mm256_load_ps(P5 + o + jk);
V u3 = _mm256_add_ps(u2, p7_vec(bot, right, base + jk));
V p3 = _mm256_load_ps(P3 + o + jk); p3 = _mm256_add_ps(p3, p3);
V p4 = _mm256_load_ps(P4 + o + jk); p4 = _mm256_add_ps(p4, p4);
V o1 = _mm256_add_ps(p1, _mm256_load_ps(P2 + o + jk));
V o2 = _mm256_add_ps(_mm256_add_ps(u2, p5), p3);
V o3 = _mm256_sub_ps(u3, p4);
V o4 = _mm256_add_ps(u3, p5);
if (add) {
o1 += _mm256_loadu_ps(c11 + jk + 1024);
o2 += _mm256_loadu_ps(c12 + jk + 1024);
o3 += _mm256_loadu_ps(c21 + jk + 1024);
o4 += _mm256_loadu_ps(c22 + jk + 1024);
}
_mm256_storeu_ps(c11 + jk, o1);
_mm256_storeu_ps(c12 + jk, o2);
_mm256_storeu_ps(c21 + jk, o3);
_mm256_storeu_ps(c22 + jk, o4);
}
}
}
static __attribute__((noinline, noclone, aligned(32), optimize("Os"))) void top_combine(int add, float * restrict C, int ldc, const float * restrict P1, const float * restrict P2, const float * restrict P3,
const float * restrict P4, const float * restrict P5, const float * restrict P6) {
for (int ib = 0; ib < 256; ib += 8) {
for (int r = ib; r < ib + 8; ++r) {
combine_quarter(r, 0, 0, add, C, ldc, P1, P2, P3, P4, P5, P6);
combine_quarter(r, 0, 1, add, C, ldc, P1, P2, P3, P4, P5, P6);
}
for (int r = ib; r < ib + 8; ++r) {
combine_quarter(r, 1, 0, add, C, ldc, P1, P2, P3, P4, P5, P6);
combine_quarter(r, 1, 1, add, C, ldc, P1, P2, P3, P4, P5, P6);
}
}
}
#undef Y
#define LS_OP(x, y) (SUB ? _mm256_sub_ps((x), (y)) : _mm256_add_ps((x), (y)))
#define LS_BODY(SUB, BS) \
for (int i = 0; i < 256; i++) { \
const float *x0 = X + (size_t)i * ldx, *y0 = Y + (size_t)i * ldy; \
const size_t dx = (size_t)256 * ldx, dy = (size_t)256 * ldy; \
float *r0 = R + (size_t)i * LD1; \
float *s1 = S[0] + i * PAD_STRIDE, *s2 = S[1] + i * PAD_STRIDE; \
for (int j = 0; j < 256; j += 8) { \
V q0 = LS_OP(_mm256_loadu_ps(x0 + j), _mm256_loadu_ps(y0 + j)); \
V q1 = LS_OP(_mm256_loadu_ps(x0 + j + 256), _mm256_loadu_ps(y0 + j + 256)); \
V q2 = LS_OP(_mm256_loadu_ps(x0 + dx + j), _mm256_loadu_ps(y0 + dy + j)); \
V q3 = LS_OP(_mm256_loadu_ps(x0 + dx + j + 256), _mm256_loadu_ps(y0 + dy + j + 256)); \
if (!(BS)) { \
put_sa(S,sa_base(i,j)+4*(j&63),q0,q1,q2,q3); \
} else { \
_mm256_store_ps(r0 + j, q0); \
_mm256_store_ps(r0 + (size_t)256 * LD1 + j + 256, q3); \
_mm256_store_ps(r0 + (size_t)256 * LD1 + j, q2); \
V t1 = _mm256_sub_ps(q1, q0), t2 = _mm256_sub_ps(q3, t1); \
_mm256_store_ps(s1 + j, t1); _mm256_store_ps(s2 + j, t2); \
} \
} \
}
static __attribute__((noinline, aligned(16))) void lin512s(float * restrict R, float (* restrict S)[PBUF], const float * restrict X, int ldx, const float * restrict Y, int ldy, int sub, int bside) {
if (sub) {
if (bside) {
#define SUB 1
LS_BODY(1, 1)
#undef SUB
} else {
#define SUB 1
LS_BODY(1, 0)
#undef SUB
}
} else {
if (bside) {
#define SUB 0
LS_BODY(0, 1)
#undef SUB
} else {
#define SUB 0
LS_BODY(0, 0)
#undef SUB
}
}
}
static __attribute__((noinline, noclone, aligned(64), optimize("Os"))) void strassen_finish(float * restrict C, int ldc, const float * restrict P1, const float * restrict P2, const float * restrict P3,
const float * restrict P4, const float * restrict P5, const float * restrict P6, const float * restrict P7,
const float * restrict Xa, const float * restrict Xb) {
const size_t RD = (size_t)1024 * ldc;
for (int i = 0; i < 512; i++) {
float *c11 = C + (size_t)i * ldc, *c12 = c11 + 512, *c21 = c11 + (size_t)512 * ldc, *c22 = c21 + 512;
size_t o = (size_t)i * LD1;
const int pfc = (i < 511);
#define FB(ptr, val, xo) do { V p6_ = (val); float *q_ = (ptr) + jk; \
V p5_ = _mm256_loadu_ps(q_ + RD - 1024), u2_ = _mm256_add_ps(p6_, _mm256_loadu_ps(q_)), u3_ = _mm256_add_ps(u2_, _mm256_loadu_ps(q_ + RD)); \
V xa_ = _mm256_load_ps(Xa + (xo) + jk); xa_ = _mm256_add_ps(xa_, xa_); \
V xb_ = _mm256_load_ps(Xb + (xo) + jk); xb_ = _mm256_add_ps(xb_, xb_); \
_mm256_storeu_ps(q_ + RD - 1024, _mm256_sub_ps(u3_, xa_)); \
_mm256_storeu_ps(q_ + RD, _mm256_add_ps(u3_, p5_)); \
_mm256_storeu_ps(q_, _mm256_add_ps(_mm256_add_ps(u2_, p5_), xb_)); } while (0)
const size_t xb = (size_t)i * LD2;
for (int j = 0; j < 512; j += 16) {
if (pfc || j < 384) { size_t pm = o + j + 128; __builtin_prefetch(P1 + pm, 0, 3); __builtin_prefetch(P4 + pm, 0, 3); __builtin_prefetch(P5 + pm, 0, 3); __builtin_prefetch(P7 + pm, 0, 3); }
if (pfc || j < 384) {
size_t far = xb + j + 128;
__builtin_prefetch(Xa + far, 0, 3);
__builtin_prefetch(Xb + far, 0, 3);
}
_Pragma("GCC unroll 1")
for (int k = 0; k < 16; k += 8) {
int jk = j + k;
V m1 = _mm256_load_ps(P1 + o + jk);
V m4 = _mm256_load_ps(P4 + o + jk);
V m5 = _mm256_load_ps(P5 + o + jk);
V m7 = _mm256_load_ps(P7 + o + jk);
FB(c11, ((m1 + m4) - m5) + m7, xb);
}
}
for (int j = 0; j < 512; j += 16) {
if (pfc || j < 384) { size_t pm = o + j + 128; __builtin_prefetch(P3 + pm, 0, 3); }
if (pfc || j < 384) {
size_t far = xb + 512 + j + 128;
__builtin_prefetch(Xa + far, 0, 3);
__builtin_prefetch(Xb + far, 0, 3);
}
_Pragma("GCC unroll 1")
for (int k = 0; k < 16; k += 8) {
int jk = j + k;
V m3 = _mm256_load_ps(P3 + o + jk);
V m5 = _mm256_load_ps(P5 + o + jk);
FB(c12, m3 + m5, xb + 512);
}
}
for (int j = 0; j < 512; j += 16) {
if (pfc || j < 384) { size_t pm = o + j + 128; __builtin_prefetch(P2 + pm, 0, 3); }
if (pfc || j < 384) {
size_t far = xb + (size_t)512 * LD2 + j + 128;
__builtin_prefetch(Xa + far, 0, 3);
__builtin_prefetch(Xb + far, 0, 3);
}
_Pragma("GCC unroll 1")
for (int k = 0; k < 16; k += 8) {
int jk = j + k;
V m2 = _mm256_load_ps(P2 + o + jk);
V m4 = _mm256_load_ps(P4 + o + jk);
FB(c21, m2 + m4, xb + (size_t)512 * LD2);
}
}
for (int j = 0; j < 512; j += 16) {
if (pfc || j < 384) { size_t pm = o + j + 128; __builtin_prefetch(P6 + pm, 0, 3); }
if (pfc || j < 384) {
size_t far = xb + (size_t)512 * LD2 + 512 + j + 128;
__builtin_prefetch(Xa + far, 0, 3);
__builtin_prefetch(Xb + far, 0, 3);
}
_Pragma("GCC unroll 1")
for (int k = 0; k < 16; k += 8) {
int jk = j + k;
V m1 = _mm256_load_ps(P1 + o + jk);
V m2 = _mm256_load_ps(P2 + o + jk);
V m3 = _mm256_load_ps(P3 + o + jk);
V m6 = _mm256_load_ps(P6 + o + jk);
FB(c22, (m1 - m2) + (m3 + m6), xb + (size_t)512 * LD2 + 512);
}
}
#undef FB
}
}
static __attribute__((noinline)) void outer1024(const float *A, int lda, const float *B, int ldb, float *C, int ldc, const float *Xa, const float *Xb) {
float *X = TOP1.f[0], *Y = TOP1.f[1];
float *M1 = TOP1.f[2], *M2 = TOP1.f[3], *M3 = TOP1.f[4], *M6 = TOP1.f[5], *M7 = TOP1.f[6], *M4 = Y, *M5 = X;
const float *a12 = A + 512, *a21 = A + (size_t)512 * lda, *a22 = a21 + 512;
const float *b12 = B + 512, *b21 = B + (size_t)512 * ldb, *b22 = b21 + 512;
lin512s(X, POOL.SA, a12, lda, a21, lda, 0, 0); lin512s(Y, POOL.TB, b21, ldb, b12, ldb, 0, 1); outer512_p(X, LD1, Y, LD1, M1, 3);
lin512s(X, POOL.SA, a22, lda, a21, lda, 0, 0);
outer512_p(X, LD1, b21, ldb, M2, 1);
lin512s(Y, POOL.TB, b22, ldb, b12, ldb, 1, 1);
outer512_p(a12, lda, Y, LD1, M3, 2);
lin512s(X, POOL.SA, a22, lda, a12, lda, 1, 0); lin512s(Y, POOL.TB, b21, ldb, b22, ldb, 0, 1); outer512_p(X, LD1, Y, LD1, M6, 3);
lin512s(X, POOL.SA, A, lda, a21, lda, 1, 0); lin512s(Y, POOL.TB, B, ldb, b12, ldb, 0, 1); outer512_p(X, LD1, Y, LD1, M7, 3);
lin512s(Y, POOL.TB, B, ldb, b21, ldb, 1, 1);
outer512_p(a21, lda, Y, LD1, M4, 2);
lin512s(X, POOL.SA, a12, lda, A, lda, 0, 0);
outer512_p(X, LD1, b12, ldb, M5, 1);
strassen_finish(C, ldc, M1, M2, M3, M4, M5, M6, M7, Xa, Xb);
}
static inline __attribute__((always_inline)) V tsa_q(
const float *x11,ptrdiff_t hq,
float *S2,float *S3,float *S4,size_t o,V half){
V a11=_mm256_loadu_ps(x11),a12=_mm256_loadu_ps(x11+512);
V a21=_mm256_loadu_ps(x11+hq),a22=_mm256_loadu_ps(x11+hq+512);
V s1=_mm256_add_ps(a21,a22),r2=_mm256_sub_ps(s1,a11);
_mm256_store_ps(S2+o,r2);
_mm256_store_ps(S3+o,_mm256_sub_ps(a11,a21));
_mm256_store_ps(S4+o,_mm256_mul_ps(_mm256_sub_ps(a12,r2),half));
return s1;}
static __attribute__((noinline,noclone,hot,aligned(64),optimize("O2"))) void top_sums_a_fuse(
const float * restrict X,int ld,float * restrict S2,float * restrict S3,float * restrict S4,float (* restrict S)[PBUF]){
const V half=_mm256_set1_ps(0.5f),z=_mm256_setzero_ps();
const ptrdiff_t s=ld,hq=(ptrdiff_t)512*s,q2=(ptrdiff_t)256*s;
const size_t q2o=(size_t)256*LD1;
for(int ii=0;ii<256;ii+=2){
if(ii<H){
V acc[7]={z,z,z,z,z,z,z};
for(int j=0;j<64;j+=8){
const int bo=ii*H+j*4+16;
for(int r=0;r<2;++r){
int i=ii+r;const float *x=X+(size_t)i*s+j;size_t o=(size_t)i*LD1+j;
V c0=tsa_q(x,hq,S2,S3,S4,o,half);
V c1=tsa_q(x+256,hq,S2,S3,S4,o+256,half);
V c2=tsa_q(x+q2,hq,S2,S3,S4,o+q2o,half);
V c3=tsa_q(x+q2+256,hq,S2,S3,S4,o+q2o+256,half);
V u=c2+c3,v=u-c0;
V w0=u,w1=v,w2=c0-c2,w3=(c1-v)*half,w4=c3,w5=c0,w6=c1;
int ro=bo+r*8;
if(r==0){
_mm256_store_ps(S[0]+ro,w0);_mm256_store_ps(S[1]+ro,w1);
_mm256_store_ps(S[2]+ro,w2);_mm256_store_ps(S[3]+ro,w3);
_mm256_store_ps(S[4]+ro,w4);_mm256_store_ps(S[5]+ro,w5);
_mm256_store_ps(S[6]+ro,w6);
}else{
_mm256_store_ps(S[0]+ro,w0);acc[0]=sa_dot(_mm256_load_ps(S[0]+bo),w0,acc[0]);
_mm256_store_ps(S[1]+ro,w1);acc[1]=sa_dot(_mm256_load_ps(S[1]+bo),w1,acc[1]);
_mm256_store_ps(S[2]+ro,w2);acc[2]=sa_dot(_mm256_load_ps(S[2]+bo),w2,acc[2]);
_mm256_store_ps(S[3]+ro,w3);acc[3]=sa_dot(_mm256_load_ps(S[3]+bo),w3,acc[3]);
_mm256_store_ps(S[4]+ro,w4);acc[4]=sa_dot(_mm256_load_ps(S[4]+bo),w4,acc[4]);
_mm256_store_ps(S[5]+ro,w5);acc[5]=sa_dot(_mm256_load_ps(S[5]+bo),w5,acc[5]);
_mm256_store_ps(S[6]+ro,w6);acc[6]=sa_dot(_mm256_load_ps(S[6]+bo),w6,acc[6]);
}}}
for(int k=0;k<7;++k)sa_finish(POOL.x1[k]+ii,acc[k],z);
}
for(int h=ii<H?64:0;h<256;h+=64){
const int base=sa_base(ii,h);
for(int j=0;j<64;j+=8){int col=h+j;
for(int r=0;r<2;++r){
int i=ii+r;const float *x=X+(size_t)i*s+col;size_t o=(size_t)i*LD1+col;
V c0=tsa_q(x,hq,S2,S3,S4,o,half);
V c1=tsa_q(x+256,hq,S2,S3,S4,o+256,half);
V c2=tsa_q(x+q2,hq,S2,S3,S4,o+q2o,half);
V c3=tsa_q(x+q2+256,hq,S2,S3,S4,o+q2o+256,half);
put_sa(S,base+j*4+r*8,c0,c1,c2,c3);
}}}}}
static inline __attribute__((always_inline)) V tsb_q(
const float *x11,ptrdiff_t hq,
float *T1,float *T2,float *T3,float *T4,size_t o,V half){
V a11=_mm256_loadu_ps(x11),a12=_mm256_loadu_ps(x11+512);
V a21=_mm256_loadu_ps(x11+hq),a22=_mm256_loadu_ps(x11+hq+512);
V t1=_mm256_sub_ps(a12,a11),r2=_mm256_sub_ps(a22,t1);
_mm256_store_ps(T1+o,t1);_mm256_store_ps(T2+o,r2);
_mm256_store_ps(T3+o,_mm256_sub_ps(a22,a12));
_mm256_store_ps(T4+o,_mm256_mul_ps(_mm256_sub_ps(r2,a21),half));
return t1;}
static __attribute__((noinline,noclone,hot,aligned(64),optimize("O2"))) void top_sums_b_fuse(
const float * restrict X,int ld,float * restrict T1,float * restrict T2,float * restrict T3,float * restrict T4,float (* restrict S)[PBUF]){
const V half=_mm256_set1_ps(0.5f);
const ptrdiff_t s=ld,hq=(ptrdiff_t)512*s,q2=(ptrdiff_t)256*s;
const size_t q2o=(size_t)256*LD1;
for(int i=0;i<256;++i){
const float *x=X+(size_t)i*s;size_t o=(size_t)i*LD1;
float *tb0=S[0]+i*PAD_STRIDE,*tb1=S[1]+i*PAD_STRIDE;
const int pfr=(i+2<256);
for(int j=0;j<256;j+=8){
if(pfr&&!(j&8)){
_mm_prefetch((const char*)(x+2*s+j),_MM_HINT_T0);
_mm_prefetch((const char*)(x+512+2*s+j),_MM_HINT_T0);
_mm_prefetch((const char*)(x+hq+2*s+j),_MM_HINT_T0);
_mm_prefetch((const char*)(x+hq+512+2*s+j),_MM_HINT_T0);
_mm_prefetch((const char*)(x+q2+2*s+j),_MM_HINT_T0);
_mm_prefetch((const char*)(x+q2+512+2*s+j),_MM_HINT_T0);
_mm_prefetch((const char*)(x+q2+hq+2*s+j),_MM_HINT_T0);
_mm_prefetch((const char*)(x+q2+hq+512+2*s+j),_MM_HINT_T0);
}
const float *xj=x+j;size_t oj=o+j;
V t0=tsb_q(xj,hq,T1,T2,T3,T4,oj,half);
V p1=_mm256_sub_ps(tsb_q(xj+256,hq,T1,T2,T3,T4,oj+256,half),t0);
(void)tsb_q(xj+q2,hq,T1,T2,T3,T4,oj+q2o,half);
V p2=_mm256_sub_ps(tsb_q(xj+q2+256,hq,T1,T2,T3,T4,oj+q2o+256,half),p1);
_mm256_store_ps(tb0+j,p1);_mm256_store_ps(tb1+j,p2);
}}}
static __attribute__((noinline, noclone)) void outer1024w(const float *A, int lda, const float *B, int ldb, float *C, int ldc, int mode) {
float *S2 = TOP1.f[1], *S3 = TOP1.f[2], *S4 = TOP1.f[3];
float *T1 = TOP1.f[4], *T2 = TOP1.f[5], *T3 = TOP1.f[6], *T4 = TOP1.f[7];
float *P5 = TOP1.f[8], *P3 = TOP1.f[0], *P4 = TOP1.f[3], *P1 = TOP1.f[4], *P6 = TOP1.f[7], *P2 = TOP1.f[1], *P7 = TOP1.f[5];
const float *a12 = A + 512, *a21 = A + (size_t)512 * lda, *a22 = a21 + 512;
const float *b21 = B + (size_t)512 * ldb, *b22 = b21 + 512;
top_sums_a_fuse(A, lda, S2, S3, S4, POOL.SA);
top_sums_b_fuse(B, ldb, T1, T2, T3, T4, POOL.TB);
outer512_p(NULL, LD1, T1, LD1, P5, 7);
if (ldb == 2048) { pack_b(P3, POOL.TB, b22, ldb); outer512_p(S4, LD1, P3, LD1, P3, 2); }
else outer512(S4, LD1, b22, ldb, P3);
outer512(a22, lda, T4, LD1, P4);
{
const float *pB = B; int lb = ldb, pre = 0;
if (ldb == 2048) { pack_b(P6, POOL.TB, B, ldb); pB = P6; lb = LD1; pre |= 2; }
outer512_p(A, lda, pB, lb, P1, pre);
}
outer512(S2,  LD1, T2,  LD1, P6);
{
const float *pB = b21; int lb = ldb, pre = 0;
if (ldb == 2048) { pack_b(P7, POOL.TB, b21, ldb); pB = P7; lb = LD1; pre |= 2; }
outer512_p(a12, lda, pB, lb, P2, pre);
}
outer512(S3, LD1, T3, LD1, NULL);
top_combine(mode, C, ldc, P1, P2, P3, P4, P5, P6);
}
static __attribute__((noinline, noclone)) void outer2048(const float *A, const float *B, float *C) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
if (!hp_top) { hp_top = 1; madvise(&TOP1, sizeof TOP1, MADV_HUGEPAGE); madvise(&TOP1, sizeof TOP1, 23);
madvise(&TOP2, sizeof TOP2, MADV_HUGEPAGE); madvise(&TOP2, sizeof TOP2, 23);
madvise(&TOP1, sizeof TOP1, 25); madvise(&TOP2, sizeof TOP2, 25); }
#endif
float *S1 = TOP2.f[0], *S2 = TOP2.f[1], *S3 = TOP2.f[2], *S4 = TOP2.f[3];
float *T1 = TOP2.f[4], *T2 = TOP2.f[5], *T3 = TOP2.f[6], *T4 = TOP2.f[7];
float *Xa = S1, *Xb = S3;
float *c11 = C, *c12 = C + 1024, *c21 = C + (size_t)1024 * 2048, *c22 = c21 + 1024;
const float *a12 = A + 1024, *a21 = A + (size_t)1024 * 2048, *a22 = a21 + 1024;
const float *b21 = B + (size_t)1024 * 2048, *b22 = b21 + 1024;
top_sums_nt(A, 2048, 1024, S1, S2, S3, S4, 0);
top_sums_nt(B, 2048, 1024, T1, T2, T3, T4, 1);
outer1024w(A,  2048, B,   2048, c12, 2048, 0);
outer1024w(a12, 2048, b21, 2048, c11, 2048, 1);
outer1024w(S1, LD2,  T1,  LD2,  c21, 2048, 0);
outer1024w(S3, LD2,  T3,  LD2,  c22, 2048, 0);
outer1024w(a22, 2048, T4,  LD2,  Xa, LD2, 0);
outer1024w(S4, LD2,  b22, 2048, Xb, LD2, 0);
outer1024 (S2, LD2,  T2,  LD2,  c12, 2048, Xa, Xb);
}
#endif
__attribute__((hot, aligned(64)))
void challenge_gemm(const float * restrict A, const float * restrict B, float * restrict C,
int M, int N, int K) {
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
if (__builtin_expect(((M ^ 2048) | (N ^ 2048) | (K ^ 2048)) == 0, 1)) {
outer2048(A, B, C);
return;
}
#endif
gemm_fallback(A, B, C, M, N, K);
}
