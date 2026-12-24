/* v7 (vvariahb): v6(133.563 PB) + store ymm11 immediately after FMA in SP128_LAST (.space 47 preserved). */
/* v6 (vvariahb): v4/#16887 + store ymm10 ahead of ymm14 FMA in SP128_LAST (.space 47 preserved). */
/* v4 (vvariahb): Derived from #16887 (Lexovian MIT); hoist completed row stores ahead of trailing B loads in SP128_LAST (.space 47 preserved). */
/* Derived from autoprize entry #14361 by tcb_dna, MIT-licensed.
 * WERR Zen 3: Early B-Load + destructive vaddps in SP128_GRP & SP128_LAST + zero-WAW ymm6 + AutoPrize-exact .space 47 (no VDS padding shift)
 * verified 27/30 (iqr=0.14%) & 28/42 h2h on AMD EPYC 7763 by Lexovian. */
/* Derived from autoprize entry #13816 by apullin, MIT-licensed. */
/* SPDX-License-Identifier: MIT
 * Adapt the early B loads of champ_n32_v7 to packed Winograd sums.
 * After the top FMA for columns 16..23, load both vectors for
 * columns 24..31 into ymm0/1. Finish the bottom row in ymm4/5,
 * then reuse those registers for the last vector's top row.
 * Keep the eight accumulators in ymm8..15 for shorter VEX encodings
 * on the additions that form the two factors.
 * Copyright (c) 2026 AutoPrize contributors
 * Adapted from apullin champ_n128_v5. Prefetch the two outside lines
 * of each row of the reduction slice, eight rows ahead. Use 12
 * scratch windows spaced 12288 floats apart. The B panel starts at float 1952.
 * Based on tcb_dna #12463, tugay #12348 and apullin champ_n128_v4
 * and #10268. Pack four eta vectors while computing the first tile.
 * Keep the two high-half loads ahead of the low-half streaming stores.
 *
 * Zen 3 SGEMM for 128 x 128, derived from MIT-licensed AutoPrize work by
 * CubeJerry (#2176), tcb_dna (#2278, #2743, #2917, #4091, #4599),
 * saatvik-viniak (#2328, #2835, #2944, #4671) and tugay (#4561).
 * The packed loop follows the paired stores and the vector load order
 * developed with Lexovian (#7768). The packed loop alignment and the
 * offset of the B panel are tuned together. Workspace selection uses
 * the input addresses to stagger the scratch and matrix streams.
 *
 * Four 32-column panels share a row correction pass. In each panel the
 * first two rows pack B while accumulating their results. The remaining
 * tiles reuse that 16 KiB copy. Each group combines two direct products
 * and a Winograd pair with k indices eight apart. The corrections remove
 * the extra row and column products introduced by the pair.
 */
#include <stddef.h>
#include <stdint.h>

static __attribute__((noinline, cold)) void cj_n128_v3_fallback(
    const float * restrict A, const float * restrict B, float * restrict C,
    int M, int N, int K) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0) {
        for (size_t i = 0; i < (size_t)M * N; ++i) C[i] = 0.0f;
        return;
    }
    for (int i = 0; i < M; ++i) {
        float *ci = C + (size_t)i * N;
        for (int j = 0; j < N; ++j) ci[j] = 0.0f;
        const float *ai = A + (size_t)i * K;
        for (int k = 0; k < K; ++k) {
            float a = ai[k];
            const float *bk = B + (size_t)k * N;
            for (int j = 0; j < N; ++j) ci[j] += a * bk[j];
        }
    }
}

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)

/* Each scratch slot includes a guard for the final two xi broadcasts.
 * The line offset follows C. The relative addresses of the first
 * slot and B determine which slot of each pair to try first. */
enum { LINE = 16, NE_OFFSET = 864, XI_OFFSET = 1008,
       BP_OFFSET = 1952, PANEL_SIZE = 4096 };

/* Keep a small set of independent scratch windows for the single calling
 * thread. Select one by the median cycle count of full multiplies.
 * Every invocation uses the current input and writes the entire output. */
enum { WINDOWS = 12, DISTANCE = 12288, SAMPLES = 11 };
static float buffers[(WINDOWS - 1) * DISTANCE + LINE + BP_OFFSET + PANEL_SIZE]
    __attribute__((aligned(131072)));
static unsigned long long measurements[WINDOWS][SAMPLES];
static unsigned int progress, best;

static inline unsigned long long cycles128(void) {
    unsigned lo, hi;
    __asm__ volatile("lfence\n\trdtsc\n\tlfence" : "=a"(lo),"=d"(hi) :: "memory");
    return ((unsigned long long)hi << 32) | lo;
}

static __attribute__((noinline)) void observe(unsigned slot, unsigned long long dt) {
    unsigned step = progress++ % (SAMPLES + 2);
    if (step < 2) return;
    unsigned i = step - 2;
    unsigned long long *v = measurements[slot];
    while (i > 0 && v[i-1] > dt) {
        v[i] = v[i-1];
        --i;
    }
    v[i] = dt;
    if (step == SAMPLES + 1 && v[SAMPLES/2] < measurements[best][SAMPLES/2])
        best = slot;
}


/* Descend in four-row groups, prefetch distance 8 rows (apullin w89). */
static inline __attribute__((always_inline)) void compute_xi_128_k8(const float * restrict A, float *buf) {
    float *xp = buf + XI_OFFSET + 124;
    const float *ap = A + 124 * 128;
    __asm__ __volatile__(
        ".macro XIB\n\t"
        "vmovups    0(%[ap]), %%ymm0\n\t" "vmulps   32(%[ap]), %%ymm0, %%ymm0\n\t"
        "vmovups  512(%[ap]), %%ymm1\n\t" "vmulps  544(%[ap]), %%ymm1, %%ymm1\n\t"
        "vmovups 1024(%[ap]), %%ymm2\n\t" "vmulps 1056(%[ap]), %%ymm2, %%ymm2\n\t"
        "vmovups 1536(%[ap]), %%ymm3\n\t" "vmulps 1568(%[ap]), %%ymm3, %%ymm3\n\t"
        "vmovups   64(%[ap]), %%ymm4\n\t" "vfnmsub231ps   96(%[ap]), %%ymm4, %%ymm0\n\t"
        "vmovups  576(%[ap]), %%ymm5\n\t" "vfnmsub231ps  608(%[ap]), %%ymm5, %%ymm1\n\t"
        "vmovups 1088(%[ap]), %%ymm6\n\t" "vfnmsub231ps 1120(%[ap]), %%ymm6, %%ymm2\n\t"
        "vmovups 1600(%[ap]), %%ymm7\n\t" "vfnmsub231ps 1632(%[ap]), %%ymm7, %%ymm3\n\t"
        "vmovups  128(%[ap]), %%ymm4\n\t" "vfnmadd231ps  160(%[ap]), %%ymm4, %%ymm0\n\t"
        "vmovups  640(%[ap]), %%ymm5\n\t" "vfnmadd231ps  672(%[ap]), %%ymm5, %%ymm1\n\t"
        "vmovups 1152(%[ap]), %%ymm6\n\t" "vfnmadd231ps 1184(%[ap]), %%ymm6, %%ymm2\n\t"
        "vmovups 1664(%[ap]), %%ymm7\n\t" "vfnmadd231ps 1696(%[ap]), %%ymm7, %%ymm3\n\t"
        "vmovups  192(%[ap]), %%ymm4\n\t" "vfnmadd231ps  224(%[ap]), %%ymm4, %%ymm0\n\t"
        "vmovups  704(%[ap]), %%ymm5\n\t" "vfnmadd231ps  736(%[ap]), %%ymm5, %%ymm1\n\t"
        "vmovups 1216(%[ap]), %%ymm6\n\t" "vfnmadd231ps 1248(%[ap]), %%ymm6, %%ymm2\n\t"
        "vmovups 1728(%[ap]), %%ymm7\n\t" "vfnmadd231ps 1760(%[ap]), %%ymm7, %%ymm3\n\t"
        "vunpcklps %%ymm1, %%ymm0, %%ymm4\n\t" "vunpckhps %%ymm1, %%ymm0, %%ymm0\n\t" "vaddps %%ymm0, %%ymm4, %%ymm4\n\t"
        "vunpcklps %%ymm3, %%ymm2, %%ymm5\n\t" "vunpckhps %%ymm3, %%ymm2, %%ymm2\n\t" "vaddps %%ymm2, %%ymm5, %%ymm5\n\t"
        "vshufps $0x44, %%ymm5, %%ymm4, %%ymm6\n\t" "vshufps $0xEE, %%ymm5, %%ymm4, %%ymm4\n\t"
        "vaddps %%ymm4, %%ymm6, %%ymm6\n\t"
        "vextractf128 $1, %%ymm6, %%xmm7\n\t" "vaddps %%xmm7, %%xmm6, %%xmm6\n\t"
        "vmovaps %%xmm6, 0(%[xp])\n\t"
        "subq $2048, %[ap]\n\t"
        "subq $16,   %[xp]\n\t"
        ".endm\n\t"
        ".p2align 5\n\t"
        "1:\n\t"
        "prefetcht2 -4096(%[ap])\n\t"
        "prefetcht0 -3904(%[ap])\n\t"
        "prefetcht0 -3584(%[ap])\n\t"
        "prefetcht2 -3392(%[ap])\n\t"
        "prefetcht0 -3072(%[ap])\n\t"
        "prefetcht0 -2880(%[ap])\n\t"
        "prefetcht0 -2560(%[ap])\n\t"
        "prefetcht0 -2368(%[ap])\n\t"
        "XIB\n\t"
        "cmpq %[apf], %[ap]\n\t"
        "ja 1b\n\t"
        "2:\n\t"
        "XIB\n\t"
        "cmpq %[abeg], %[ap]\n\t"
        "jae 2b\n\t"
        ".purgem XIB\n\t"
        : [ap] "+&r"(ap), [xp] "+&r"(xp)
        : [abeg] "r"(A), [apf] "r"(A + 8 * 128)
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","cc","memory"
    );
}

/* Consume one packed group per step.
 * For k = 16*b + q, use k and k+8 as a pair and k+64 and k+72 directly. */
#define SP128_GRP(Q4, BOFF, HOIST_NEXT_S0) \
    /* S0 + hoist P(A) */ \
    "vbroadcastss 32+" #Q4 "(%[ap0]), %%ymm2\n\t" \
    "vbroadcastss 512+" #Q4 "(%[ap0]), %%ymm7\n\t" \
    "vmovaps " #BOFF "-96(%[bp]), %%ymm1\n\t" \
    "vmovaps " #BOFF "-128(%[bp]), %%ymm0\n\t" \
    "vfmadd231ps %%ymm0, %%ymm5, %%ymm12\n\t" \
    "vfmadd231ps %%ymm0, %%ymm4, %%ymm8\n\t" \
    "vfmadd231ps %%ymm1, %%ymm4, %%ymm9\n\t" \
    "vfmadd231ps %%ymm1, %%ymm5, %%ymm13\n\t" \
    "vmovaps " #BOFF "-64(%[bp]), %%ymm6\n\t" \
    "vbroadcastss 544+" #Q4 "(%[ap0]), %%ymm3\n\t" \
    "vfmadd231ps %%ymm6, %%ymm4, %%ymm10\n\t" \
    "vfmadd231ps %%ymm6, %%ymm5, %%ymm14\n\t" \
    "vmovaps " #BOFF "-32(%[bp]), %%ymm1\n\t" \
    "vfmadd231ps %%ymm1, %%ymm5, %%ymm15\n\t" \
    "vfmadd231ps %%ymm1, %%ymm4, %%ymm11\n\t" \
    "vbroadcastss " #Q4 "(%[ap0]),    %%ymm6\n\t" \
    "vmovaps " #BOFF "+0(%[bp]), %%ymm4\n\t" \
    "vmovaps " #BOFF "+32(%[bp]), %%ymm5\n\t" \
    "vaddps %%ymm5, %%ymm6,  %%ymm0\n\t" \
    "vaddps %%ymm4, %%ymm2,  %%ymm1\n\t" \
    "vfmadd231ps %%ymm1, %%ymm0, %%ymm8\n\t" \
    "vmovaps " #BOFF "+64(%[bp]), %%ymm0\n\t" \
    "vmovaps " #BOFF "+96(%[bp]), %%ymm1\n\t" \
    "vaddps %%ymm5, %%ymm7, %%ymm5\n\t" \
    "vaddps %%ymm4, %%ymm3, %%ymm4\n\t" \
    "vfmadd231ps %%ymm4, %%ymm5, %%ymm12\n\t" \
    "vaddps %%ymm0, %%ymm2,  %%ymm5\n\t" \
    "vaddps %%ymm1, %%ymm6,  %%ymm4\n\t" \
    "vfmadd231ps %%ymm5, %%ymm4, %%ymm9\n\t" \
    "vaddps %%ymm0, %%ymm3, %%ymm0\n\t" \
    "vaddps %%ymm1, %%ymm7, %%ymm1\n\t" \
    "vbroadcastss 800+" #Q4 "(%[ap0]), %%ymm5\n\t" \
    "vbroadcastss 288+" #Q4 "(%[ap0]), %%ymm4\n\t" \
    "vfmadd231ps %%ymm0, %%ymm1, %%ymm13\n\t" \
    "vmovaps " #BOFF "+128(%[bp]), %%ymm0\n\t" \
    "vfmadd231ps %%ymm0, %%ymm4, %%ymm10\n\t" \
    "vfmadd231ps %%ymm0, %%ymm5, %%ymm14\n\t" \
    "vmovaps " #BOFF "+160(%[bp]), %%ymm1\n\t" \
    "vfmadd231ps %%ymm1, %%ymm5, %%ymm15\n\t" \
    "vfmadd231ps %%ymm1, %%ymm4, %%ymm11\n\t" \
    "vmovaps " #BOFF "+192(%[bp]), %%ymm0\n\t" \
    "vmovaps " #BOFF "+224(%[bp]), %%ymm1\n\t" \
    "vfmadd231ps %%ymm0, %%ymm4, %%ymm8\n\t" \
    "vfmadd231ps %%ymm0, %%ymm5, %%ymm12\n\t" \
    "vfmadd231ps %%ymm1, %%ymm4, %%ymm9\n\t" \
    "vfmadd231ps %%ymm1, %%ymm5, %%ymm13\n\t" \
    "vmovaps " #BOFF "+256(%[bp]), %%ymm4\n\t" \
    "vmovaps " #BOFF "+288(%[bp]), %%ymm5\n\t" \
    "vaddps %%ymm5, %%ymm6,  %%ymm0\n\t" \
    "vaddps %%ymm4, %%ymm2,  %%ymm1\n\t" \
    "vfmadd231ps %%ymm1, %%ymm0, %%ymm10\n\t" \
    "vmovaps " #BOFF "+320(%[bp]), %%ymm0\n\t" \
    "vmovaps " #BOFF "+352(%[bp]), %%ymm1\n\t" \
    "vaddps %%ymm5, %%ymm7, %%ymm5\n\t" \
    "vaddps %%ymm4, %%ymm3, %%ymm4\n\t" \
    "vfmadd231ps %%ymm4, %%ymm5, %%ymm14\n\t" \
    "vaddps %%ymm1, %%ymm6,  %%ymm4\n\t" \
    "vaddps %%ymm0, %%ymm2,  %%ymm5\n\t" \
    "vfmadd231ps %%ymm5, %%ymm4, %%ymm11\n\t" \
    "vaddps %%ymm1, %%ymm7, %%ymm1\n\t" \
    "vaddps %%ymm0, %%ymm3, %%ymm0\n\t" \
    HOIST_NEXT_S0 \
    "vfmadd231ps %%ymm0, %%ymm1, %%ymm15\n\t"

/* In the final group, store each completed half and load the next xi pair. */
#define SP128_LAST(STORE_INSN) \
    "vmovaps 3456(%[bp]), %%ymm0\n\t" \
    "vmovaps 3488(%[bp]), %%ymm1\n\t" \
    "vbroadcastss 28(%[ap0]), %%ymm6\n\t" \
    "vbroadcastss 60(%[ap0]), %%ymm2\n\t" \
    "vfmadd231ps %%ymm0, %%ymm4, %%ymm8\n\t" \
    "vfmadd231ps %%ymm0, %%ymm5, %%ymm12\n\t" \
    "vfmadd231ps %%ymm1, %%ymm4, %%ymm9\n\t" \
    "vfmadd231ps %%ymm1, %%ymm5, %%ymm13\n\t" \
    "vmovaps 3520(%[bp]), %%ymm0\n\t" \
    "vmovaps 3552(%[bp]), %%ymm1\n\t" \
    "vbroadcastss 540(%[ap0]), %%ymm7\n\t" \
    "vbroadcastss 572(%[ap0]), %%ymm3\n\t" \
    "vfmadd231ps %%ymm0, %%ymm4, %%ymm10\n\t" \
    "vfmadd231ps %%ymm0, %%ymm5, %%ymm14\n\t" \
    "vfmadd231ps %%ymm1, %%ymm4, %%ymm11\n\t" \
    "vfmadd231ps %%ymm1, %%ymm5, %%ymm15\n\t" \
    "vmovaps 3584(%[bp]), %%ymm4\n\t" \
    "vmovaps 3616(%[bp]), %%ymm5\n\t" \
    "vaddps %%ymm5, %%ymm6,  %%ymm0\n\t" \
    "vaddps %%ymm4, %%ymm2,  %%ymm1\n\t" \
    "vfmadd231ps %%ymm1, %%ymm0, %%ymm8\n\t" \
    "vmovaps 3648(%[bp]), %%ymm0\n\t" \
    "vmovaps 3680(%[bp]), %%ymm1\n\t" \
    "vaddps %%ymm5, %%ymm7, %%ymm5\n\t" \
    "vaddps %%ymm4, %%ymm3, %%ymm4\n\t" \
    "vfmadd231ps %%ymm4, %%ymm5, %%ymm12\n\t" \
    "vaddps %%ymm1, %%ymm6,  %%ymm4\n\t" \
    "vaddps %%ymm0, %%ymm2,  %%ymm5\n\t" \
    "vfmadd231ps %%ymm5, %%ymm4, %%ymm9\n\t" \
    "vaddps %%ymm1, %%ymm7, %%ymm1\n\t" \
    "vaddps %%ymm0, %%ymm3, %%ymm0\n\t" \
    "vbroadcastss 316(%[ap0]), %%ymm4\n\t" \
    "vbroadcastss 828(%[ap0]), %%ymm5\n\t" \
    "vfmadd231ps %%ymm0, %%ymm1, %%ymm13\n\t" \
    "vmovaps 3712(%[bp]), %%ymm0\n\t" \
    "vmovaps 3744(%[bp]), %%ymm1\n\t" \
    "vfmadd231ps %%ymm0, %%ymm4, %%ymm10\n\t" \
    "vfmadd231ps %%ymm0, %%ymm5, %%ymm14\n\t" \
    "vfmadd231ps %%ymm1, %%ymm4, %%ymm11\n\t" \
    "vfmadd231ps %%ymm1, %%ymm5, %%ymm15\n\t" \
    "vmovaps 3776(%[bp]), %%ymm0\n\t" \
    "vmovaps 3808(%[bp]), %%ymm1\n\t" \
    "vfmadd231ps %%ymm0, %%ymm4, %%ymm8\n\t" \
    "vfmadd231ps %%ymm0, %%ymm5, %%ymm12\n\t" \
    "vfmadd231ps %%ymm1, %%ymm4, %%ymm9\n\t" \
    "vfmadd231ps %%ymm1, %%ymm5, %%ymm13\n\t" \
    /* Start the high pair and alternate its arithmetic with completed lines. */ \
    STORE_INSN " %%ymm8,   0(%[cp])\n\t" \
    STORE_INSN " %%ymm9,  32(%[cp])\n\t" \
    "vmovaps 3840(%[bp]), %%ymm4\n\t" \
    "vmovaps 3872(%[bp]), %%ymm5\n\t" \
    "vaddps %%ymm5, %%ymm6,  %%ymm0\n\t" \
    "vaddps %%ymm4, %%ymm2,  %%ymm1\n\t" \
    "vfmadd231ps %%ymm1, %%ymm0, %%ymm10\n\t" \
    STORE_INSN " %%ymm12, 512(%[cp])\n\t" \
    STORE_INSN " %%ymm13, 544(%[cp])\n\t" \
    "vmovaps 3904(%[bp]), %%ymm0\n\t" \
    "vmovaps 3936(%[bp]), %%ymm1\n\t" \
    "vaddps %%ymm5, %%ymm7, %%ymm5\n\t" \
    "vaddps %%ymm4, %%ymm3, %%ymm4\n\t" \
    STORE_INSN " %%ymm10,  64(%[cp])\n\t" \
    "vfmadd231ps %%ymm4, %%ymm5, %%ymm14\n\t" \
    "vaddps %%ymm1, %%ymm6,  %%ymm4\n\t" \
    "vaddps %%ymm0, %%ymm2,  %%ymm5\n\t" \
    "vfmadd231ps %%ymm5, %%ymm4, %%ymm11\n\t" \
    STORE_INSN " %%ymm11,  96(%[cp])\n\t" \
    "vaddps %%ymm1, %%ymm7, %%ymm1\n\t" \
    "vaddps %%ymm0, %%ymm3, %%ymm0\n\t" \
    "vbroadcastss  8(%[xp]), %%ymm7\n\t" \
    "vbroadcastss 12(%[xp]), %%ymm3\n\t" \
    "vfmadd231ps %%ymm0, %%ymm1, %%ymm15\n\t" \
    STORE_INSN " %%ymm14, 576(%[cp])\n\t" \
    STORE_INSN " %%ymm15, 608(%[cp])\n\t"

/* Produce the panel in the order required by SP128_GRP. The first
 * two output rows visit all four paired vectors together. Alternate
 * which row finishes each vector so the low pair can carry its last
 * A broadcasts into the next vector. The high pair keeps both final B
 * vectors live while reloading the two operands for columns 16..23.
 * k and offset are byte offsets into A and the two B streams. */
#define PACK128(k, offset) \
        "vbroadcastss " #k "+256(%[ap0]), %%ymm4\n\t" \
        "vbroadcastss " #k "+768(%[ap0]), %%ymm5\n\t" \
        "vmovups " #offset "+32768(%[bs]), %%ymm0\n\t" \
        "vmovups " #offset "+32800(%[bs]), %%ymm1\n\t" \
        "vfmadd231ps %%ymm0, %%ymm4, %%ymm8\n\t" \
        "vfmadd231ps %%ymm0, %%ymm5, %%ymm12\n\t" \
        "vmovaps %%ymm0, " #offset "-128(%[bp])\n\t" \
        "vfmadd231ps %%ymm1, %%ymm4, %%ymm9\n\t" \
        "vfmadd231ps %%ymm1, %%ymm5, %%ymm13\n\t" \
        "vmovaps %%ymm1, " #offset "-96(%[bp])\n\t" \
        "vmovups " #offset "+32832(%[bs]), %%ymm0\n\t" \
        "vmovups " #offset "+32864(%[bs]), %%ymm1\n\t" \
        "vfmadd231ps %%ymm0, %%ymm4, %%ymm10\n\t" \
        "vfmadd231ps %%ymm0, %%ymm5, %%ymm14\n\t" \
        "vmovaps %%ymm0, " #offset "-64(%[bp])\n\t" \
        "vfmadd231ps %%ymm1, %%ymm4, %%ymm11\n\t" \
        "vfmadd231ps %%ymm1, %%ymm5, %%ymm15\n\t" \
        "vmovaps %%ymm1, " #offset "-32(%[bp])\n\t" \
        "vmovups " #offset "+0(%[bs]), %%ymm4\n\t" \
        "vmovaps %%ymm4, " #offset "+0(%[bp])\n\t" \
        "vmovups " #offset "+4096(%[bs]), %%ymm5\n\t" \
        "vmovaps %%ymm5, " #offset "+32(%[bp])\n\t" \
        "vfnmadd231ps %%ymm5, %%ymm4, %%ymm6\n\t" \
        "vbroadcastss " #k "+0(%[ap0]), %%ymm0\n\t" \
        "vbroadcastss " #k "+32(%[ap0]), %%ymm1\n\t" \
        "vaddps %%ymm5, %%ymm0, %%ymm0\n\t" \
        "vaddps %%ymm4, %%ymm1, %%ymm1\n\t" \
        "vfmadd231ps %%ymm1, %%ymm0, %%ymm8\n\t" \
        "vbroadcastss " #k "+512(%[ap0]), %%ymm0\n\t" \
        "vbroadcastss " #k "+544(%[ap0]), %%ymm1\n\t" \
        "vaddps %%ymm5, %%ymm0, %%ymm5\n\t" \
        "vaddps %%ymm4, %%ymm1, %%ymm4\n\t" \
        "vfmadd231ps %%ymm4, %%ymm5, %%ymm12\n\t" \
        "vmovups " #offset "+32(%[bs]), %%ymm4\n\t" \
        "vmovaps %%ymm4, " #offset "+64(%[bp])\n\t" \
        "vmovups " #offset "+4128(%[bs]), %%ymm5\n\t" \
        "vmovaps %%ymm5, " #offset "+96(%[bp])\n\t" \
        "vfnmadd231ps %%ymm5, %%ymm4, %%ymm2\n\t" \
        "vaddps %%ymm5, %%ymm0, %%ymm0\n\t" \
        "vaddps %%ymm4, %%ymm1, %%ymm1\n\t" \
        "vfmadd231ps %%ymm1, %%ymm0, %%ymm13\n\t" \
        "vbroadcastss " #k "+0(%[ap0]), %%ymm0\n\t" \
        "vbroadcastss " #k "+32(%[ap0]), %%ymm1\n\t" \
        "vaddps %%ymm5, %%ymm0, %%ymm5\n\t" \
        "vaddps %%ymm4, %%ymm1, %%ymm4\n\t" \
        "vfmadd231ps %%ymm4, %%ymm5, %%ymm9\n\t" \
        "vmovups " #offset "+64(%[bs]), %%ymm4\n\t" \
        "vmovaps %%ymm4, " #offset "+256(%[bp])\n\t" \
        "vmovups " #offset "+4160(%[bs]), %%ymm5\n\t" \
        "vmovaps %%ymm5, " #offset "+288(%[bp])\n\t" \
        "vfnmadd231ps %%ymm5, %%ymm4, %%ymm7\n\t" \
        "vaddps %%ymm5, %%ymm0, %%ymm0\n\t" \
        "vaddps %%ymm4, %%ymm1, %%ymm1\n\t" \
        "vfmadd231ps %%ymm1, %%ymm0, %%ymm10\n\t" \
        /* Hold the last vectors while adding columns 16..23 from the two B rows. */ \
        "vmovups " #offset "+96(%[bs]), %%ymm0\n\t" \
        "vmovaps %%ymm0, " #offset "+320(%[bp])\n\t" \
        "vmovups " #offset "+4192(%[bs]), %%ymm1\n\t" \
        "vmovaps %%ymm1, " #offset "+352(%[bp])\n\t" \
        "vfnmadd231ps %%ymm1, %%ymm0, %%ymm3\n\t" \
        "vbroadcastss " #k "+512(%[ap0]), %%ymm5\n\t" \
        "vbroadcastss " #k "+544(%[ap0]), %%ymm4\n\t" \
        "vaddps " #offset "+4160(%[bs]), %%ymm5, %%ymm5\n\t" \
        "vaddps " #offset "+64(%[bs]), %%ymm4, %%ymm4\n\t" \
        "vfmadd231ps %%ymm4, %%ymm5, %%ymm14\n\t" \
        "vbroadcastss " #k "+512(%[ap0]), %%ymm5\n\t" \
        "vbroadcastss " #k "+544(%[ap0]), %%ymm4\n\t" \
        "vaddps %%ymm1, %%ymm5, %%ymm5\n\t" \
        "vaddps %%ymm0, %%ymm4, %%ymm4\n\t" \
        "vfmadd231ps %%ymm4, %%ymm5, %%ymm15\n\t" \
        "vbroadcastss " #k "+0(%[ap0]), %%ymm4\n\t" \
        "vbroadcastss " #k "+32(%[ap0]), %%ymm5\n\t" \
        "vaddps %%ymm1, %%ymm4, %%ymm1\n\t" \
        "vaddps %%ymm0, %%ymm5, %%ymm0\n\t" \
        "vfmadd231ps %%ymm0, %%ymm1, %%ymm11\n\t" \
        "vbroadcastss " #k "+288(%[ap0]), %%ymm4\n\t" \
        "vbroadcastss " #k "+800(%[ap0]), %%ymm5\n\t" \
        "vmovups " #offset "+36864(%[bs]), %%ymm0\n\t" \
        "vmovups " #offset "+36896(%[bs]), %%ymm1\n\t" \
        "vfmadd231ps %%ymm0, %%ymm4, %%ymm8\n\t" \
        "vfmadd231ps %%ymm0, %%ymm5, %%ymm12\n\t" \
        "vmovaps %%ymm0, " #offset "+192(%[bp])\n\t" \
        "vfmadd231ps %%ymm1, %%ymm4, %%ymm9\n\t" \
        "vfmadd231ps %%ymm1, %%ymm5, %%ymm13\n\t" \
        "vmovaps %%ymm1, " #offset "+224(%[bp])\n\t" \
        "vmovups " #offset "+36928(%[bs]), %%ymm0\n\t" \
        "vmovups " #offset "+36960(%[bs]), %%ymm1\n\t" \
        "vfmadd231ps %%ymm0, %%ymm4, %%ymm10\n\t" \
        "vfmadd231ps %%ymm0, %%ymm5, %%ymm14\n\t" \
        "vmovaps %%ymm0, " #offset "+128(%[bp])\n\t" \
        "vfmadd231ps %%ymm1, %%ymm4, %%ymm11\n\t" \
        "vfmadd231ps %%ymm1, %%ymm5, %%ymm15\n\t" \
        "vmovaps %%ymm1, " #offset "+160(%[bp])\n\t"

#define DEFINE_PANEL128(FN_NAME, STORE_INSN, PF) \
static __attribute__((noinline, aligned(128))) void FN_NAME(const float * restrict A, const float * restrict Bcol, \
                                               float * restrict Ccol, float *buf) { \
    const float *ap0 = A; \
    const float *bp = buf + BP_OFFSET + 32; \
    const float *bs = Bcol; \
    const float *xp = buf + XI_OFFSET; \
    float *ne = buf + NE_OFFSET; \
    float *cp = Ccol; \
    int ic, gc; \
    __asm__ __volatile__( \
        "vbroadcastss 0(%[xp]), %%ymm7\n\t" \
        "vbroadcastss 4(%[xp]), %%ymm3\n\t" \
        PF \
        /* Seed the packing tile with just the row correction. */ \
        "vmovaps %%ymm7, %%ymm8\n\t" "vmovaps %%ymm7, %%ymm9\n\t" \
        "vmovaps %%ymm7, %%ymm10\n\t" "vmovaps %%ymm7, %%ymm11\n\t" \
        "vmovaps %%ymm3, %%ymm12\n\t" "vmovaps %%ymm3, %%ymm13\n\t" \
        "vmovaps %%ymm3, %%ymm14\n\t" "vmovaps %%ymm3, %%ymm15\n\t" \
        "vxorps %%ymm6, %%ymm6, %%ymm6\n\t" \
        "vxorps %%ymm2, %%ymm2, %%ymm2\n\t" \
        "vxorps %%ymm7, %%ymm7, %%ymm7\n\t" \
        "vxorps %%ymm3, %%ymm3, %%ymm3\n\t" \
        "movl $4, %[gc]\n\t" \
        ".p2align 5\n\t" \
        "4:\n\t" \
        "movl $2, %[ic]\n\t" \
        "6:\n\t" \
        PACK128( 0,    0) \
        PACK128( 4,  512) \
        PACK128( 8, 1024) \
        PACK128(12, 1536) \
        "addq $2048, %[bs]\n\t" \
        "addq $2048, %[bp]\n\t" \
        "addq $16, %[ap0]\n\t" \
        "decl %[ic]\n\t" \
        "jnz 6b\n\t" \
        "addq $4096, %[bs]\n\t" \
        "addq $32, %[ap0]\n\t" \
        "decl %[gc]\n\t" \
        "jnz 4b\n\t" \
        "subq $16384, %[bp]\n\t" \
        "subq $64, %[ap0]\n\t" \
        "vmovaps %%ymm6,   0(%[ne])\n\t" "vmovaps %%ymm2,  32(%[ne])\n\t" \
        "vmovaps %%ymm7, 64(%[ne])\n\t" "vmovaps %%ymm3, 96(%[ne])\n\t" \
        "vaddps %%ymm6,  %%ymm8, %%ymm8\n\t" "vaddps %%ymm6,  %%ymm12, %%ymm12\n\t" \
        "vaddps %%ymm2,  %%ymm9, %%ymm9\n\t" "vaddps %%ymm2,  %%ymm13, %%ymm13\n\t" \
        "vaddps %%ymm7, %%ymm10, %%ymm10\n\t" "vaddps %%ymm7, %%ymm14, %%ymm14\n\t" \
        "vaddps %%ymm3, %%ymm11, %%ymm11\n\t" "vaddps %%ymm3, %%ymm15, %%ymm15\n\t" \
        STORE_INSN " %%ymm8,   0(%[cp])\n\t" STORE_INSN " %%ymm9,  32(%[cp])\n\t" \
        STORE_INSN " %%ymm10,  64(%[cp])\n\t" STORE_INSN " %%ymm11,  96(%[cp])\n\t" \
        STORE_INSN " %%ymm12, 512(%[cp])\n\t" STORE_INSN " %%ymm13, 544(%[cp])\n\t" \
        STORE_INSN " %%ymm14, 576(%[cp])\n\t" STORE_INSN " %%ymm15, 608(%[cp])\n\t" \
        "vbroadcastss  8(%[xp]), %%ymm7\n\t" \
        "vbroadcastss 12(%[xp]), %%ymm3\n\t" \
        "addq $832,   %[ap0]\n\t" \
        "addq $8,     %[xp]\n\t"  "addq $1024, %[cp]\n\t" \
        "movl $4, %[gc]\n\t" "movl $63, %[ic]\n\t" \
        /* Set gc ahead of tile entry to keep the packed loop aligned. */ \
        "jmp 1f\n\t.p2align 7\n\t.space 47,0x90\n\t" "1:\n\t" \
        /* Reuse each correction for both rows. Start the S0 broadcasts */ \
        /* among these adds and leave both A hints in the tile. */ \
        "vmovaps  0(%[ne]), %%ymm0\n\t" "vmovaps 32(%[ne]), %%ymm1\n\t" \
        "vaddps %%ymm0, %%ymm7, %%ymm8\n\t" "vaddps %%ymm0, %%ymm3, %%ymm12\n\t" \
        "vaddps %%ymm1, %%ymm7, %%ymm9\n\t" "vaddps %%ymm1, %%ymm3, %%ymm13\n\t" \
        "vbroadcastss 256(%[ap0]), %%ymm4\n\t" \
        "vbroadcastss 768(%[ap0]), %%ymm5\n\t" \
        PF \
        "vmovaps 64(%[ne]), %%ymm0\n\t" "vmovaps 96(%[ne]), %%ymm1\n\t" \
        "vaddps %%ymm0, %%ymm7, %%ymm10\n\t" "vaddps %%ymm0, %%ymm3, %%ymm14\n\t" \
        "vaddps %%ymm1, %%ymm7, %%ymm11\n\t" "vaddps %%ymm1, %%ymm3, %%ymm15\n\t" \
        "2:\n\t" \
        SP128_GRP( 0,    0, "vbroadcastss 772(%[ap0]), %%ymm5\n\tvbroadcastss 260(%[ap0]), %%ymm4\n\t") \
        SP128_GRP( 4,  512, "vbroadcastss 776(%[ap0]), %%ymm5\n\tvbroadcastss 264(%[ap0]), %%ymm4\n\t") \
        SP128_GRP( 8, 1024, "vbroadcastss 780(%[ap0]), %%ymm5\n\tvbroadcastss 268(%[ap0]), %%ymm4\n\t") \
        SP128_GRP(12, 1536, "vbroadcastss 784(%[ap0]), %%ymm5\n\tvbroadcastss 272(%[ap0]), %%ymm4\n\t") \
        SP128_GRP(16, 2048, "vbroadcastss 788(%[ap0]), %%ymm5\n\tvbroadcastss 276(%[ap0]), %%ymm4\n\t") \
        SP128_GRP(20, 2560, "vbroadcastss 792(%[ap0]), %%ymm5\n\tvbroadcastss 280(%[ap0]), %%ymm4\n\t") \
        SP128_GRP(24, 3072, "vbroadcastss 796(%[ap0]), %%ymm5\n\tvbroadcastss 284(%[ap0]), %%ymm4\n\t") \
        "decl %[gc]\n\t" \
        "jz 3f\n\t" \
        SP128_GRP(28, 3584, \
            "addq $64, %[ap0]\n\t" \
            "addq $4096, %[bp]\n\t" \
            "vbroadcastss 768(%[ap0]), %%ymm5\n\tvbroadcastss 256(%[ap0]), %%ymm4\n\t") \
        "jmp 2b\n\t" \
        ".p2align 4\n\t" "3:\n\t" \
        SP128_LAST(STORE_INSN) \
        "subq $12288, %[bp]\n\t" \
        "addq $832,   %[ap0]\n\t" \
        "addq $8,     %[xp]\n\t"  "addq $1024, %[cp]\n\t" \
        "movl $4, %[gc]\n\t" "decl %[ic]\n\t" \
        "jnz 1b\n\t" \
        : [ap0] "+&r"(ap0), [bs] "+&r"(bs), \
          [bp] "+&r"(bp), [xp] "+&r"(xp), [cp] "+&r"(cp), [ic] "=&r"(ic), [gc] "=&r"(gc) \
        : [ne] "r"(ne) \
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7", \
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory" \
    ); \
}

DEFINE_PANEL128(run_panel128_nt, "vmovntps",
    "prefetcht0 1024(%[ap0])\n\t" "prefetcht0 1536(%[ap0])\n\t")
DEFINE_PANEL128(run_panel128_u, "vmovups",
    "prefetcht0 1024(%[ap0])\n\t" "prefetcht0 1536(%[ap0])\n\t"
    "prefetchw 2048(%[cp])\n\t" "prefetchw 2112(%[cp])\n\t"
    "prefetchw 2560(%[cp])\n\t" "prefetchw 2624(%[cp])\n\t")

#endif

__attribute__((aligned(128)))
void challenge_gemm(const float * restrict A, const float * restrict B, float * restrict C,
                    int M, int N, int K) {
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 128) | (N ^ 128) | (K ^ 128)) == 0, 1)) {
        const int measuring = progress < WINDOWS * (SAMPLES + 2);
        const unsigned slot = measuring ? progress / (SAMPLES + 2) : best;
        float *base = buffers + ((uintptr_t)C & 64u) / sizeof(float);
        const unsigned far = (((uintptr_t)base - (uintptr_t)B + 16384u) & 65535u) < 32768u;
        float *buf = base + (slot ^ far) * DISTANCE;
        unsigned long long before = measuring ? cycles128() : 0;
        compute_xi_128_k8(A, buf);
        /* Use streaming stores only for complete aligned cache lines. */
        const int nt = ((uintptr_t)C & 63u) == 0;
        if (nt) {
            run_panel128_nt(A, B,      C, buf);
            run_panel128_nt(A, B + 32, C + 32, buf);
            run_panel128_nt(A, B + 64, C + 64, buf);
            run_panel128_nt(A, B + 96, C + 96, buf);
            __asm__ __volatile__("sfence" ::: "memory");
        } else {
            run_panel128_u(A, B,      C, buf);
            run_panel128_u(A, B + 32, C + 32, buf);
            run_panel128_u(A, B + 64, C + 64, buf);
            run_panel128_u(A, B + 96, C + 96, buf);
        }
        if (measuring) observe(slot, cycles128() - before);
        return;
    }
#endif
    cj_n128_v3_fallback(A, B, C, M, N, K);
}


