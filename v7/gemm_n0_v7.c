/* v7 (vvariahb, MIT): #22088 (Lexovian, MIT) + 2B C5 VEX remap on Ds/FC/FD/FE/En/Eo/Ep Ba Ping-Pong. */
/* Derived from autoprize entry #19642 by saatvik-viniak (MIT); WERR Zen 3 upgrades by Lexovian: one-time cold-hint MADV_HUGEPAGE+MADV_POPULATE_WRITE + dt8 (8-row N=1) + ou4 (4-row K=1) + rk2 (K=2) + rk4 (K=4) + n8f (8x8x8) + branchless sq/os + n==8 direct EA + wn k>=24 + r2 Dz(n>=128) + 2-level Strassen(617..1024) + unlocked m=3..6 r3/DT/Dz gate + J=224 snap + n=160 EI + n7 2x7 & n4 3x4 transposed-B asm + hugepage cd. */
/* Derived from autoprize entry #18276 by SohaibAli9; changes by saatvik-viniak: K=1 outer; tiny-k CF; r1 Dk tail fix; slab m>=12; one-pass Strassen-Winograd level for min dim>=320 replaces the 481..520 route; K=1 outer ported from apullin #13880; n==17 gate k>=16; n==31 as 16+15; huge pages for the static buffers as in #18276; wn split at 128; n==25 as 24+1; Strassen core at split sizes of 16/32, leftovers direct; slab rule by n*k for m 12..23; Strassen from 309; n==7 via nt; 9x9 small path; route crossovers for n 5..6, 1..12 rows and k<16; k-outer routes by n*k and n%32; EH from 24 rows, not at n 36..43; EK from 16 rows or whole 4-row blocks; no 192-wide s6 split at k 225..240; no prefetch in the two-column path; row tails of the 24+8 tile as 2+2; width 25..27 split at m>15; widths 17, 26, 33 split as 16+1, 24+2, 32+1 + seed-swap ticket s05 */
/* SPDX-License-Identifier: MIT
Changes by SohaibAli9 to zmtrx #17555. Derived from Lexovian #16812 #16887 #12646 #7768, apullin #13880 #12542 champ_n128_v6, tcb_dna #13343 #12186 #12948 #12463 #3541 #4599, tugay #12854 #12348 #3119, saatvik-viniak #12672 #4671, CubeJerry #2176, oddstride-ai-617 #11410, RoaringRagnar #11563, cedarloop27 #12162.
MIT License

Copyright (c) 2026 AutoPrize & Contributors (sgemm-claude, muatfan-Najm, CubeJerry, rpinho, zianyan)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
#include<stdint.h>
#include<string.h>
#if defined(__x86_64__)&&defined(__AVX2__)&&defined(__FMA__)
#include<immintrin.h>
#include<sys/mman.h>
#define Q0(...)__attribute__((__VA_ARGS__))
typedef __m256 V;typedef __m128 AI;typedef long L;typedef float*I;typedef float*Y;
#define Ac I restrict
#define Ai Y restrict
#define IN static inline Q0(always_inline)
#define LO static Q0(noinline,noclone)
#define A6 Q0(aligned(64))
#define A7 Q0(aligned(128))
#define A8 LO Q0(aligned(256))void
#define LV LO A7 void
#define F1 LO void
#define IV IN void
#define AL _Alignas(64)
#define Af AL float
#define BS Q0(optimize("no-tree-vectorize"))
#define AS __asm__ volatile
#define Aa(x)__asm__("":"+x"(x))
#define AO(x)(L)(uintptr_t)(x)
#define G3 I a,I b,Y c
#define GR Ac a,Ac b,Ai c
#define G6 G3,L m,L n,L k
#define Ak GR,L m,L n,L k
#define NK L n,L k
#define B a,b,c
#define Au a+i*k,b,c+i*n,n,k
#define O m,n,k
#define S return;
#define F0(i,n)for(L i=0;i<(n);++i)
#define E(i,n)_Pragma("GCC unroll 16")for(int i=0;i<(n);++i)
#define U1 _Pragma("GCC unroll 1")
#define U2 _Pragma("GCC unroll 2")
#define EX(x,c)__builtin_expect((x),(c))
#define C _mm256_loadu_ps
#define ST _mm256_storeu_ps
#define LA _mm256_load_ps
#define SA _mm256_store_ps
#define Z0 _mm256_setzero_ps()
#define SP _mm256_broadcast_ss
#define f _mm256_fmadd_ps
#define FN _mm256_fnmadd_ps
#define AD _mm256_add_ps
#define SH _mm256_shuffle_ps
#define UL _mm256_unpacklo_ps
#define UH _mm256_unpackhi_ps
#define I1 _mm256_insertf128_ps
#define C1 _mm256_castps128_ps256
#define C2 _mm256_castps256_ps128
#define E1(x)_mm256_extractf128_ps(x,1)
#define L4 _mm_loadu_ps
#define S4 _mm_storeu_ps
#define PV _mm256_permutevar8x32_ps
#define CS _mm256_castsi256_ps
#define GT _mm256_cmpgt_epi32
#define S1 _mm256_set1_epi32
#define SR _mm256_setr_epi32
#define Bv SR(0,1,2,3,4,5,6,7)
#define AN _mm256_and_ps
#define Cl _mm256_add_epi32
#define P4 _mm_permute_ps
#define CO _mm_shuffle_ps
#define B4 _mm_movehl_ps
#define Ct _mm_storel_epi64
#define Cq _mm_castps_si128
#define Bw _mm_cvtss_f32
#define PF(p)_mm_prefetch((char*)(p),_MM_HINT_T0)
#define BF __builtin_fmaf
#define W "+&r"
#define VF "vfmadd231ps"
#define VM "vmulps"
#define VU "vmovups"
#define VA "vmovaps"
#define VN "vmovntps"
#define C6 "cc","memory","ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15"
#define Ab(o,a,b,c)o" %%ymm"#a",%%ymm"#b",%%ymm"#c"\n"
#define OM(o,m,b,c)o" "m",%%ymm"#b",%%ymm"#c"\n"
#define AU(a,b,c)Ab(VF,a,b,c)
#define F2(a,x,y,p,q)AU(a,x,p)AU(a,y,q)
#define F4(a,b,x,y,p,q,r,s)F2(a,x,y,p,q)F2(b,x,y,r,s)
#define AY(a,b,c)Ab("vfnmadd231ps",a,b,c)
#define NM(m,b,c)OM("vfnmadd231ps",m,b,c)
#define AW(a,b,c)Ab("vaddps",a,b,c)
#define A4(a,b,x,y,p,q,r,s)AW(a,x,p)AW(a,y,q)AW(b,x,r)AW(b,y,s)
#define AF(a,b,c,d,e,f,g)AW(a,b,c)AW(d,e,f)AU(f,c,g)
#define Cg(r)AW(1,6,4)AW(0,2,5)AU(5,4,r)AW(1,7,1)AW(0,3,0)
#define AM(m,b,c)OM("vaddps",m,b,c)
#define AJ(a,b,c)Ab("vsubps",a,b,c)
#define SM(m,b,c)OM("vsubps",m,b,c)
#define AX(m,r)VA" "m",%%ymm"#r"\n"
#define GP(o,p,a,b)AX(#o"(%"#p")",a)AX(#o"+32(%"#p")",b)
#define AT(m,r)VU" "m",%%ymm"#r"\n"
#define UP(o,p,r)AT(#o"(%"#p")",r)
#define N(r,o,p)VA" %%ymm"#r","#o"(%"#p")\n"
#define AK(r,m)VU" %%ymm"#r","m"\n"
#define QP(r,o,p)AK(r,#o"(%"#p")")
#define AP(m,r)"vbroadcastss "m",%%ymm"#r"\n"
#define X(o,p,r)AP(#o"(%"#p")",r)
#define AH(r)"vxorps %%xmm"#r",%%xmm"#r",%%xmm"#r"\n"
#define Z4(a,b,c,d)AH(a)AH(b)AH(c)AH(d)
#define Z8 Z4(0,1,2,3)Z4(4,5,6,7)
#define CD Z8 Z4(8,9,10,11)
#define L1 "jmp 1f\n.p2align 6\n.space 32,0x90\n1:\n"
#define L9 "jmp 1f\n.p2align 7\n.space 96,0x90\n1:\n"
#define R(v,r)"addq "v",%"#r"\n"
#define Ad(v,a,b)R(v,a)R(v,b)
#define BM(v,a,b,c)Ad(v,a,b)R(v,c)
#define As(v,a,b,c,d)Ad(v,a,b)Ad(v,c,d)
#define SQ(v,r)"subq "v",%"#r"\n"
#define BH(v,a,b)SQ(v,a)SQ(v,b)
#define MQ(m,r)"movq "m",%"#r"\n"
#define LQ(m,r)"leaq "m",%"#r"\n"
#define SF(i,a,b,c)"vshufps $"#i",%%ymm"#a",%%ymm"#b",%%ymm"#c"\n"
#define BD(r,t)"vextractf128 $1,%%ymm"#r",%%xmm"#t"\nvaddps %%xmm"#t",%%xmm"#r",%%xmm"#r"\n"
#define Cz(a,b,c,d,e,i,f,j,g,h)"vunpcklps %%ymm"#b",%%ymm"#a",%%ymm"#e"\nvunpckhps %%ymm"#b",%%ymm"#a",%%ymm"#i"\n"AW(i,e,e)"vunpcklps %%ymm"#d",%%ymm"#c",%%ymm"#f"\nvunpckhps %%ymm"#d",%%ymm"#c",%%ymm"#j"\n"AW(j,f,f)SF(0x44,f,e,g)SF(0xEE,f,e,h)AW(h,g,g)BD(g,h)
#define DA(a,b,c,d)Cz(a,b,c,d,12,13,14,15,0,1)
#define P0(m)"prefetcht0 "m"\n"
#define PW(m)"prefetchw "m"\n"
#define Ag(s,a,b,c,d,p)s" %%ymm"#a",("p")\n"s" %%ymm"#b",32("p")\n"s" %%ymm"#c",64("p")\n"s" %%ymm"#d",96("p")\n"
#define Am(a,b,c,d,p,r)AK(a,"("p")")AK(b,"32("p")")AK(c,"64("p")")AK(d,"("p","r")")
#define BC(a,b,c,d,p,r)AM("("p")",a,a)AM("32("p")",b,b)AM("64("p")",c,c)AM("("p","r")",d,d)
#define Az(d,g,a,b,c,e){Y _d=(d)+32*(g);SA(_d,c);SA(_d+8,e);SA(_d+16,a);SA(_d+24,b);}
#define A0(a,b,x)f(SH(a,b,0x88),SH(a,b,0xdd),x)
#define TJ(r)"test %"#r",%"#r"\njz 2f\n"
#define DJ(r)"decq %"#r"\njnz 1b\n"
#define JZ(r,l)"test %"#r",%"#r"\njz "#l"\n"
#define DQ(r,l)"decq %"#r"\njnz "#l"\n"
#define C4(s,a,b,c,d)VA" %%ymm"#s",%%ymm"#a"\n"VA" %%ymm"#s",%%ymm"#b"\n"VA" %%ymm"#s",%%ymm"#c"\n"VA" %%ymm"#s",%%ymm"#d"\n"
IN V mt(L v){return CS(GT(Bv,S1((int)v)));}IN V mr(L k){return CS(GT(S1((int)((k-1)%8+1)),SR(7,6,5,4,3,2,1,0)));}IV tl(G3,NK,L bs,L d,L e,int h,int w,int ad,L rt){V x[12],y[6];
#define CL(j)((j)==w-1?e:8*(j))
#define Ao(M,c)do{V v[12];E(j,w)v[j]=C(b+(M)*bs+CL(j));if(w==3){__asm__("":"+x"(v[0]),"+x"(v[1]),"+x"(v[2]));}if(w==2){__asm__("":"+x"(v[0]),"+x"(v[1]));}if(w==1)Aa(v[0]);E(i,h){V u=SP(a+i*k+(M));E(j,w)c[i*w+j]=f(u,v[j],c[i*w+j]);}}while(0)
if(h*w>6){V t[12];E(j,w)AS(VU" %1,%0":"=x"(t[j]):"m"(*(__m256_u*)(b+CL(j))));E(i,h){V u;AS("vbroadcastss %1,%0":"=x"(u):"m"(a[i*k]));E(j,w)AS(VM" %2,%1,%0":"=x"(x[i*w+j]):"x"(u),"x"(t[j]));}}else{E(i,h*w)x[i]=Z0;}L p=(h*w>6);if(h==1&&w==2&&d>=16){V z0[2]={0},z1[2]={0};E(i,2)y[i]=Z0;U1 for(p=0;p+3<d;p+=4){Ao(p,x);Ao(p+1,y);Ao(p+2,z0);Ao(p+3,z1);}E(i,2)x[i]=(x[i]+y[i])+(z0[i]+z1[i]);}else if(h*w<=6&&d>=16){E(i,h*w)y[i]=Z0;U1 for(p=0;p+1<d;p+=2){Ao(p,x);Ao(p+1,y);}E(i,h*w)x[i]+=y[i];}if(w==4||(w==2&&h>=4)||(w==3&&h==4&&__builtin_constant_p(bs)&&bs==24)){U2 for(;p<d;++p)Ao(p,x);}else{U1 for(;p<d;++p)Ao(p,x);}if(ad){E(i,h)E(j,w)x[i*w+j]+=C(c+i*n+(j==w-1?rt:8*j));}E(i,h)E(j,w)ST(c+i*n+(j==w-1?rt:8*j),x[i*w+j]);}F1 Dq(G6,L e){L i=0;
#define Bi(h)tl(Au,n,k,e,h,3,0,e)
for(;m-i>=10||m-i==8||m-i==7||m-i==4;i+=4)Bi(4);for(;m-i>=3;i+=3)Bi(3);if(m-i==2)Bi(2);if(m-i==1)Bi(1);}F1 EL(G3,NK,L e){tl(B,n,k,n,k,e,3,2,0,e);}F1 FB(G6,L rt){for(L p=0;p<k;p+=144){L d=k-p<144?k-p:144,i=0;for(;i+6<=m;i+=6)tl(a+i*k+p,b+p*n,c+i*n,n,k,n,d,rt,6,2,p!=0,rt);for(;i<m;i++)tl(a+i*k+p,b+p*n,c+i*n,n,k,n,d,rt,1,2,p!=0,rt);}}F1 Es(G6,L e){L i=0;
#define DO(h)tl(Au,n,k,e,h,2,0,e)
for(;m-i>=10||m-i==6;i+=6)DO(6);if(m-i==9||m-i==5){DO(5);i+=5;}for(;m-i>=4;i+=4)DO(4);if(m-i==3)EL(Au,e);if(m-i==2)DO(2);if(m-i==1)DO(1);}IV CF(G6,L e){if(k>4096)FB(B,O,e);else Es(B,O,e);}enum{KC=192};F1 EY(I b,Y c,L d,L n,L rt){F0(a,d){E(j,3)SA(c+24*a+8*j,C(b+a*n+(j==2?rt:8*j)));}}F1 Er(Ak,L rt){Af bf[KC*24];for(L p=0;p<k;p+=KC){L d=k-p<KC?k-p:KC,i=0;EY(b+p*n,bf,d,n,rt);for(;m-i>=10||m-i==8||m-i==7||m-i==4;i+=4)tl(a+i*k+p,bf,c+i*n,n,k,24,d,16,4,3,p!=0,rt);for(;i<m;i+=3)tl(a+i*k+p,bf,c+i*n,n,k,24,d,16,3,3,p!=0,rt);}}IN AI s4(V a,V b,V c,V d){V u=UL(a,b)+UH(a,b),v=UL(c,d)+UH(c,d),w=SH(u,v,0x44)+SH(u,v,0xee);return C2(w)+E1(w);}IN float hs(V x){AI u=C2(x)+E1(x);u+=B4(u,u);return Bw(u+CO(u,u,85));}IV D7(V*x,Y c,L n,int h){E(i,h-1)ST(c+i*n,x[i]);V t=x[h-1];S4(c+(h-1)*n,C2(t));S4(c+h*n-4,C2(PV(t,Cl(S1((int)n),SR(-4,-3,-2,-1,0,0,0,0)))));}IV nt(G3,NK,int h,V lt){V x[13]={0},y[6]={0};
#define NS(M,c)do{V v=C(b+(M)*n);if(h<=6)Aa(v);E(i,h)c[i]=f(v,SP(a+i*k+(M)),c[i]);}while(0)
L p=0;if(h==1&&k>=16){V s[8]={0};for(;p+8<k;p+=8){E(t,8)s[t]=f(C(b+(p+t)*n),SP(a+p+t),s[t]);}x[0]=((s[0]+s[1])+(s[2]+s[3]))+((s[4]+s[5])+(s[6]+s[7]));}else if(h==2&&k>=16){V z0[2]={0},z1[2]={0};for(;p+4<k;p+=4){NS(p,x);NS(p+1,y);NS(p+2,z0);NS(p+3,z1);}E(i,2)x[i]=(x[i]+y[i])+(z0[i]+z1[i]);}else if(h<=6&&k>=16){for(;p+2<k;p+=2){NS(p,x);NS(p+1,y);}E(i,h)x[i]+=y[i];}if(h>=7||(h>=3&&k<16)){E(i,h)x[i]=lt*SP(a+i*k+k-1);if(h==3){_Pragma("GCC unroll 3")for(;p<k-1;p++)NS(p,x);}else if(h==7||h==6||h==8){U2 for(;p<k-1;p++)NS(p,x);}else{U1 for(;p<k-1;p++)NS(p,x);}}else{for(;p<k-1;p++)NS(p,x);E(i,h)x[i]=f(lt,SP(a+i*k+k-1),x[i]);}D7(x,c,n,h);}IN V nl(I b,NK){return PV(C(b+k*n-8),_mm256_sub_epi32(SR(8,9,10,11,12,13,14,15),S1((int)n)));}
#define BE(c,a,h)LO a void c(G3,NK){nt(B,n,k,h,nl(b,n,k));}
BE(Ee,,3)BE(EU,,6)BE(Ed,,4)BE(EV,,5)BE(ET,A6,7)IV Ev(Ac a,Ac H,Ai c,NK,int h){V x[13],b0=LA(H);Aa(b0);E(i,h)x[i]=b0*SP(a+i*k);U2 for(L p=1;p<k;++p){V v=LA(H+8*p);Aa(v);E(i,h)x[i]=f(v,SP(a+i*k+p),x[i]);}D7(x,c,n,h);}LO A7 BS void dt(G3,L m,L k){L i=0;if(k>=8&&k<2048){L lt=k-8;V v=AN(C(b+lt),mr(k));for(;i+8<=m;i+=8){V x[8];E(t,8)x[t]=C(a+(i+t)*k+lt)*v;L p=0;for(;p+8<lt;p+=16){V u=C(b+p),w=C(b+p+8);E(t,8)x[t]=f(C(a+(i+t)*k+p),u,x[t]);E(t,8)x[t]=f(C(a+(i+t)*k+p+8),w,x[t]);}if(p<lt){V u=C(b+p);E(t,8)x[t]=f(C(a+(i+t)*k+p),u,x[t]);}S4(c+i,s4(x[0],x[1],x[2],x[3]));S4(c+i+4,s4(x[4],x[5],x[6],x[7]));}for(;i+4<=m;i+=4){V x[4],y[4]={0};E(t,4)x[t]=C(a+(i+t)*k+lt)*v;L p=0;for(;p+8<lt;p+=16){V u=C(b+p),w=C(b+p+8);E(t,4){x[t]=f(C(a+(i+t)*k+p),u,x[t]);y[t]=f(C(a+(i+t)*k+p+8),w,y[t]);}}if(p<lt){E(t,4)x[t]=f(C(a+(i+t)*k+(p)),C(b+p),x[t]);}S4(c+i,s4(x[0]+y[0],x[1]+y[1],x[2]+y[2],x[3]+y[3]));}}for(;i<m;i++){V s[8]={0};L p=0;for(;p+64<=k;p+=64){E(t,8)s[t]=f(C(a+i*k+p+8*t),C(b+p+8*t),s[t]);}for(;p+16<=k;p+=16){s[0]=f(C(a+i*k+p),C(b+p),s[0]);s[1]=f(C(a+i*k+p+8),C(b+p+8),s[1]);}float r=hs(((s[0]+s[1])+(s[2]+s[3]))+((s[4]+s[5])+(s[6]+s[7])));U1 for(;p<k;p++)r+=a[i*k+p]*b[p];c[i]=r;}}F1 tc(G3,L m,L k){__m256i d=SR(0,0,1,1,2,2,3,3),e=SR(4,4,5,5,6,6,7,7);V mk=mr(k);for(L bs=0;bs<m;bs+=4){L i=bs+4<=m?bs:m-4;V x[4],y[4];E(t,4){V u=AN(C(a+(i+t)*k+k-8),mk);x[t]=PV(u,d)*C(b+2*k-16);y[t]=PV(u,e)*C(b+2*k-8);}for(L p=0;p+8<k;p+=8){V v=C(b+2*p),w=C(b+2*p+8);E(t,4){V u=C(a+(i+t)*k+p);x[t]=f(PV(u,d),v,x[t]);y[t]=f(PV(u,e),w,y[t]);}}E(t,4){V u=x[t]+y[t];AI AV=C2(u)+E1(u);Ct((__m128i_u*)(c+2*(i+t)),Cq(AV+B4(AV,AV)));}}}
#define MF _mm_fmadd_ps
#define MB _mm_broadcast_ss
#define Cw(q,v)do{if(n==4)S4(q,v);else{Ct((__m128i_u*)(q),Cq(v));if(n==3)_mm_store_ss((q)+2,B4(v,v));}}while(0)

#define Bj(d,p,a,b,c,e,f,g,i,j,k,l,m,h)AP(b,2)AP(c,7)AX(#d"-96(%"#p")",1)AX(#d"-128(%"#p")",0)F2(0,5,4,12,8)F2(1,4,5,9,13)AX(#d"-64(%"#p")",6)AP(e,3)F2(6,4,5,10,14)AX(#d"-32(%"#p")",1)F2(1,5,4,15,11)AP(a,6)GP(d,p,4,5)AF(5,6,0,4,2,1,8)GP(d+64,p,0,1)AF(5,7,5,4,3,4,12)Cg(9)AP(g,5)AP(f,4)AU(0,1,13)AX(#d"+128(%"#p")",0)F2(0,4,5,10,14)AX(#d"+160(%"#p")",1)F2(1,5,4,15,11)GP(d+192,p,0,1)F4(0,1,4,5,8,12,9,13)i GP(d+256,p,4,5)j AF(5,6,0,4,2,1,10)GP(d+320,p,0,1)k AF(5,7,5,4,3,4,14)l Cg(11)h AU(0,1,15)m
#define WG(d,p,a,b,c,e,f,g,h)Bj(d,p,a,b,c,e,f,g,"","","","","",h)
#define Ax(t,d,h)WG(d,6,"0+"#t"(%0)","4+"#t"(%0)","0+"#t"(%1)","4+"#t"(%1)","12+"#t"(%0)","12+"#t"(%1)",h)
#define BX(o,s,r)OM(VF,#o"(%6)",s,r)
#define By(o,s,a,b,c,d)BX(o,s,a)BX(o+32,s,b)BX(o+64,s,c)BX(o+96,s,d)
#define BR(o,p,r)AM(#p"(%6)",8,14)AM(#o"(%6)",9,15)AU(15,14,r)
enum{NC=1024,WK=192,WM=320,BP=128,FI=4176,FG=4272,FH=864,Dv=1008,Dw=1952};static union{struct{union{struct{Af y[4][FI];Af b[BP*32+64];Af x[BP+8];Af e[32];Af v[4][32];Af a[BP*BP+640];Af t[4][3][FG];Af p[BP*BP+640];Af q[BP+8];};Af s[Dw+4096+128];};AL V wn[WK*4+16];Af wr[WM+8];Af oc[2048];Af eb[384*8];Af ob[5][68640];}s;char _h[2097152];}Do Q0(aligned(2097152));_Static_assert(sizeof(Do.s)<=2097152,"S3U");static _Alignas(1<<21)float XS[5600000],XS2[1400000];static int hpi,sl;static Q0(noinline,cold) void ihp(void){hpi=1;
#if defined(__linux__)&&defined(MADV_HUGEPAGE)
madvise(&Do,sizeof(Do),MADV_HUGEPAGE);madvise(&Do,sizeof(Do),23);madvise(XS,sizeof(XS),MADV_HUGEPAGE);madvise(XS,sizeof(XS),23);madvise(XS2,sizeof(XS2),MADV_HUGEPAGE);madvise(XS2,sizeof(XS2),23);
#endif
}
#define U (Do.s)
#define S2(s,a,b,o,p)s" %%ymm"#a","#o"(%"#p")\n"s" %%ymm"#b","#o"+32(%"#p")\n"
#define DI X(0,7,2)X(4,7,3)GP(0,11,0,1)MQ("(%10)",8)A4(0,1,2,3,8,12,9,13)GP(64,11,0,1)A4(0,1,2,3,10,14,11,15)LQ("448(%11)",6)
#define CJ MQ("%1",0)R("24(%10)",0)MQ("%0",1)R("32(%10)",1)LQ("(%2,%3,2)",2)R("$8",7)SQ("$2",4)"cmp $2,%4\njge 8b\n"
#define CG(x)L9 P0("(%0,%5)")Ax(0,0,X(24,1,5)X(24,0,4))Ax(16,512,X(40,1,5)X(40,0,4))P0("(%1,%5)")Ax(32,1024,X(56,0,4)X(56,1,5))Ax(48,1536,Ad("$64",0,1)R("$2048",6)x)
#define CE "3:\n"X(0,0,4)X(0,1,5)GP(-128,6,0,1)GP(-64,6,2,3)F4(0,1,4,5,8,12,9,13)F4(2,3,4,5,10,14,11,15)Ad("$4",0,1)R("$128",6)DQ(8,3b)
#define Ch W(ap),W(aq),W(c),W(ns),W(m),W(pf),"=&r"(H),W(rw),"=&r"(ct),"=&r"(tp):"r"(cg),"r"(ng)
LV wr(I a,Y c,L m,NK,L d,V*ng,I rw,L rt,int ad){if(m<=0)S I ap=a,aq=a+k;V*H;L ns=n*4,pf=8*k,ct,tp,cg[]={d/16,(d&15)/4,d&3,4*(k-d),4*k,ad};AS("cmp $2,%4\njl 10f\n.p2align 6\n8:\ncmp $4,%4\njge 7f\nxor %5,%5\njmp 6f\n7:\n"LQ("(%2,%3,2)",9)PW("(%9)")PW("64(%9)")PW("(%9,%3)")PW("64(%9,%3)")"6:\n"DI JZ(8,15f)X(8,0,4)X(8,1,5)CG("")"subq $1,%8\njz 15f\n"X(8,1,5)X(8,0,4)"jmp 1b\n15:\n"MQ("8(%10)",8)JZ(8,16f)"17:\n"X(8,0,4)X(8,1,5)Ax(0,0,"")Ad("$16",0,1)R("$512",6)DQ(8,17b)"16:\n"MQ("16(%10)",8)JZ(8,4f)CE"4:\n"LQ("(%2,%3)",9)"cmpq $0,40(%10)\nje 21f\n"BC(8,9,10,11,"%2","%12")BC(12,13,14,15,"%9","%12")"21:\n"Am(8,9,10,11,"%2","%12")Am(12,13,14,15,"%9","%12")CJ"10:\ncmp $1,%4\njne 99f\n"X(0,7,10)AM("(%11)",10,0)AM("32(%11)",10,1)AM("64(%11)",10,2)AM("96(%11)",10,3)LQ("448(%11)",6)MQ("(%10)",8)"shl $2,%8\nadd 8(%10),%8\n"JZ(8,12f)"11:\n"X(8,0,12)X(0,0,8)X(4,0,9)By(-128,12,0,1,2,3)BR(0,32,0)BR(64,96,1)X(12,0,12)By(128,12,2,3,0,1)BR(256,288,2)BR(320,352,3)R("$16",0)R("$512",6)DQ(8,11b)"12:\n"MQ("16(%10)",8)JZ(8,14f)"13:\n"X(0,0,8)By(-128,8,0,1,2,3)R("$4",0)R("$128",6)DQ(8,13b)"14:\ncmpq $0,40(%10)\nje 22f\n"BC(0,1,2,3,"%2","%12")"22:\n"Am(0,1,2,3,"%2","%12")"99:\n":Ch,"r"(rt*4):C6);}LV EJ(I a,Y c,L m,NK,L d,V*ng,I rw){I ap=a,aq=a+k;if(m>=2){V*H;L ns=n*4,pf=8*k,ct,tp,e=(d>>2)-1,cg[]={e>>2,e&3,d&3,4*(k-d),4*k};AS(".p2align 6\n8:\ncmp $4,%4\njge 6f\nxor %5,%5\n6:\n"DI X(8,0,4)X(8,1,5)JZ(8,15f)CG(X(8,1,5)X(8,0,4))DQ(8,1b)"15:\n"MQ("8(%10)",8)JZ(8,16f)"17:\n"Ax(0,0,Ad("$16",0,1)R("$512",6)X(8,1,5)X(8,0,4))DQ(8,17b)"16:\n"MQ("16(%10)",8)"test %8,%8\njnz 18f\n"Bj(0,6,"0(%0)","4(%0)","0(%1)","4(%1)","12(%0)","12(%1)",LQ("(%2,%3)",9),S2(VN,8,9,0,2),S2(VN,12,13,0,9),VN" %%ymm10,64(%2)\n",S2(VN,14,15,64,9)Ad("$16",0,1),VN" %%ymm11,96(%2)\n")"jmp 19f\n18:\n"Ax(0,0,"")Ad("$16",0,1)R("$512",6)CE LQ("(%2,%3)",9)Ag(VN,8,9,10,11,"%2")Ag(VN,12,13,14,15,"%9")"19:\n"CJ:Ch:C6);}if(m)wr(ap,c,1,n,k,d,ng,rw,24,0);}
#define BB(Z,H,d,e,f,g,b,c,a)X(Z,1,13)X(Z,0,12)UP(0,H,14)UP(32,H,15)N(14,d,4)N(15,e,4)b F4(14,15,12,13,0,4,1,5)UP(64,H,14)AT("(%"#H",%7)",15)N(14,f,4)N(15,g,4)c F4(14,15,12,13,2,6,3,7)a
LV wp(Ac Q,Ac G,Ac b,Ai c0,Ai c1,L n,L d,L w,L rt,V*restrict ng,V*restrict bf,int ad){I b0=b,b1=b+n;char*q=(char*)bf+128;L ct=w>>2,ns=n*4,n2=n*8,rb=rt*4,cg[6]={d-w,AO(ng),AO(c0),AO(c1),ad,ns};AS(CD TJ(5)L1 BB(0,2,0,64,256,320,"","",R("%6",2))BB(8,2,-128,-96,-64,-32,"","",R("%6",2))BB(4,3,32,96,288,352,NM("(%4)",14,8)NM("64(%4)",15,9),NM("256(%4)",14,10)NM("320(%4)",15,11),R("%6",3))BB(12,3,192,224,128,160,"","",R("%6",3))Ad("$16",0,1)R("$512",4)DJ(5)"2:\n"MQ("(%8)",5)JZ(5,4f)MQ("40(%8)",3)"3:\n"BB(0,2,-128,-96,-64,-32,"","","")Ad("$4",0,1)R("%3",2)R("$128",4)DQ(5,3b)"4:\n"MQ("8(%8)",5)Ag(VA,8,9,10,11,"%5")MQ("16(%8)",0)MQ("24(%8)",1)"cmpq $0,32(%8)\nje 8f\n"BC(0,1,2,3,"%0","%7")BC(4,5,6,7,"%1","%7")"8:\n"Am(0,1,2,3,"%0","%7")Am(4,5,6,7,"%1","%7"):W(Q),W(G),W(b0),W(b1),W(q),W(ct):"r"(n2),"r"(rb),"r"(cg):C6);}IV wb(I e,I b,Y c,L m,NK,L P,L d,L p,L cs,L wd,int Q){V*ng=U.wn,*bf=ng+10;Y rw=U.wr;L w=d&~3L,w6=d&~15L,i=2;
#define Ci(u,v,a){V _u=(u),_v=(v);a=FN(SH(_u,_v,0x88),SH(_u,_v,0xdd),a);}
#define B0(q,r,a,o)Ci(SH(C(q+(o)),C(q+(o)+8),0x44),SH(C(r+(o)),C(r+(o)+8),0x44),a)
#define Bu(q,r,a)if(w6+8<=w)Ci(SH(C(q+w6),Z0,0x44),SH(C(r+w6),Z0,0x44),a)
#define Bo(q,r,a,x){AI _s=C2(a)+E1(a),_r=P4(_s,0x88)+P4(_s,0xdd);float K=Bw(_r),x1=Bw(CO(_r,_r,1));L ts=w6+8<=w?w6+8:w6;if(ts<w){K=BF(-q[ts],q[ts+1],K);x1=BF(-r[ts],r[ts+1],x1);}rw[x]=K;rw[x+1]=x1;}
for(;i+4<=m;i+=4){I M=e+i*P,p1=M+P,p2=p1+P,p3=p2+P;V Q=Z0,G=Z0;for(L t=0;t<w6;t+=16){B0(M,p1,Q,t)B0(p2,p3,G,t)}Bu(M,p1,Q)Bu(p2,p3,G)Bo(M,p1,Q,i)Bo(p2,p3,G,i+2)}for(;i+2<=m;i+=2){I M=e+i*P,p1=M+P;V Q=Z0;for(L t=0;t<w6;t+=16)B0(M,p1,Q,t)Bu(M,p1,Q)Bo(M,p1,Q,i)}if(i<m){I M=e+i*P;float K=0;for(L t=0;t<w;t+=4)K=BF(-M[t],M[t+1],K);rw[i]=K;}int g=(p==0&&!Q&&d==k&&d>=16&&((uintptr_t)c&63)==0&&(n&15)==0&&m*cs>=8192);for(L ps=0;ps<cs;ps+=32){L j=(!Q&&k<=WK&&ps+32>wd&&wd>=32)?wd-32:ps,rt=wd-j<32?wd-j-8:24;wp(e,e+P,b+p*n+j,c+j,c+n+j,n,d,w,rt,ng,bf,p!=0||Q);if(m>2){if(g&&rt==24&&((j&15)==0))EJ(e+2*P,c+2*n+j,m-2,n,P,d,ng,rw+2);else wr(e+2*P,c+2*n+j,m-2,n,P,d,ng,rw+2,rt,p!=0||Q);}}if(g)_mm_sfence();}F1 wc(Ak,L P,L cs,L wd,int Q){Af pk[m*WK];for(L p=0;p<k;){L d=k-p;if(d>WK)d=128;L e=(d+15)&~15L;F0(i,m){I r=a+i*P+p;Y ds=pk+i*e;L t=0;for(;t+16<=d;t+=16){SA(ds+t,C(r+t));SA(ds+t+8,C(r+t+8));}for(;t+8<=d;t+=8)SA(ds+t,C(r+t));if(t<d){if(d>=8)ST(ds+d-8,C(r+d-8));else for(;t<d;t++)ds[t]=r[t];}}wb(pk,b,c,O,e,d,p,cs,wd,Q);p+=d;}}F1 wn(Ak,L P,L cs,L wd,int Q){if((cs>=256||(cs>=96&&(P&511)==0))&&k>WK&&m>=64){wc(B,O,P,cs,wd,Q);S}for(L p=0;p<k;){L d=k-p;if(d>WK)d=128;wb(a+p,b,c,O,P,d,p,cs,wd,Q);p+=d;}}
#define Bd(o,p,v,a,b,c)OM(VF,#o"(%"#p")",v,a)OM(VF,#o"(%"#p",%7)",v,b)OM(VF,#o"(%"#p",%7,2)",v,c)
#define BJ(o,v)Bd(o,0,v,0,1,2)Bd(o,1,v,3,4,5)Bd(o,2,v,6,7,8)Bd(o,3,v,9,10,11)
#define Bq(a,b,c,d,t)DA(a,b,c,d)"vmovss %%xmm0,(%6)\n"R("%0",6)"vextractps $1,%%xmm0,(%6)\n"R("%0",6)"vextractps $2,%%xmm0,(%6)\n"R("%0",6)"vextractps $3,%%xmm0,(%6)\n"t
LV oe(Ak){Y cl=U.oc;L fl=k&~7L;if(n>=64){F0(p,fl){if(p+12<k)PF(b+(p+12)*n);cl[p]=b[p*n];}}else F0(p,fl)cl[p]=b[p*n];if(fl<k){SA(cl+fl,Z0);for(L p=fl;p<k;p++)cl[p+8-(k-fl)]=b[p*n];}if(m>=12){L ks=k*4,ns=n*4,c2=fl>>4,cg[4]={(fl>>3)&1,((k-8)-fl)*4,fl<k,ns};for(L i=0;i<m;i+=12){L r=i+12<=m?i:m-12,ct=c2;I Q=a+r*k,a3=Q+3*k,d=a3+3*k,e=d+3*k,cp=cl;Y oc=c+r*n;AS(CD TJ(5)L1 GP(0,4,12,13)BJ(0,12)BJ(32,13)R("$64",4)As("$64",0,1,2,3)DJ(5)"2:\ncmpq $0,(%8)\nje 3f\n"AX("(%4)",12)BJ(0,12)R("$32",4)As("$32",0,1,2,3)"3:\ncmpq $0,16(%8)\nje 4f\n"MQ("8(%8)",5)As("%5",0,1,2,3)AX("(%4)",12)BJ(0,12)"4:\n"MQ("24(%8)",0)Bq(0,1,2,3,R("%0",6))Bq(4,5,6,7,R("%0",6))Bq(8,9,10,11,""):W(Q),W(a3),W(d),W(e),W(cp),W(ct),W(oc):"r"(ks),"r"(cg):C6);}S}if(m>=8){for(L i=0;i<m;i+=8){L r=i+8<=m?i:m-8;V s[8]={0};U1 for(L p=0;p<fl;p+=8){V v=LA(cl+p);E(h,8)s[h]=f(C(a+(r+h)*k+p),v,s[h]);}if(fl<k){V v=LA(cl+fl);E(h,8)s[h]=f(C(a+(r+h)*k+k-8),v,s[h]);}_Alignas(16)float t[8];_mm_store_ps(t,s4(s[0],s[1],s[2],s[3]));_mm_store_ps(t+4,s4(s[4],s[5],s[6],s[7]));E(h,8)c[(r+h)*n]=t[h];}S}F0(i,m){float s=0;F0(p,k)s=BF(a[i*k+p],b[p*n],s);c[i*n]=s;}}IV Dr(I b,V*v,int w){if(w==2){V a=C(b),d=C(b+8);v[0]=_mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(SH(a,d,0x88)),0xd8));v[1]=_mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(SH(a,d,0xdd)),0xd8));S}V r[4];E(t,4){L o=t*w-(t==3&&w==3);r[t]=I1(C1(L4(b+o)),L4(b+o+4*w),1);}if(w==3)r[3]=_mm256_permute_ps(r[3],0x39);V c=UL(r[0],r[1]),e=UH(r[0],r[1]),g=UL(r[2],r[3]),h=UH(r[2],r[3]);v[0]=SH(c,g,0x44);v[1]=SH(c,g,0xee);v[2]=SH(e,h,0x44);if(w==4)v[3]=SH(e,h,0xee);}IV cd(G3,L m,L k,int w){V*bt=(V*)U.a;L nb=(k+7)/8;V mk=mt(nb*8-k-1);F0(t,nb-1)Dr(b+t*8*w,bt+t*w,w);Dr(b+(k-8)*w,bt+(nb-1)*w,w);E(j,w)bt[(nb-1)*w+j]=AN(bt[(nb-1)*w+j],mk);int h=12/w;for(L i=0;i<m;i+=h){L r=i<=m-h?i:m-h;I ap=a+r*k;V x[12];E(y,h){V v=C(ap+y*k+k-8);E(j,w)x[y*w+j]=v*bt[(nb-1)*w+j];}U1 F0(p,nb-1){if(w==4){PF(ap+8*p+32);PF(ap+k+8*p+32);PF(ap+2*k+8*p+32);V v[3];E(y,3)v[y]=C(ap+y*k+8*p);__asm__("":"+x"(v[0]),"+x"(v[1]),"+x"(v[2]));E(j,4){V u=bt[p*w+j];Aa(u);E(y,3)x[y*w+j]=f(u,v[y],x[y*w+j]);}}else{V u[3];E(j,w)u[j]=bt[p*w+j];E(y,h){V v=C(ap+y*k+8*p);Aa(v);E(j,w)x[y*w+j]=f(u[j],v,x[y*w+j]);}}}E(t,3)S4(c+r*w+t*4,s4(x[4*t],x[4*t+1],x[4*t+2],x[4*t+3]));}}
#define Aq(o,m,a,b,c)AT(m,15)Ab(o,12,15,a)Ab(o,13,15,b)Ab(o,14,15,c)
#define B1(Z,z)GP(z,4,12,13)AX(#z"+64(%4)",14)Aq(VF,#Z"(%0)",0,1,2)Aq(VF,#Z"(%1)",3,4,5)Aq(VF,#Z"(%2)",6,7,8)Aq(VF,#Z"(%3)",9,10,11)
#define BA(a,b,c,d,o)A1(a,b,c,d,VU,o,6)
#define A1(a,b,c,d,s,o,p)DA(a,b,c,d)s" %%xmm0,"#o"(%"#p")\n"
#define CW(b,A,a)AS(GP(0,7,12,13)AX("64(%7)",14)Aq(VM,"(%0,%6)",0,1,2)Aq(VM,"(%1,%6)",3,4,5)Aq(VM,"(%2,%6)",6,7,8)Aq(VM,"(%3,%6)",9,10,11)TJ(5)L9 b B1(0,0)B1(32,96)As("$64",0,1,2,3)R("$192",4)DJ(5)"2:\ntest %9,%9\njz 3f\n"B1(0,0)"3:\n"A1(0,1,2,3,A,0,8)A1(4,5,6,7,A,16,8)A1(8,9,10,11,A,32,8):W(Q),W(G),W(a2),W(a3),W(H),W(ct):"r"(ke),"r"(lb),"r"(a),"r"(r1):C6);
#define CV L nb=(k+7)/8,bf=nb-1,ke=(k-8)*4,c2=bf>>1,r1=bf&1;V mk=mt(nb*8-k-1);
LV n3(GR,L m,L k){V*bt=(V*)U.a;CV F0(t,bf)Dr(b+t*24,bt+t*3,3);AL V lb[3];Dr(b+(k-8)*3,lb,3);E(j,3)lb[j]=AN(lb[j],mk);for(L i=0;i<m;i+=4){L r=i+4<=m?i:m-4,ct=c2;I Q=a+r*k,G=Q+k,a2=G+k,a3=a2+k,H=(I)bt;Y cp=c+r*3;CW(P0("128(%0)")P0("128(%1)")P0("128(%2)")P0("128(%3)"),VU,cp)}}
#define BG(b,s,a,c,d,e)do{V r0=I1(C1(L4(b)),L4((b)+4*(s)),1),r1=I1(C1(L4((b)+(s))),L4((b)+5*(s)),1),r2=I1(C1(L4((b)+2*(s))),L4((b)+6*(s)),1),r3=I1(C1(L4((b)+3*(s))),L4((b)+7*(s)),1),u0=UL(r0,r1),u1=UH(r0,r1),u2=UL(r2,r3),u3=UH(r2,r3);a=SH(u0,u2,0x44);c=SH(u0,u2,0xee);d=SH(u1,u3,0x44);e=SH(u1,u3,0xee);}while(0)
IV FA(I b,V*v){BG(b,5,v[0],v[1],v[2],v[3]);v[4]=_mm256_setr_ps(b[4],b[9],b[14],b[19],b[24],b[29],b[34],b[39]);}
#define Aj(o,p,z,c,a,b)AX(#z"+"#c"(%"#p")",15)Ab(o,15,13,a)Ab(o,15,14,b)
#define C3(o,p,z)Aj(o,p,z,0,0,5)Aj(o,p,z,32,1,6)Aj(o,p,z,64,2,7)Aj(o,p,z,96,3,8)Aj(o,p,z,128,4,9)
#define DM(Z,z)UP(Z,0,13)UP(Z,1,14)C3(VF,2,z)
#define Ca(r,a)BD(r,12)"vmovhlps %%xmm"#r",%%xmm"#r",%%xmm12\nvaddps %%xmm12,%%xmm"#r",%%xmm"#r"\nvshufps $1,%%xmm"#r",%%xmm"#r",%%xmm12\nvaddss %%xmm12,%%xmm"#r",%%xmm"#r"\nvmovss %%xmm"#r","#a"(%6)\n"
#define Br(n,w,l,d,h,A,e,f,g)LV n(GR,L m,L k){V*bt=(V*)U.a;CV F0(t,bf)d(b+t*8*w,bt+t*w);AL V lb[l];d(b+(k-8)*w,lb);E(j,w)lb[j]=AN(lb[j],mk);for(L i=0;i<m;i+=2){L r=i+2<=m?i:m-2,ct=c2;I Q=a+r*k,G=Q+k,H=(I)bt;Y cp=c+r*w;AS(h TJ(3)L9 P0("128(%0)")P0("128(%1)")A(0,0)A(32,e)Ad("$64",0,1)R("$"#f,2)DJ(3)"2:\ntest %7,%7\njz 3f\n"A(0,0)"3:\n"g:W(Q),W(G),W(H),W(ct):"r"(ke),"r"(lb),"r"(cp),"r"(r1):C6);}}
Br(n5,5,5,FA,AT("(%0,%4)",13)AT("(%1,%4)",14)C3(VM,5,0),DM,160,320,A1(0,1,2,3,VU,0,6)Ca(4,16)A1(5,6,7,8,VU,20,6)Ca(9,36))IV E9(I b,V*v){V a,c;BG(b,6,v[0],v[1],v[2],v[3]);BG(b+2,6,a,c,v[4],v[5]);(void)a;(void)c;}
#define Cd(o,p,z)Aj(o,p,z,0,0,6)Aj(o,p,z,32,1,7)Aj(o,p,z,64,2,8)Aj(o,p,z,96,3,9)Aj(o,p,z,128,4,10)Aj(o,p,z,160,5,11)
#define Dl(Z,z)UP(Z,0,13)UP(Z,1,14)Cd(VF,2,z)
Br(n6,6,6,E9,AT("(%0,%4)",13)AT("(%1,%4)",14)Cd(VM,5,0),Dl,192,384,BA(0,1,2,3,0)BA(4,5,6,7,16)BA(8,9,10,11,32))
IV F7(I b,V*v){V a;BG(b,7,v[0],v[1],v[2],v[3]);BG(b+3,7,a,v[4],v[5],v[6]);(void)a;}
#define N7(o,p,z)OM(o,#z"+0(%"#p")",14,0)OM(o,#z"+0(%"#p")",15,7)OM(o,#z"+32(%"#p")",14,1)OM(o,#z"+32(%"#p")",15,8)OM(o,#z"+64(%"#p")",14,2)OM(o,#z"+64(%"#p")",15,9)OM(o,#z"+96(%"#p")",14,3)OM(o,#z"+96(%"#p")",15,10)OM(o,#z"+128(%"#p")",14,4)OM(o,#z"+128(%"#p")",15,11)OM(o,#z"+160(%"#p")",14,5)OM(o,#z"+160(%"#p")",15,12)OM(o,#z"+192(%"#p")",14,6)OM(o,#z"+192(%"#p")",15,13)
#define D7S(Z,z)UP(Z,0,14)UP(Z,1,15)N7(VF,2,z)
#define C7S(a,b,c,d,o)Cz(a,b,c,d,14,15,a,15,c,15)VU" %%xmm"#c","#o"(%6)\n"
Br(n7,7,7,F7,AT("(%0,%4)",14)AT("(%1,%4)",15)N7(VM,5,0),D7S,224,448,C7S(0,1,2,3,0)C7S(3,4,5,6,12)C7S(7,8,9,10,28)C7S(10,11,12,13,40))
#define A4M(o,p,z,c,a,b,d)AX(#z"+"#c"(%"#p")",15)Ab(o,15,12,a)Ab(o,15,13,b)Ab(o,15,14,d)
#define C4M(o,p,z)A4M(o,p,z,0,0,4,8)A4M(o,p,z,32,1,5,9)A4M(o,p,z,64,2,6,10)A4M(o,p,z,96,3,7,11)
#define D4M(Z,z)UP(Z,0,12)UP(Z,1,13)UP(Z,2,14)C4M(VF,3,z)
LV n4(GR,L m,L k){V*bt=(V*)U.a;CV F0(t,bf)Dr(b+t*32,bt+t*4,4);AL V lb[4];Dr(b+(k-8)*4,lb,4);E(j,4)lb[j]=AN(lb[j],mk);for(L i=0;i<m;i+=3){L r=i+3<=m?i:m-3,ct=c2;I Q=a+r*k,G=Q+k,a2=G+k,H=(I)bt;Y cp=c+r*4;AS(AT("(%0,%5)",12)AT("(%1,%5)",13)AT("(%2,%5)",14)C4M(VM,6,0)TJ(4)L9 P0("128(%0)")P0("128(%1)")P0("128(%2)")D4M(0,0)D4M(32,128)BM("$64",0,1,2)R("$256",3)DJ(4)"2:\ntest %8,%8\njz 3f\n"D4M(0,0)"3:\n"A1(0,1,2,3,VU,0,7)A1(4,5,6,7,VU,16,7)A1(8,9,10,11,VU,32,7):W(Q),W(G),W(a2),W(H),W(ct):"r"(ke),"r"(lb),"r"(cp),"r"(r1):C6);}}
LO A7 void nd(G6){if(n==2)cd(B,m,k,2);else if(n==3){if(k>=16&&k<=4096&&m>=4)n3(B,m,k);else cd(B,m,k,3);}else if(k>=16&&k<=4096&&m>=4)n4(B,m,k);else cd(B,m,k,4);}IV ED(I r,L n,V*o){V q[4];E(u,4)q[u]=I1(C1(L4(r+u*n)),L4(r+(u+4)*n),1);V c=UL(q[0],q[1]),a=UH(q[0],q[1]),d=UL(q[2],q[3]),b=UH(q[2],q[3]);o[0]=SH(c,d,0xEE);o[1]=SH(a,b,0x44);o[2]=SH(a,b,0xEE);}LV e3(Ak){V*bt=(V*)U.a;AL V lb[3];L fl=k&~7L,ks=(k+7)&~7L,bf=ks/8-1,ke=(k-8)*4,c2=bf>>1,r1=bf&1;V AB=mt(ks-k-1);F0(t,bf){if(t+2<bf){I g=b-1+(t+2)*8*n;E(u,8)PF(g+u*n);}ED(b-1+t*8*n,n,bt+3*t);}{V mk=fl==ks?CS(S1(-1)):AB;ED(b-1+(k-8)*n,n,lb);E(j,3)lb[j]=AN(lb[j],mk);}for(L i=0;i<m;i+=4){L r=i+4<=m?i:m-4,ct=c2;I Q=a+r*k,G=Q+k,a2=G+k,a3=a2+k,H=(I)bt;_Alignas(16)float d[12];CW("",VA,d)E(t,4){Y e=c+(r+t)*n;e[0]=d[3*t];e[1]=d[3*t+1];e[2]=d[3*t+2];}}}
#define A9(o,Z,p,g,j,e,f,h,i,a,b,c,d)X(Z,p,f)Ab(o,e,f,a)AP(#Z"(%"#p",%"#g")",h)Ab(o,e,h,b)AP(#Z"(%"#p",%"#g",2)",i)Ab(o,e,i,c)AP(#Z"(%"#p",%"#j")",f)Ab(o,e,f,d)
#define DS(o,Z,z)AX(#z"(%3)",12)A9(o,Z,0,6,7,12,13,14,15,0,1,2,3)A9(o,Z,1,6,7,12,14,15,13,4,5,6,7)A9(o,Z,2,6,7,12,15,13,14,8,9,10,11)
#define Dh(o,Z,z)AX(#z"(%3)",13)A9(o,Z,0,7,8,13,14,15,14,0,1,2,3)A9(o,Z,1,7,8,13,15,14,14,4,5,6,7)A9(o,Z,2,7,8,13,14,14,15,8,9,10,11)X(Z,6,14)Ab(o,13,14,12)
#define BW(a,b,c,d,e)AK(a,"(%4)")AK(b,"(%4,%0)")AK(c,"(%4,%0,2)")AK(d,"(%4,%1)")e
#define B8(a,b,c,d,e)AM("(%4)",a,a)AM("(%4,%0)",b,b)AM("(%4,%0,2)",c,c)AM("(%4,%1)",d,d)BW(a,b,c,d,e)
#define A3 LQ("(%4,%0,4)",4)
#define CH(h,A,b,i,j,e,f,g,...)LV h(Ac a,Ac bi,Ai c,NK,L d,int ad){I Q=a,a4=a+4*k,a8=a+8*k,H=bi;g L ks=k*4,k3=ks*3,ns=n*4,n3=ns*3,cf[4]={(d-1)&1,ad,ns,n3},ct=(d-1)>>1;AS(A(VM,0,0)BM("$4",0,1,2)i R("$32",3)TJ(5)L1 A(VF,0,0)A(VF,4,32)BM("$8",0,1,2)j R("$64",3)DJ(5)"2:\ncmpq $0,(%"#b")\nje 3f\n"A(VF,0,0)"3:\n"MQ("16(%"#b")",0)MQ("24(%"#b")",1)"cmpq $0,8(%"#b")\nje 4f\n"B8(0,1,2,3,A3)B8(4,5,6,7,A3)B8(8,9,10,11,e)"jmp 5f\n4:\n"BW(0,1,2,3,A3)BW(4,5,6,7,A3)BW(8,9,10,11,f)"5:\n":W(Q),W(a4),W(a8),W(H),W(c),W(ct)__VA_ARGS__:"r"(ks),"r"(k3),"r"(cf):C6);}
CH(EA,DS,8,"","","","",,)CH(E2,Dh,9,R("$4",6),R("$8",6),A3 AM("(%4)",12,12)AK(12,"(%4)"),A3 AK(12,"(%4)"),I FF=a+12*k;,,W(FF))IV E0(Ac a,Ac H,Ai c,NK,L d,int h,int ad){V x[11],b0=LA(H);Aa(b0);E(i,h)x[i]=b0*SP(a+i*k);U1 for(L p=1;p<d;++p){V v=LA(H+8*p);Aa(v);E(i,h)x[i]=f(v,SP(a+i*k+p),x[i]);}if(ad){E(i,h)x[i]+=C(c+i*n);}E(i,h)ST(c+i*n,x[i]);}
#define Ae(k,m)case k:m(k);break;
#define Cx(v,m)switch(v){Ae(11,m)Ae(10,m)Ae(9,m)Ae(8,m)Ae(7,m)Ae(6,m)Ae(5,m)Ae(4,m)Ae(3,m)Ae(2,m)Ae(1,m)}
F1 e8(Ak){if((n&7)!=0||m<8){Y bf=U.eb;for(L p=0;p<k;p+=384){L d=k-p<384?k-p:384,i=0;F0(AV,d)SA(bf+8*AV,C(b+(p+AV)*n));for(;m-i>=12&&m-i!=13;i+=12)EA(a+i*k+p,bf,c+i*n,n,k,d,p!=0);L D=m-i;if(D==13)E2(a+i*k+p,bf,c+i*n,n,k,d,p!=0);else{
#define ER(h)E0(a+i*k+p,bf,c+i*n,n,k,d,h,p!=0)
Cx(D,ER)}}S}for(L i=0;i<m;i+=8){L r=i<=m-8?i:m-8;for(L p=0;p<k;p+=144){L d=k-p<144?k-p:144;tl(a+r*k+p,b+p*n,c+r*n,n,k,n,d,0,8,1,p!=0,0);}}}F1 EB(G6,L D){e8(B,O);e3(a,b+D-3,c+D-3,O);}F1 EC(G6){e8(B,O);oe(a,b+8,c+8,O);}F1 np(Ak){Y H=U.a;F0(p,k-1)SA(H+8*p,C(b+p*n));SA(H+8*(k-1),nl(b,n,k));L i=0;for(;m-i>13;i+=12)EA(a+i*k,H,c+i*n,n,k,k,0);
#define RP(h)Ev(a+i*k,H,c+i*n,n,k,h)
L D=m-i;if(D==13)RP(13);else if(D==12)RP(12);else{Cx(D,RP)}}F1 nr(G6){if(n==8&&m>=12&&k>=16){Y bf=U.eb;int al=(((uintptr_t)b&31)==0);for(L p=0;p<k;p+=384){L d=k-p<384?k-p:384,i=0;I bp=al?(b+8*p):bf;if(!al)F0(AV,d)SA(bf+8*AV,C(b+(p+AV)*8));for(;m-i>=12&&m-i!=13;i+=12)EA(a+i*k+p,bp,c+i*8,8,k,d,p!=0);L D=m-i;if(D==13)E2(a+i*k+p,bp,c+i*8,8,k,d,p!=0);else if(D){E0(a+i*k+p,bp,c+i*8,8,k,d,(int)D,p!=0);}}S}if(n==5&&m>=12&&k>=(m<20?48:m<30?32:24)&&k<=2048){n5(B,m,k);S}if(n==6&&m>=12&&k>=(m<14?96:m<20?56:m<30?48:32)&&k<=2048){n6(B,m,k);S}if(n==7&&m>=16&&k>=24&&k<=2048){n7(B,m,k);S}if((n<7||n==7&&m>=129)&&m>=24&&k>=24&&k<=2048){np(B,O);S}L i=0;V lt=nl(b,n,k);
#define RN(h)nt(Au,h,lt)
for(;m-i>13;i+=8)RN(8);switch(m-i){Ae(13,RN)Ae(12,RN)Ae(11,RN)Ae(10,RN)Ae(9,RN)Ae(8,RN)default:goto _n;}S _n:if(m-i==7){ET(Au);S}if(m-i==6){EU(Au);S}if(m-i==5){EV(Au);S}if(m-i==4){Ed(Au);S}if(m-i==2)RN(2);if(m-i==1)RN(1);}IV EN(G3,NK,int h){V x[8]={0};int u=8/h;L p=0;U1 for(;p+u<=k;p+=u){E(t,u){V v=C(b+(p+t)*n);E(i,h)x[i*u+t]=f(v,SP(a+i*k+p+t),x[i*u+t]);}}E(i,h){if(u==8)E(t,4)x[t]+=x[t+4];V v=(x[i*u]+x[i*u+1])+(x[i*u+2]+x[i*u+3]);for(L j=p;j<k;j++)v=f(C(b+j*n),SP(a+i*k+j),v);ST(c+i*n,v);}}F1 Eq(G3,NK){V x[12]={0};U1 F0(p,k){V u=SP(a+p),v=SP(a+p+k);E(j,6){V w;AS(VU" %1,%0":"=x"(w):"m"(*(__m256_u*)(b+p*n+8*j)));AS(VF" %2,%1,%0":"+x"(x[j]):"x"(u),"x"(w));AS(VF" %2,%1,%0":"+x"(x[j+6]):"x"(v),"x"(w));}}E(j,6){ST(c+8*j,x[j]);ST(c+n+8*j,x[6+j]);}}F1 Dy(G6,L j){if(n-j<=8&&k>=8){EN(a,b+n-8,c+n-8,n,k,m==1?1:2);S}if(n-j>32){Dq(a,b+j,c+j,O,16);j+=24;}if(n-j>24){CF(a,b+j,c+j,O,8);j+=16;}if(n-j>16)Dq(a,b+j,c+j,O,n-j-8);else{if(n-j<=8)j=n-16;CF(a,b+j,c+j,O,n-j-8);}}F1 Dk(GR,NK){L n8=n&~7L,D=n&7L,p=0;V ct=Z0;
#define K3(o,s) s=f(G,C(H+n+o),s);s=f(a2,C(H+2*n+o),s);s=f(a3,C(H+3*n+o),s)
#define DK {V Q=SP(a+p),G=SP(a+p+1),a2=SP(a+p+2),a3=SP(a+p+3);I H=b+p*n;for(L j=0;j<n8;j+=8){V s0=Q*C(H+j);if(p)s0=f(Q,C(H+j),C(c+j));K3(j,s0);ST(c+j,s0);}if(D){if(p)ct=f(Q,C(H+n-8),ct);else ct=Q*C(H+n-8);K3(n-8,ct);}}
DK for(p=4;p+4<=k;p+=4)DK for(;p<k;++p){V Q=SP(a+p);I H=b+p*n;for(L j=0;j<n8;j+=8)ST(c+j,f(Q,C(H+j),C(c+j)));if(D)ct=f(Q,C(H+n-8),ct);}if(D)ST(c+n-8,ct);}
F1 r1(G3,NK){if(k>=32&&n*k>11500){Dk(B,n,k);S}L j=0;if(k>=16)for(;j+96<=n;j+=96)tl(a,b+j,c+j,n,k,n,k,88,1,12,0,88);for(;j+64<=n;j+=64)tl(a,b+j,c+j,n,k,n,k,56,1,8,0,56);if(j<n)Dy(B,1,n,k,j);}
#define Bs(o,p,e,f,a,b,c,d)UP(e,p,14)UP(f,p,15)Ab(o,14,12,a)Ab(o,14,13,b)Ab(o,15,12,c)Ab(o,15,13,d)
#define Di(o,p,Z)X(Z,1,13)X(Z,0,12)Bs(o,p,0,32,0,6,1,7)Bs(o,p,64,96,2,8,3,9)Bs(o,p,128,160,4,10,5,11)
#define Bh(o,p,Z,a,b,c)X(Z,p,15)Ab(o,12,15,a)Ab(o,13,15,b)Ab(o,14,15,c)
#define Dj(o,p,Z)UP(0,p,12)UP(32,p,13)UP(64,p,14)Bh(o,0,Z,0,1,2)Bh(o,1,Z,3,4,5)Bh(o,2,Z,6,7,8)Bh(o,3,Z,9,10,11)
#define BK(a,b,c,d)QP(a,0,6)QP(b,32,6)QP(c,64,6)d
#define Ap(o,m,a,b,c)AT(m,15)Ab(o,15,12,a)Ab(o,15,13,b)Ab(o,15,14,c)
#define DN(o,p,Z)X(Z,1,13)X(Z,0,12)X(Z,2,14)Ap(o,"(%"#p")",0,4,8)Ap(o,"32(%"#p")",1,5,9)Ap(o,"64(%"#p")",2,6,10)Ap(o,"96(%"#p")",3,7,11)
#define Cr(p,s)P0("(%"#p",%"#s")")P0("64(%"#p",%"#s")")
#define B9(w,a,c,d,s,e,A,G,g,i,h,f,...)for(L j=0;j<n;){I q0=b+j,q1=q0+n;L ct=n2;f AS(A(VM,a,0)G R("%"#s,a)TJ(d)L1 Cr(c,s)e(c,s)A(VF,c,0)Cr(a,s)e(a,s)A(VF,a,4)g Ad("%"#s,c,a)DJ(d)"2:\n"i"je 3f\n"A(VF,c,0)"3:\n"h:__VA_ARGS__:C6);j+=w;if(j<n&&j+w>n)j=n-w;}
#define DU(p,s)P0("128(%"#p",%"#s")")
#define DH(p,s)
LV Dz(GR,NK){I Q=a,G=a+k;L bs=n*4,b2=bs*2,n2=(k-1)>>1,D=(k-1)&1;B9(48,2,3,4,5,DU,Di,Ad("$4",0,1),Ad("$8",0,1),"test %6,%6\n",Ag(VU,0,1,2,3,"%7")QP(4,128,7)QP(5,160,7)Ag(VU,6,7,8,9,"%8")QP(10,128,8)QP(11,160,8),I M=Q;I p1=G;Y c0=c+j;Y c1=c0+n;,W(M),W(p1),W(q0),W(q1),W(ct):"r"(b2),"r"(D),"r"(c0),"r"(c1))}LV DT(GR,NK){I Q=a,G=a+k,a2=a+2*k,a3=a+3*k;L bs=n*4,b2=bs*2,n2=(k-1)>>1,cg[2]={(k-1)&1,bs};B9(24,4,5,7,8,DH,Dj,As("$4",0,1,2,3),As("$8",0,1,2,3),"cmpq $0,(%9)\n",MQ("8(%9)",7)BK(0,1,2,R("%7",6))BK(3,4,5,R("%7",6))BK(6,7,8,R("%7",6))BK(9,10,11,""),I M=Q;I p1=G;I p2=a2;I p3=a3;Y cp=c+j;,W(M),W(p1),W(p2),W(p3),W(q0),W(q1),W(cp),W(ct):"r"(b2),"r"(cg))}LV De(GR,NK){I Q=a,G=a+k,a2=a+2*k;L bs=n*4,b2=bs*2,n2=(k-1)/2,D=(k-1)&1;B9(32,3,4,5,6,DH,DN,BM("$4",0,1,2),BM("$8",0,1,2),"cmpq $0,%7\n",Ag(VU,0,1,2,3,"%8")Ag(VU,4,5,6,7,"%9")Ag(VU,8,9,10,11,"%10"),I M=Q;I p1=G;I p2=a2;Y c0=c+j;Y c1=c0+n;Y c2=c1+n;,W(M),W(p1),W(p2),W(q0),W(q1),W(ct):"r"(b2),"m"(D),"r"(c0),"r"(c1),"r"(c2))}
#define BU(o,x,y,a)ST(c0+(o),x);ST(c1+(o),y);ST(c2+(o),a);
#define Bb(x,y,a,w)x=f(v0,w,x);y=f(v1,w,y);a=f(v2,w,a);
#define BY(o,r)V v0=SP(a+(o)+(r)),v1=SP(G+(o)+(r)),v2=SP(a2+(o)+(r));
#define CY(H,o,a,d,b,c,e){for(L j=0;j<n3;j+=32){V r0[4],r1[4],r2[4];b E(r,a){BY(o,r)I br=(H)+(r+(d))*n+j;E(t,4){V w=C(br+8*t);Aa(w);Bb(r0[t],r1[t],r2[t],w)}}E(t,4){BU(j+8*t,r0[t],r1[t],r2[t])}}for(L j=n3;j<n8;j+=8){V s0,s1,s2;c E(r,a){V w=C((H)+(r+(d))*n+j);BY(o,r)Bb(s0,s1,s2,w)}BU(j,s0,s1,s2)}if(D){e E(r,a){V u=C((H)+(r+(d))*n+ln-8);BY(o,r)Bb(t0,t1,t2,u)}}}
LO A7 void DY(GR,NK){I G=a+k,a2=a+2*k;for(L e=0;e<n;){L ln=n-e;if(ln>1024)ln=768;I d=b+e;Y c0=c+e,c1=c0+n,c2=c1+n;L n3=ln&~31L,n8=ln&~7L,D=ln&7L,p=8;V t0=Z0,t1=t0,t2=t0;CY(d,1,7,1,V u0=SP(a);V u1=SP(G);V u2=SP(a2);E(t,4){V w=C(d+j+8*t);r0[t]=u0*w;r1[t]=u1*w;r2[t]=u2*w;},V w=C(d+j);s0=SP(a)*w;s1=SP(G)*w;s2=SP(a2)*w;,V w=C(d+ln-8);t0=SP(a)*w;t1=SP(G)*w;t2=SP(a2)*w;)for(;p+8<=k;p+=8)CY(d+p*n,p,8,0,E(t,4){r0[t]=C(c0+j+8*t);r1[t]=C(c1+j+8*t);r2[t]=C(c2+j+8*t);},s0=C(c0+j);s1=C(c1+j);s2=C(c2+j);,)for(;p<k;++p){BY(p,0)I H=d+p*n;for(L j=0;j<n8;j+=8){V w=C(H+j);BU(j,f(v0,w,C(c0+j)),f(v1,w,C(c1+j)),f(v2,w,C(c2+j)))}if(D){V w=C(H+ln-8);Bb(t0,t1,t2,w)}}if(D){BU(ln-8,t0,t1,t2)}e+=ln;}}F1 r3(GR,NK){if(n>768||n*k>524288)DY(B,n,k);else De(B,n,k);}F1 r2(G3,NK){if(n>=128&&k>=64){Dz(B,n,k);S}L j=0;if(k>=64&&(n&31))for(;n-j>=72||n-j==48;j+=48)Eq(a,b+j,c+j,n,k);for(;j+32<=n;j+=32)tl(a,b+j,c+j,n,k,n,k,24,2,4,0,24);if(j<n)Dy(B,2,n,k,j);}typedef struct{V v[2][4];}Dn;IN V l8(I r,L o,L kl){L D=kl-o;if(EX(D>=8,1))return C(r+o);if(D<=0)return Z0;return AN(PV(C(r+kl-8),Cl(Bv,S1((int)(8-D)))),CS(GT(S1((int)D),Bv)));}IV Dp(V a,Y o){AI s=C2(a)+E1(a);_mm_storel_pi((__m64*)o,P4(s,0x88)+P4(s,0xdd));}
#define BZ(a,b,d,e,c)SF(0x88,b,a,d)SF(0xdd,b,a,e)AU(e,d,c)
#define Bg(o,c,d,a,b,p)N(c,o+0,p)N(d,o+32,p)N(a,o+64,p)N(b,o+96,p)
#define B6(r,t,p)BD(r,t)"vpermilps $0x88,%%xmm"#r",%%xmm"#t"\nvpermilps $0xdd,%%xmm"#r",%%xmm"#r"\nvaddps %%xmm"#t",%%xmm"#r",%%xmm"#r"\nvmovlps %%xmm"#r",(%"#p")\n"
#define Bx(c)JZ(4,9f)L1 AH(0)AH(1)MQ("(%"#c")",5)"movq 24(%"#c"),%%rax\n2:\n"
#define CB(c,a,d)Ad("$64",0,1)a R("$256",2)SQ("$2",5)"jg 2b\n"AW(1,0,0)B6(0,1,3)BH("8(%"#c")",0,1)d SQ("16(%"#c")",2)SQ("$8",3)DQ(4,1b)"9:\n"
#define Bn(Z,f,a,b,d,e,g,h,c)UP(Z,1,d)AT(#Z"(%1,%%rax)",e)UP(Z,0,a)AT(#Z"(%0,%%rax)",b)Bg(f,d,e,a,b,2)BZ(a,b,g,h,c)
#define Cj(Z,a,b,d,e,f,g,h,c)AX(#a"+0(%2)",e)SM(#Z"(%1)",e,e)AX(#a"+32(%2)",f)SM(#Z"(%1,%%rax)",f,f)AX(#a"+64(%2)",b)SM(#Z"(%0)",b,b)AX(#a"+96(%2)",d)SM(#Z"(%0,%%rax)",d,d)Bg(a,e,f,b,d,2)BZ(b,d,g,h,c)
#define CK(Z,f,a,b,d,e,g,h,c)UP(Z,1,d)AM(#Z"(%7)",d,d)AT(#Z"(%1,%%rax)",e)AM(#Z"(%7,%%rax)",e,e)UP(Z,0,a)AM(#Z"(%6)",a,a)AT(#Z"(%0,%%rax)",b)AM(#Z"(%6,%%rax)",b,b)Bg(f,d,e,a,b,2)BZ(a,b,g,h,c)
#define C0 L P,L F,L J,L ml,L kl
#define BN(c,b,e,a)L ng=J>>4,lb=P*4,T=J>>1,cg[4]={ng,2*lb+ng*32,J*8+ng*128,lb},rc=(a)>>1,g=0;I K=(c)+((a)-2)*P,x2=K+T;Y d=(b)+((a)-2)*J,px=(e)+((a)-2);
#define CR(e,c,b,a){V r0=(e),r1=(c),r2=(b),r3=(a);Az(d,g,r0,r1,r2,r3);V s=A0(r0,r1,(g&1)?x1:K);if(g&1)x1=s;else K=s;}
#define Cm(b,k,a,j,c,e,f,h,m,n,o,p,q,r,l)L ng=J>>4,T=J>>1,me=ml&~1L;if(EX(kl>=J&&!(ng&1),1)){for(L i=F-2;i>=me;i-=2){Y d=(b)+i*J;I M=(a)+i*P,p1=M+P;j V K=Z0;F0(g,ng){V r0=i<ml?(c):Z0,r1=i+1<ml?(e):Z0,r2=i<ml?(f):Z0,r3=i+1<ml?(h):Z0;Az(d,g,r0,r1,r2,r3);K=A0(r0,r1,K);}Dp(K,(k)+i);}l;S}L nf=kl>=T?((kl-T)>>3):0;for(L i=F-2;i>=0;i-=2){Y d=(b)+i*J;I M=(a)+i*P,p1=M+P;j V K=Z0,x1=K;if(i+1<ml){L g=0;for(;g<nf;++g)CR(c,e,f,h)for(;g<ng;++g)CR(m,n,o,p)}else{F0(g,ng){V r0=i<ml?(q):Z0,r2=i<ml?(r):Z0,r1=Z0;Az(d,g,r0,r1,r2,r1);K=A0(r0,r1,K);}}Dp(K+x1,(k)+i);}
LV Eb(Ac sr,L P,Ai ds,Ai xi,L me,L J){BN(sr,ds,xi,me)AS(Bx(6)Bn(0,0,2,3,4,5,6,7,0)Bn(32,128,10,11,8,9,12,13,1)CB(6,"",""):W(K),W(x2),W(d),W(px),W(rc),W(g):"r"(cg):"rax",C6);}
#define Al(p,o)l8(p,o,kl)
F1 D3(Ac sr,L P,Ai ds,Ai xi,L F,L J,L ml,L kl){Cm(ds,xi,sr,,C(M+8*g),C(p1+8*g),C(M+T+8*g),C(p1+T+8*g),Al(M,8*g),Al(p1,8*g),Al(M,T+8*g),Al(p1,T+8*g),Al(M,8*g),Al(M,T+8*g),Eb(sr,P,ds,xi,me,J))}LV Ea(Ac sr,L P,L me,L J){BN(sr,U.a,U.x,me)AS(Bx(6)Cj(0,0,2,3,4,5,6,7,0)Cj(32,128,10,11,8,9,12,13,1)CB(6,"",""):W(K),W(x2),W(d),W(px),W(rc),W(g):"r"(cg):"rax",C6);}
#define Cn(b,c,e,f,h)for(L i=F-2;i>=(b);i-=2){Y d=U.a+i*J;I M=sr+i*P,p1=M+P;V K=Z0;F0(g,ng){V r2=LA(d+32*g),r3=LA(d+32*g+8),r0=LA(d+32*g+16),r1=LA(d+32*g+24);if(i<ml){r0-=(c);r2-=(f);}if(i+1<ml){r1-=(e);r3-=(h);}Az(d,g,r0,r1,r2,r3);K=A0(r0,r1,K);}Dp(K,U.x+i);}
F1 D0(Ac sr,C0){L ng=J>>4,T=J>>1,me=ml&~1L;if(EX(kl>=J&&!(ng&1),1)){Cn(me,C(M+8*g),C(p1+8*g),C(M+T+8*g),C(p1+T+8*g))Ea(sr,P,me,J);S}Cn(0,Al(M,8*g),Al(p1,8*g),Al(M,T+8*g),Al(p1,T+8*g))}LV EZ(Ac G,Ac a2,L P,L me,L J){BN(G,U.a,U.x,me)I y0=a2+(me-2)*P,b=y0+T;AS(Bx(8)CK(0,0,2,3,4,5,6,7,0)CK(32,128,10,11,8,9,12,13,1)CB(8,Ad("$64",6,7),BH("8(%8)",6,7)):W(K),W(x2),W(d),W(px),W(rc),W(g),W(y0),W(b):"r"(cg):"rax",C6);}
#define Bf(p,q,o)AD(C(p+(o)),C(q+(o)))
#define A5(p,q,o)AD(C(p+(o)),l8(q,o,kl))
F1 El(Ac G,Ac a2,C0){Cm(U.a,U.x,G,I q0=a2+i*P;I q1=q0+P;,Bf(M,q0,8*g),Bf(p1,q1,8*g),Bf(M,q0,T+8*g),Bf(p1,q1,T+8*g),A5(M,q0,8*g),A5(p1,q1,8*g),A5(M,q0,T+8*g),A5(p1,q1,T+8*g),A5(M,q0,8*g),A5(M,q0,T+8*g),EZ(G,a2,P,me,J))}LV Ec(Ac a2,L P,L F,L J){BN(a2,U.p,U.x,F)Y s=U.a+(F-2)*J,q=U.q+(F-2);AS(L1 AH(0)AH(1)MQ("(%8)",5)"movq 24(%8),%%rax\n2:\n"Bn(0,0,2,3,4,5,6,7,0)SM("(%6)",4,4)SM("32(%6)",5,5)SM("64(%6)",2,2)SM("96(%6)",3,3)Bg(0,4,5,2,3,6)BZ(2,3,6,7,1)Ad("$32",0,1)Ad("$128",2,6)DQ(5,2b)B6(0,2,7)B6(1,3,3)BH("8(%8)",0,1)BH("16(%8)",2,6)BH("$8",3,7)DQ(4,1b)"":W(K),W(x2),W(d),W(px),W(rc),W(g),W(s),W(q):"r"(cg):"rax",C6);}F1 Em(Ac a2,L P,L F,L J,L h){if(EX(h>=J,1)){Ec(a2,P,F,J);S}L ng=J>>4,T=J>>1,nf=h>=T?((h-T)>>3):0;for(L i=F-2;i>=0;i-=2){Y s=U.a+i*J,d=U.p+i*J;I M=a2+i*P,p1=M+P;V K=Z0,y0=K;L g=0;
#define CI(a,b,c,e){V r0=(a),r1=(b),r2=(c),r3=(e);Az(d,g,r0,r1,r2,r3);K=A0(r0,r1,K);r2-=LA(s+32*g);r3-=LA(s+32*g+8);r0-=LA(s+32*g+16);r1-=LA(s+32*g+24);Az(s,g,r0,r1,r2,r3);y0=A0(r0,r1,y0);}
for(;g<nf;++g)CI(C(M+8*g),C(p1+8*g),C(M+T+8*g),C(p1+T+8*g))for(;g<ng;++g)CI(l8(M,8*g,h),l8(p1,8*g,h),l8(M,T+8*g,h),l8(p1,T+8*g,h))Dp(K,U.q+i);Dp(y0,U.x+i);}}
#define BT(r)AF(5,6,0,4,2,1,r)AW(5,7,0)AW(4,3,1)
#define Ba(z,b,a,t)GP(z,1,4,5)BT(8)GP(z+64,1,4,5)AU(1,0,12)BT(9)X(0+b,4,4)X(32+b,4,5)AU(1,0,13)GP(z-64,1,0,1)F4(0,1,4,5,10,14,11,15)GP(z-128,1,0,1)F4(0,1,4,5,8,12,9,13)GP(z+256,1,4,5)BT(10)GP(z+320,1,4,5)AU(1,0,14)BT(11)X(4+b,4,4)X(96+a,4,7)AU(1,0,15)X(68+a,4,2)X(36+b,4,5)AX(#z"+160(%1)",1)AX(#z"+128(%1)",0)F4(0,1,4,5,8,12,9,13)AX(#z"+192(%1)",0)X(100+a,4,3)F2(0,4,5,10,14)AX(#z"+224(%1)",1)F2(1,4,5,11,15)X(64+a,4,6)t
#define Bz(e,p,c,a)X(0,2,0)X(4,2,1)X(68,4,2)X(64,4,6)X(96,4,7)X(100,4,3)"jmp 1f\n.p2align 8\n.space "#a",0x90\n1:\n"GP(0,e,4,5)MQ("(%"#c")",6)AJ(0,4,8)AJ(1,4,12)AJ(0,5,9)AJ(1,5,13)GP(64,e,4,5)AJ(0,4,10)AJ(1,4,14)"prefetcht1 (%5)\nprefetcht1 (%5,%"#p")\nleaq (%5,%"#p",2),%5\n"AJ(0,5,11)AJ(1,5,15)"2:\n"Ba(-512,0,8,"")Ba(0,8,16,"")Ba(512,16,24,"")Ba(1024,24,128,"decq %6\nleaq 2048(%1),%1\nleaq 128(%4),%4\n")"jnz 2b\n"
#define An(r,o)AM(#o"(%3)",r,r)
#define CU(e)e(8,-128)e(9,-96)e(12,0)e(13,32)e(10,-64)e(11,-32)e(14,64)e(15,96)
#define Db(r,o)N(r,o,3)
#define B2 I b0,I ne
#define B5 ,W(b),W(x),W(c),W(a),W(pf),W(gc)
A8 Ds(B2,Y tp,I nx,L lb,L F,L J,L sk){L ic=(F>>1)-sk,gc=0,ps=nx?lb*4:0,cg[2]={J>>4,J*128};I x=U.x+2*sk,a=U.a+2*J*sk,b=b0+160,pf=nx?nx:b0;Y c=tp+64*sk+32;AS(Bz(7,8,9,22)X(8,2,0)X(12,2,1)R("$8",2)SQ("8(%9)",1)CU(Db)R("$256",3)DJ(0):W(ic)B5:"r"(ne),"r"(ps),"r"(cg):C6);}
#define Bk(s,r,o)s" %%ymm"#r","#o"(%7)\n"
#define Av(s,r,o)s" %%ymm"#r","#o"(%7,%6)\n"
#define Cp(s)Av(s,12,0)Av(s,13,32)Av(s,14,64)Av(s,15,96)
#define At(r,o)AM(#o"(%7)",r,r)Bk(VU,r,o)
#define Ar(r,o)AM(#o"(%7,%6)",r,r)Av(VU,r,o)
#define CC(g,e,f)A8 g(B2,I tp,Y ds,I nx,L lb,L ml,L J,L n,int ua,L sk){L rw=ml-2*sk,gc=0,ps=nx?lb*4:0,nb=n*4,cg[4]={J>>4,J*128,nb,2*nb};I x=(ua?U.q:U.x)+2*sk,a=(ua?U.p:U.a)+2*J*sk,b=b0+160,c=tp+64*sk+32,pf=nx?nx:b0;Y d=ds+2*n*sk;AS(Bz(8,9,10,17)X(8,2,0)X(12,2,1)R("$8",2)SQ("8(%10)",1)An(8,-128)An(9,-96)An(10,-64)An(11,-32)e"cmpq $1,%0\nje 9f\n"An(12,0)An(13,32)An(14,64)An(15,96)MQ("16(%10)",6)f R("$256",3)R("24(%10)",7)"subq $2,%0\njg 1b\n9:\n":W(rw)B5,W(d):"r"(ne),"r"(ps),"r"(cg):C6);}
CC(FC,Ag(VU,8,9,10,11,"%7"),Cp(VU))CC(FD,Ag(VN,8,9,10,11,"%7"),Cp(VN))CC(FE,At(8,0)At(9,32)At(10,64)At(11,96),Ar(12,0)Ar(13,32)Ar(14,64)Ar(15,96))
#define DE(r,o,s,p)AM(#o"+17088(%3)",r,0)AM(#p"+17088(%3)",s,1)AX(#o"+34176(%3)",4)AX(#p"+34176(%3)",5)N(0,o+17088,3)N(1,p+17088,3)AW(4,r,r)AW(5,s,s)
#define BO(r,o,s,p)DE(r,o,s,p)N(r,o+34176,3)N(s,p+34176,3)
#define CT BO(12,0,13,32)BO(14,64,15,96)
#define Ay(r,o,s,p,t)DE(r,o,s,p)AW(4,0,4)AW(5,1,5)N(r,o+34176,3)N(s,p+34176,3)t
#define C8(A,d,a)Bk(A,4,d)Bk(A,5,a)
#define CM(A,d,a)Av(A,4,d)Av(A,5,a)
#define Ck(i,f,h,e,g)A8 i(B2,Y t0,Y c2,I nx,L lb,L F,L ml,L J,L n,L sk){L rr=F-2*sk,gc=0,ps=nx?lb*4:0,nb=n*4,cg[5]={J>>4,J*128,nb,2*nb,ml-2*sk};I x=U.x+2*sk,a=U.a+2*J*sk,b=b0+160,pf=nx?nx:b0;Y c=t0+64*sk+32,d=c2+2*n*sk;AS(Bz(8,9,10,16)R("$8",2)SQ("8(%10)",1)CU(An)"cmpq $2,32(%10)\njl 7f\n"MQ("16(%10)",6)Ay(8,-128,9,-96,f)Ay(12,0,13,32,h)Ay(10,-64,11,-32,e)Ay(14,64,15,96,g)R("24(%10)",7)"jmp 8f\n7:\ncmpq $0,32(%10)\njle 6f\n"Ay(8,-128,9,-96,f)Ay(10,-64,11,-32,e)CT"jmp 8f\n6:\n"BO(8,-128,9,-96)BO(10,-64,11,-32)CT"8:\nsubq $2,32(%10)\n"X(4,2,1)X(0,2,0)R("$256",3)"subq $2,%0\njg 1b\n":W(rr)B5,W(d):"r"(ne),"r"(ps),"r"(cg):C6);}
#define C7(a,s)Ck(a,C8(s,0,32),CM(s,0,32),C8(s,64,96),CM(s,64,96))
C7(En,VU)C7(Eo,VN)Ck(Ep,At(4,0)At(5,32),Ar(4,0)Ar(5,32),At(4,64)At(5,96),Ar(4,64)Ar(5,96))IN V lb(I b,L r,L cl,L P,L kl){return r<kl?C(b+r*P+cl):Z0;}IV ta(Dn*o,I ap,V u[4],V r[4],V d0[4],V d1[4]){V Q,G;
#define TA(a,b,q)Q=SP(ap+(a));G=SP(ap+(b));E(l,4){o->v[0][l]=f(q[l],Q,o->v[0][l]);o->v[1][l]=f(q[l],G,o->v[1][l]);}
TA(16,24,u)TA(17,25,r)TA(0,8,d0)TA(1,9,d1)}
#define Df(o,x,d,r)UP(o,x,r)N(r,d,3)
#define DV(o,x,d,r)UP(o,x,r)SM(#d"(%3)",r,r)N(r,d,3)
#define BI(Q,G,P,p,c,d,e,f,a,b)X(Q,2,12)X(G,2,13)P(0,p,c,14)P(32,p,d,15)a F4(14,15,12,13,0,4,1,5)P(64,p,e,14)P(96,p,f,15)b F4(14,15,12,13,2,6,3,7)R("%5",p)
#define C5(a,P)LV a(Dn*o,I ai,I sr,L l0,L T,L sf,Y ds,Y bi){I xp=sr,xs=sr+T*l0,ap=ai;Y d=ds+32;L gc=sf,bs=l0*4;AS(CD JZ(4,3f)L1 BI(64,96,P,0,0,64,256,320,"","")BI(0,32,P,1,-128,-96,-64,-32,"","")BI(68,100,P,0,32,96,288,352,NM("(%3)",14,8)NM("64(%3)",15,9),NM("256(%3)",14,10)NM("320(%3)",15,11))BI(4,36,P,1,128,160,192,224,"","")R("$512",3)R("$8",2)"decq %4\njz 3f\ntestb $3,%b4\njnz 1b\n"R("$96",2)"jmp 1b\n3:\n"Ag(VA,8,9,10,11,"%7")Ag(VA,0,1,2,3,"%6")N(4,128,6)N(5,128+32,6)N(6,128+64,6)N(7,128+96,6):W(xp),W(xs),W(ap),W(d),W(gc):"r"(bs),"r"(o),"r"(bi):C6);}
C5(Ej,Df)C5(Eh,DV)
#define DZ(p,a,b,u,w,c,d)UP(0,p,u)UP(32,p,w)SM(#a"(%4)",u,c)SM(#b"(%4)",w,d)N(u,a,3)N(w,b,3)N(c,a,4)N(d,b,4)
#define Dm(p,e,f,c,d,a,b)UP(0,p,a)UP(32,p,b)AT("(%"#p",%8)",c)AT("32(%"#p",%8)",d)AJ(a,c,c)AJ(b,d,d)SM(#e"(%4)",a,a)SM(#f"(%4)",b,b)N(c,e,3)N(d,f,3)N(a,e,4)N(b,f,4)
#define CQ(k,j,m,i,f,a,b,c,d,e,l,g,h,...){I xp=(k)+(j),xs=(k)+T*P+(j),ap=ai;Y dp=H+32,EG=yp+32;L gc=sf,cg[3]={AO(&o->v[0][m]),AO(ne+(i)),AO(ny+(i))};AS(Z8 TJ(5)L1 f(0,a,b,8,9,10,11)R("%6",0)X(64,2,14)X(96,2,15)F4(8,9,14,15,0,2,1,3)f(0,c,d,12,13,14,15)R("%6",0)AY(8,12,4)AY(9,13,5)AY(10,14,6)AY(11,15,7)X(68,2,8)X(100,2,9)F4(12,13,8,9,0,2,1,3)f(1,e,l,8,9,10,11)R("%6",1)X(0,2,14)X(32,2,15)F4(8,9,14,15,0,2,1,3)f(1,g,h,12,13,10,11)R("%6",1)X(4,2,8)X(36,2,9)F4(12,13,8,9,0,2,1,3)Ad("$512",3,4)R("$8",2)"decq %5\njz 2f\ntestb $3,%b5\njnz 1b\n"R("$96",2)"jmp 1b\n2:\n"MQ("(%7)",5)N(0,0,5)N(1,32,5)N(2,128,5)N(3,160,5)MQ("8(%7)",5)N(4,0,5)N(5,32,5)MQ("16(%7)",5)N(6,0,5)N(7,32,5):W(xp),W(xs),W(ap),W(dp),W(EG),W(gc):"r"(bs),"r"(cg)__VA_ARGS__:C6);}
#define Cy(b,a,...)CQ(b,0,0,0,a,0,64,32,96,-128,-96,128,160,__VA_ARGS__)CQ(b,16,2,16,a,256,320,288,352,-64,-32,192,224,__VA_ARGS__)
LV Ek(Dn*o,I ai,I sr,L P,L T,L sf,Y H,Y ne,Y yp,Y ny){L bs=P*4;Cy(sr,DZ)}LV Ei(Dn*o,I ai,I b1,I b2,L P,L T,L sf,Y H,Y ne,Y yp,Y ny){L bs=P*4,bf=(L)((char*)b2-(char*)b1);Cy(b1,Dm,,"r"(bf))}IN L DR(L J,L b){if(EX(b>=J,1))return J>>2;L T=J>>1,a=b>T?((b-T)>>1):0;return a&~3L;}
#define Bp(g,a,b,c,d)g[i0]=a;g[i0+1]=b;g[l]=c;g[8+l]=d;
#define Bt(b,a,...)if(EX(sf<A,0)){b for(L s=sf;s<A;++s){L kp=2*s,kd=T+2*s,g=s>>2,q=s&3;V u[4],r[4],d0[4],d1[4];__VA_ARGS__ ta(o,Q+32*g+2*q,u,r,d0,d1);}a}
#define DC V e[4],AZ[4];E(l,4){e[l]=LA(ne+8*l);AZ[l]=LA(ny+8*l);}V*bd=(V*)H,*yd=(V*)yp;
#define C9 E(l,4){SA(ne+8*l,e[l]);SA(ny+8*l,AZ[l]);}
#define LB(b,k)lb(b,k,8*l,P,kl)
#define Cs Dn*o,I Q,I b,L P,L J,L kl
#define CA L T=J>>1,sf=DR(J,kl),A=J>>2;
#define Bl E(l,4){int i0=4+2*l+(l>=2?4:0);
#define Cb(b)u[l]=LB(b,kp);r[l]=LB(b,kp+1);d0[l]=LB(b,kd);d1[l]=LB(b,kd+1);
#define Bc(h)Bp(h,u[l],r[l],d0[l],d1[l])
#define DB(c,f,d,e,a)F1 c(Cs,Y d,Y e){CA f(o,Q,b,P,T,sf,d,e);Bt(V AV[4];E(l,4)AV[l]=LA(e+8*l);V*p=(V*)d;,E(l,4)SA(e+8*l,AV[l]);,V*h=p+16*s;Bl a AV[l]=FN(u[l],r[l],AV[l]);})}
DB(D9,Ej,ds,ne,Cb(b)Bc(h))DB(Ex,Eh,yp,ny,u[l]=LB(b,kp)-h[i0];r[l]=LB(b,kp+1)-h[i0+1];d0[l]=LB(b,kd)-h[l];d1[l]=LB(b,kd+1)-h[8+l];Bc(h))F1 Ez(Cs,Y H,Y ne,Y yp,Y ny){CA Ek(o,Q,b,P,T,sf,H,ne,yp,ny);Bt(DC,C9,V*gb=bd+16*s,*gy=yd+16*s;Bl Cb(b)Bc(gb)e[l]=FN(u[l],r[l],e[l]);V a=u[l]-gy[i0],c=r[l]-gy[i0+1];Bp(gy,a,c,d0[l]-gy[l],d1[l]-gy[8+l])AZ[l]=FN(a,c,AZ[l]);})}F1 Ey(Dn*o,I Q,I b1,I b2,L P,L J,L kl,Y H,Y ne,Y yp,Y ny){CA Ei(o,Q,b1,b2,P,T,sf,H,ne,yp,ny);Bt(DC,C9,V*gb=bd+16*s,*gy=yd+16*s;Bl V q0=C(b1+kp*P+8*l),q1=C(b1+(kp+1)*P+8*l),a=q0-gy[i0],b=q1-gy[i0+1],K=C(b1+kd*P+8*l),x1=C(b1+(kd+1)*P+8*l);u[l]=LB(b2,kp)-q0;r[l]=LB(b2,kp+1)-q1;d0[l]=LB(b2,kd)-K;d1[l]=LB(b2,kd+1)-x1;Bc(gb)Bp(gy,a,b,K-gy[l],x1-gy[8+l])e[l]=FN(u[l],r[l],e[l]);AZ[l]=FN(a,b,AZ[l]);})}
#define Ce(p,v){Y _p=(p);if(ad)ST(_p,(v)+C(_p));else if(t0)_mm256_stream_ps(_p,v);else ST(_p,v);}
IV EQ(Dn*AZ,Y tp){E(r,2)E(l,4)SA(tp+r*32+8*l,AZ->v[r][l]);}IV ES(Dn*AZ,I tp,Y ds,L n,int t0,int ad){E(r,2)E(l,4)Ce(ds+r*n+8*l,AZ->v[r][l]+LA(tp+r*32+8*l))}IV EW(Dn*AZ,Y t1,Y t2,Y t3,Y c2,L n,int t0,int ad){E(r,2)E(l,4){L k=r*32+8*l;V u2=AZ->v[r][l]+LA(t1+k),u3=u2+LA(t2+k),a=LA(t3+k);SA(t2+k,u3);SA(t3+k,u2+a);Ce(c2+r*n+8*l,u3+a)}}F1 s6(Ak,L nh,L P,int md){L F=((m+3)/4)*2,J=((k+31)/32)*16,l=m-F,T=k-J,d=nh/32;int ad=(md==1),t0=(md==0)&&((uintptr_t)c-(uintptr_t)U.ob>=sizeof U.ob)&&(((uintptr_t)c&31)==0)&&((n&7)==0);I G=a,a2=a+J,a3=a+F*P,a4=a3+J,b1=b,b2=b+nh,q=b+J*n,o=q+nh;Y c1=c,c2=c+nh,r=c+F*n,s=r+nh,g=U.a,h=U.b,i=U.e;Dn AZ;
#define YP U.y[p]
#define VP U.v[p]
#define T0 U.t[p][0]
#define T1 U.t[p][1]
#define T2 U.t[p][2]
#define B3 (ad?FE:t0?FD:FC)
D3(G,P,g,U.x,F,J,F,J);for(L p=d-1;p>=0;--p){L j=p*32;D9(&AZ,g,b1+j,n,J,J,YP,VP);EQ(&AZ,T0);Ds(YP,VP,T0,p?b1+j-32:a3,p?n:P,F,J,1);}D0(a3,P,F,J,l,J);for(L p=d-1;p>=0;--p){L j=p*32;Ey(&AZ,g,b2+j,o+j,n,J,T,h,i,YP,VP);EQ(&AZ,T1);Ds(h,i,T1,p?b2+j-32:a4,p?n:P,F,J,1);}El(a3,a4,P,F,J,l,T);F0(p,d)Ds(YP,VP,T2,G+p*32,P,F,J,0);D0(G,P,F,J,F,J);for(L p=d-1;p>=0;--p){L j=p*32;Ex(&AZ,g,o+j,n,J,T,YP,VP);EW(&AZ,T0,T1,T2,s+j,n,t0,ad);(ad?Ep:t0?Eo:En)(YP,VP,T0,s+j,p?o+j-32:a2,p?n:P,F,l,J,n,1);}Em(a2,P,F,J,T);F0(p,d){L j=p*32;D9(&AZ,g,o+j,n,J,T,h,i);ES(&AZ,T2,c2+j,n,t0,ad);B3(h,i,T2,c2+j,p+1<d?o+j+32:q,n,F,J,n,0,1);}F0(p,d){L j=p*32;Ez(&AZ,U.p,q+j,n,J,T,h,i,YP,VP);ES(&AZ,T0,c1+j,n,t0,ad);B3(h,i,T0,c1+j,p+1<d?q+j+32:a4,p+1<d?n:P,F,J,n,1,1);}D3(a4,P,g,U.x,F,J,l,T);for(L p=d-1;p>=0;--p)B3(YP,VP,T1,r+p*32,p?U.y[p-1]+16:NULL,p?32:0,l,J,n,0,0);if(t0)_mm_sfence();}
#define BV(o,a,b,c,d,e,f)UP(a,0,c)OM(o,#b"(%0)",c,0)UP(a+512,0,d)OM(o,#b"+512(%0)",d,1)UP(a+1024,0,e)OM(o,#b"+1024(%0)",e,2)UP(a+1536,0,f)OM(o,#b"+1536(%0)",f,3)
F1 cx(Ac a,Ai d,L m){L c=m&~3L;Y xp=d+(c-4);I ap=a+(c-4)*128;if(c>0){AS(L1 BV(VM,0,32,0,1,2,3)BV("vfnmsub231ps",64,96,4,5,6,7)BV("vfnmadd231ps",128,160,4,5,6,7)BV("vfnmadd231ps",192,224,4,5,6,7)Cz(0,1,2,3,4,0,5,2,6,7)"vmovaps %%xmm6,(%1)\n"SQ("$2048",0)SQ("$16",1)"cmpq %2,%0\njae 1b\n":W(ap),W(xp):"r"(a):C6);}for(L i=c;i<m;++i){I r=a+i*128;float s=0;for(int b=0;b<4;++b)for(int q=0;q<8;++q)s=BF(-r[16*b+q],r[16*b+q+8],s);d[i]=s;}}
#define Cf(q,b,h)WG(b,1,#q"(%0)","32+"#q"(%0)","512+"#q"(%0)","544+"#q"(%0)","288+"#q"(%0)","800+"#q"(%0)",h)
#define Cv(a,b,s,c,d,e,f)X(b,0,5)X(a,0,4)UP(0,s,0)UP(32,s,1)F2(0,4,5,8,12)N(0,c,1)F2(1,4,5,9,13)N(1,d,1)UP(64,s,0)UP(96,s,1)F2(0,4,5,10,14)N(0,e,1)F2(1,4,5,11,15)N(1,f,1)
#define Bm(k,a,b)X(0+k,0,a)X(32+k,0,b)
#define B7(k,a,b)X(512+k,0,a)X(544+k,0,b)
#define BQ(o,M,a,u,v,r)UP(o,2,u)N(u,M,1)UP(o,3,v)N(v,a,1)AY(v,u,r)
#define CX(k,b)Cv(256+k,768+k,4,b-128,b-96,b-64,b-32)BQ(0,b+0,b+32,4,5,6)Bm(k,0,1)AF(5,0,0,4,1,1,8)B7(k,0,1)AF(5,0,5,4,1,4,12)BQ(32,b+64,b+96,4,5,2)AF(5,0,0,4,1,1,13)Bm(k,0,1)AF(5,0,5,4,1,4,9)BQ(64,b+256,b+288,4,5,7)AF(5,0,0,4,1,1,10)BQ(96,b+320,b+352,0,1,3)B7(k,5,4)AM("64(%3)",5,5)AM("64(%2)",4,4)AU(4,5,14)B7(k,5,4)AF(1,5,5,0,4,4,15)Bm(k,4,5)AW(1,4,1)AW(0,5,0)AU(0,1,11)Cv(288+k,800+k,5,b+192,b+224,b+128,b+160)As("%8",2,3,4,5)
#define SG(q,b,n)Cf(q,b,X(n+768,0,5)X(n+256,0,4))
#define AA(s,a,b)AW(s,a,a)AW(s,b,b)
#define DL(c,A,d,e)LO Q0(aligned(128))void c(Ac a,Ac bc,Ai cc,L m,L n,Y bf){I Q=a,xp=bf+Dv,s0=bc,s8=bc+8*n,s4=bc+64*n,s2=bc+72*n;Y H=bf+Dw+32,ne=bf+FH,cp=cc,c1=cc+n;L ns=n*4,n2=n*8,n8=n*32,cg[5]={AO(xp),AO(ne),AO(cp),AO(c1),n8},ic=4,gc=4;AS(MQ("(%9)",7)X(0,7,7)X(4,7,3)C4(7,8,9,10,11)C4(3,12,13,14,15)Z4(6,2,7,3)L1 MQ("$4",7)"2:\n"CX(0,0)CX(4,512)R("$1024",1)R("$8",0)DQ(7,2b)As("32(%9)",2,3,4,5)R("$32",0)DJ(6)MQ("8(%9)",7)MQ("16(%9)",2)MQ("24(%9)",3)Ag(VA,6,2,7,3,"%7")AA(6,8,12)AA(2,9,13)AA(7,10,14)AA(3,11,15)Ag(A,8,9,10,11,"%2")Ag(A,12,13,14,15,"%3"):W(Q),W(H),W(s0),W(s8),W(s4),W(s2),W(ic),W(gc):"r"(ns),"r"(cg):C6);Q=a+256;H=bf+Dw+32;xp=bf+Dv+2;cp=cc+2*n;c1=cp+n;ic=(m-2)>>1;gc=4;AS(X(0,2,7)X(4,2,3)"jmp 1f\n.p2align 7\n.space 47,0x90\n1:\n"GP(0,7,0,1)A4(0,1,7,3,8,12,9,13)X(256,0,4)X(768,0,5)d e GP(64,7,0,1)A4(0,1,7,3,10,14,11,15)"2:\n"SG(0,0,4)SG(4,512,8)SG(8,1024,12)SG(12,1536,16)SG(16,2048,20)SG(20,2560,24)SG(24,3072,28)"decq %6\njz 3f\n"Cf(28,3584,R("$64",0)R("$4096",1)X(256,0,4)X(768,0,5))"jmp 2b\n.p2align 4\n3:\n"Bj(3584,1,"28(%0)","60(%0)","540(%0)","572(%0)","316(%0)","828(%0)","",S2(A,8,9,0,3),S2(A,12,13,0,4),A" %%ymm10,64(%3)\n",S2(A,14,15,64,4),A" %%ymm11,96(%3)\n"X(8,2,7)X(12,2,3))SQ("$12288",1)R("$832",0)R("$8",2)Ad("%8",3,4)MQ("$4",6)DJ(5):W(Q),W(H),W(xp),W(cp),W(c1),W(ic),W(gc):"r"(ne),"r"(n2):C6);}
DL(DP,VN,P0("2048(%0)")P0("2560(%0)"),"")DL(EO,VU,P0("2048(%0)")P0("2560(%0)"),PW("(%3,%8)")PW("64(%3,%8)")PW("(%4,%8)")PW("64(%4,%8)"))
#define Be(o,Z)X(Z,0,12)AP(#Z"(%0,%4)",13)AP(#Z"(%0,%4,2)",14)Ap(o,"(%1)",0,4,8)Ap(o,"32(%1)",1,5,9)Ap(o,"64(%1)",2,6,10)Ap(o,"(%1,%6)",3,7,11)
#define CN(o)X(0,0,12)AP("(%0,%4)",13)UP(0,1,14)UP(32,1,15)Ab(o,14,12,0)Ab(o,14,13,4)Ab(o,15,12,1)Ab(o,15,13,5)UP(64,1,14)AT("(%1,%6)",15)Ab(o,14,12,2)Ab(o,14,13,6)Ab(o,15,12,3)Ab(o,15,13,7)R("$4",0)R("%5",1)
LV Du(Ak,L ef){L ks=k*4,ns=n*4,rb=ef*4,n2=(k-1)>>1,D=(k-1)&1,i=0;for(;m-i>4||m-i==3;i+=3){L ct=n2;I ap=a+i*k,H=b;Y cp=c+i*n;AS(Be(VM,0)R("$4",0)R("%5",1)TJ(3)L1 Be(VF,0)R("%5",1)Be(VF,4)R("$8",0)R("%5",1)DJ(3)"2:\ntest %7,%7\njz 3f\n"Be(VF,0)"3:\n"Am(0,1,2,3,"%2","%6")R("%5",2)Am(4,5,6,7,"%2","%6")R("%5",2)Am(8,9,10,11,"%2","%6"):W(ap),W(H),W(cp),W(ct):"r"(ks),"r"(ns),"r"(rb),"r"(D):C6);}for(;i<m;i+=2){I ap=a+i*k,H=b;Y cp=c+i*n;L ct=k-1;AS(CN(VM)L1 CN(VF)DJ(3)Am(0,1,2,3,"%2","%6")R("%5",2)Am(4,5,6,7,"%2","%6"):W(ap),W(H),W(cp),W(ct):"r"(ks),"r"(ns),"r"(rb):C6);}}LO BS void rk(GR,L m,L n){for(L i=0;i<m;i+=4){L r=i+4<=m?i:m-4,j=0;I h=a+3*r;Y d=c+n*r;V x[4],y[4],AV[4];E(l,4){x[l]=SP(h+3*l);y[l]=SP(h+3*l+1);AV[l]=SP(h+3*l+2);Aa(x[l]);Aa(y[l]);Aa(AV[l]);}
#define R8(o){V p=C(b+(o)),q=C(b+n+(o)),s=C(b+2*n+(o));Aa(p);Aa(q);Aa(s);E(l,4)ST(d+l*n+(o),f(AV[l],s,f(y[l],q,x[l]*p)));}
for(;j+8*4<=n;j+=8*4){E(t,4)R8(j+8*t)}U1 for(;j+8<=n;j+=8)R8(j)if(j<n)R8(n-8)}}
LO BS void rk2(GR,L m,L n){for(L i=0;i<m;i+=4){L r=i+4<=m?i:m-4,j=0;I h=a+2*r;Y d=c+n*r;V x[4],y[4];E(l,4){x[l]=SP(h+2*l);y[l]=SP(h+2*l+1);Aa(x[l]);Aa(y[l]);}
#define R2(o){V p=C(b+(o)),q=C(b+n+(o));Aa(p);Aa(q);E(l,4)ST(d+l*n+(o),f(y[l],q,x[l]*p));}
for(;j+32<=n;j+=32){E(t,4)R2(j+8*t)}U1 for(;j+8<=n;j+=8)R2(j)if(j<n)R2(n-8)}}
LO BS void rk4(GR,L m,L n){for(L i=0;i<m;i+=4){L r=i+4<=m?i:m-4,j=0;I h=a+4*r;Y d=c+n*r;V x[4],y[4],z[4],w[4];E(l,4){x[l]=SP(h+4*l);y[l]=SP(h+4*l+1);z[l]=SP(h+4*l+2);w[l]=SP(h+4*l+3);Aa(x[l]);Aa(y[l]);Aa(z[l]);Aa(w[l]);}
#define R4(o){V p=C(b+(o)),q=C(b+n+(o)),u=C(b+2*n+(o)),v=C(b+3*n+(o));Aa(p);Aa(q);Aa(u);Aa(v);E(l,4)ST(d+l*n+(o),f(w[l],v,f(z[l],u,f(y[l],q,x[l]*p))));}
for(;j+32<=n;j+=32){E(t,4)R4(j+8*t)}U1 for(;j+8<=n;j+=8)R4(j)if(j<n)R4(n-8)}}F1 wd(G6);
#define Ml(p,r)_mm256_maskload_ps(p,GT(S1(r),Bv))
#define Mt(p,r,v)_mm256_maskstore_ps(p,GT(S1(r),Bv),v);
#define QS(i,v)ST(d+j+i*z,v);
static _Alignas(1<<21)float XS[5600000],ZR[1040];
#define SQB {QS(0,e)if(w){s=x-e;t=h-s;QS(1,g)QS(2,h)QS(3,t-g)QS(4,s)QS(5,t)QS(6,h-x)}else{s=g+h;t=s-e;QS(1,x)QS(2,x-t)QS(3,h)QS(4,s)QS(5,t)QS(6,e-g)}}
IV sq(Y d,I a,L m,L k,L H,L J,L z,int w){L r=k-J,fl=(r<J?r:J)&~7L;for(L i=0;i<H;i++,d+=J){I p=a+i*k,q=i+H<m?p+H*k:ZR;L j=0;for(;j<fl;j+=8){V e=C(p+j),x=C(p+J+j),g=C(q+j),h=C(q+J+j),s,t;SQB}for(;j<J;j+=8){L v=J-j,u=r-j;V e=Ml(p+j,v),x=Ml(p+J+j,u),g=Ml(q+j,v),h=Ml(q+J+j,u),s,t;SQB}}}LO L os(G6){L F=(m+1)>>1,kh=(k+1)>>1,J=(kh>210&&kh<=224)?224:(k+24)/64*32,N=(n+(J*2<k?8:12))/32*16,r=n-N,fl=(r<N?r:N)&~7L,z=F*J;if(J*N>z)z=J*N;if(F*N>z)z=F*N;z=((z+15)&~15)+208;Y X=sl?XS2:XS,d=X+14*z;sq(X,a,m,k,F,J,z,0);sq(X+7*z,b,k,n,J,N,z,1);sl++;F0(i,7)wd(X+i*z,X+(7+i)*z,d+i*z,F,N,J);sl--;
#define QL(i)C(d+j+i*z)
F0(i,F){Y u=c+i*n,v=i+F<m?u+F*n:X;L j=0;for(;j<fl;j+=8){V p=QL(0),q=p+QL(5),w=q+QL(6),y=QL(4);ST(u+j,p+QL(1));ST(u+N+j,q+y+QL(2));ST(v+j,w-QL(3));ST(v+N+j,w+y);}for(;j<N;j+=8){V p=QL(0),q=p+QL(5),w=q+QL(6),y=QL(4);L l=N-j,t=r-j;Mt(u+j,l,p+QL(1))Mt(u+N+j,t,q+y+QL(2))Mt(v+j,l,w-QL(3))Mt(v+N+j,t,w+y);}d+=N;}N=N*2<n?N*2:n;J*=2;if(J<k)for(L i=0;i<m;){L w=m-i;if(w>WM)w=w<WM+96?(w+3)/4*2:WM;wn(a+i*k+J,b+J*n,c+i*n,w,n,k-J,k,N,n,1);i+=w;}return N;}LO L EI(G6){if(m<=256&&k<=256&&n<384){if(k==160||(k>=176&&k<=192)||k>=210){if(k>224&&k<240)return 0;L nh=(n/64)*32;if(nh>128)nh=128;s6(B,O,nh,k,0);return 2*nh;}return 0;}if(k<192)return 0;L j=0;for(;n-j>=192;){L d=n-j,nh=(d>=384&&d<448)?96:((d/64)*32>128?128:(d/64)*32);for(L r=0;r<m;){L D=m-r,mb=D<=260?D:(D<=520?((D+1)>>1):256),kp=0;for(;k-kp>=192;){L rk=k-kp,e=rk<=256?rk:256;s6(a+r*k+kp,b+kp*n+j,c+r*n+j,mb,n,e,nh,k,kp?1:(kp+e<k?2:0));kp+=e;}if(kp<k){L rk=k-kp;int ad=kp!=0;if(rk>=16)wn(a+r*k+kp,b+kp*n+j,c+r*n+j,mb,n,rk,k,2*nh,2*nh,ad);else{for(L x=0;x<2*nh;x+=32){L ii=0;
#define TW(h)tl(a+(r+ii)*k+kp,b+kp*n+j+x,c+(r+ii)*n+j+x,n,k,n,rk,24,h,4,ad,24)
for(;ii+3<=mb;ii+=3)TW(3);if(mb-ii==2)TW(2);else if(mb-ii==1)TW(1);}}}r+=mb;}j+=2*nh;}return j;}LO A7 L EK(G6){L d=n-n%24;if(n>d&&n-d<=8)d-=24;for(L bs=0;bs<m;bs+=4){L r=bs+4<=m?bs:m-4;for(L x=0;x<d;x+=24)tl(a+r*k,b+x,c+r*n+x,n,k,n,k,16,4,3,0,16);}return d;}LO L EH(G3,L m,L n){L fl=n&~31L;int t0=(((uintptr_t)c&63)==0)&&((n&15)==0);for(L r=0;r<m;){L D=m-r,mb=D>320?(D<416?((D+3)/4)*2:320):D,me=mb&~1L;if(me>=8){cx(a+r*128,U.s+Dv,me);for(L x=0;x<fl;x+=32){if(t0)DP(a+r*128,b+x,c+r*n+x,me,n,U.s);else EO(a+r*128,b+x,c+r*n+x,me,n,U.s);}}else me=0;for(L i=me;i<mb;++i)for(L x=0;x<fl;x+=32)tl(a+(r+i)*128,b+x,c+(r+i)*n+x,n,128,n,128,24,1,4,0,24);r+=mb;}if(t0)_mm_sfence();return fl;}F1 wd(G6){
#define D1(o,e)CF(a,b+(o),c+(o),O,e)
#define D2(o,e)Dq(a,b+(o),c+(o),O,e)
#define P2(o,e)Er(a,b+(o),c+(o),O,e)
#define OE(o)oe(a,b+(o),c+(o),O)
#define E3 e3(a,b+n-3,c+n-3,O)
#define E8 e8(a,b+n-8,c+n-8,O)
#define DD(o,a,b)if(!D)S if(D==1&&(a)){OE(o);S}if(D<=3&&(b)){E3;S}if(D<=8){E8;S}
L j=0;if(((sl==0&&m<1025&&n<1025&&k<1025)||(sl==1&&m<513&&n<513&&k<513))&&m>308&&n>308&&k>308){j=os(B,O);L D=n-j;DD(j,1,1)}else if(m>=160&&k>=160&&(n>=192||(n==160&&k>=192&&m<=256&&k<=256))){j=EI(B,O);if(j){L D=n-j;DD(j,k<=2048,k<=2048)}}if(j==0&&k==128&&m>=24&&n>=32&&!(n>=36&&n<=43&&m<48)){j=EH(B,m,n);L D=n-j;DD(j,m>=8,(D==2||D==3)&&m>=4)}if((j==0&&((((m>=24||(m>=12&&n*k>8000)||m>=5&&m<12&&n>=64&&k>=1024||m>=7&&m<12&&n==127&&k>=512)&&k>=48)||(m>=24&&k>=24&&n>=96))&&((n>=29&&n<=35)||n>=44||(n>35&&m>=48&&k>=96))))||(j>0&&n-j>=29)){L D=n-j,fl=(D+7)&~31L;int eg=D>fl&&D-fl<=8&&k<=2048;if(D>fl&&D-fl<=8&&!eg)fl-=32;if(fl){for(L x=0;x<fl;x+=NC){L cs=fl-x<NC?fl-x:NC;for(L r=0;r<m;){L rw=m-r;if(rw>WM)rw=rw<WM+96?((rw+3)/4)*2:WM;wn(a+r*k,b+j+x,c+r*n+j+x,rw,n,k,k,cs,D-x,0);r+=rw;}}if(eg){if(D-fl==1)OE(j+fl);else if(D-fl<=3)E3;else E8;S}j+=fl;if(j>=n)S}}if(m>2&&m<=24&&n>=144&&k<=48&&k>=16){L nr=n&15,A=(n-nr)/16;if(nr>1&&nr<=8)A--;for(;j<16*A;j+=16)D1(j,8);if(nr==1&&m>=8){OE(j);S}}if(k<=8&&m>=4&&(m>=16||!(m&3))&&n>=48)j=EK(B,O);int d=m>=16&&k>=32&&k<=2048,pk=m>=56&&k>=144;for(;j<n;){L D=n-j;if(D==9&&d){EC(a,b+j,c+j,O);S}if((D==10||D==11)&&m>=32&&k>=48&&k<=2048){EB(a,b+j,c+j,O,D);S}if(d&&(D==18||D==19)){D1(j,8);E3;S}if(d&&(D==26||D==27)){if(pk)P2(j,16);else D2(j,16);E3;S}if(d&&(D==17||D==25||D==33)){if(D==25){if(pk)P2(j,16);else D2(j,16);}else{D1(j,8);if(D==33)D1(j+16,8);}OE(n-1);S}if(D>24&&D<=32&&m>=3&&m!=4&&m<=23&&k>=2&&k<=4096&&(n<64||n*k<11500)){Du(a,b+j,c+j,O,D-8);S}if(D==25&&m>=8&&k>=16&&k<=2048){D2(j,16);OE(j+24);S}if(D==17&&m>=8&&k>=16&&k<=2048){D1(j,8);OE(n-1);S}if(D==26&&m>=8&&k>=16&&k<=2048){D2(j,16);E3;S}if(D==33&&m>=16&&k>=16&&k<=2048){D1(j,8);D1(j+16,8);OE(n-1);S}if((D==34||D==35)&&d){Du(a,b+j,c+j,O,24);E3;S}if(D<=16||(D>24&&D<=32)){if(D<=8)j=n-16;D1(j,n-j<16?n-j-8:8);j+=16;}else{if(pk)P2(j,D>=24?16:D-8);else D2(j,n-j<24?n-j-8:16);j+=24;}}}
#define A2(o,m,t,a,b)AP(m,t)Ab(o,12,t,a)Ab(o,13,t,b)
#define Cu(o,Z)UP(0,2,12)AT("(%2,%7)",13)A2(o,#Z"(%0)",14,0,1)A2(o,#Z"(%0,%5)",15,2,3)A2(o,#Z"(%0,%5,2)",14,4,5)A2(o,#Z"(%1)",15,6,7)
#define DG(o,Z)Cu(o,Z)A2(o,#Z"(%1,%5)",14,8,9)
#define BL(a,b)QP(a,0,3)AK(b,"(%3,%7)")
#define Ah(a,b)BL(a,b)R("%6",3)

#define CZ(A,a)AS(A(VM,0)Ad("$4",0,1)R("%6",2)TJ(4)L1 A(VF,0)R("%6",2)A(VF,4)Ad("$8",0,1)R("%6",2)DJ(4)"2:\ntest %8,%8\njz 3f\n"A(VF,0)"3:\n"a:W(ap),W(aq),W(H),W(cp),W(ct):"r"(ks),"r"(ns),"r"(eg),"r"(D):C6)
LV sm(Ak,L ef){L ks=k*4,ns=n*4,eg=ef*4,n2=(k-1)>>1,D=(k-1)&1;for(L i=0;i<m;){if(m-i>=5){I ap=a+i*k,aq=ap+3*k,H=b;Y cp=c+i*n;L ct=n2;CZ(DG,Ah(0,1)Ah(2,3)Ah(4,5)Ah(6,7)BL(8,9));i+=5;}else{L r=m-4,ct=n2;I ap=a+r*k,aq=ap+3*k,H=b;Y cp=c+r*n;CZ(Cu,Ah(0,1)Ah(2,3)Ah(4,5)BL(6,7));break;}}}F1 md(G6){if(n==9&&m>=16&&k>=32&&k<=2048){EC(B,O);S}if((n==10||n==11)&&m>=32&&k>=48&&k<=2048){EB(B,O,n);S}if(n==31&&m>=48&&k<=32){CF(B,O,8);CF(a,b+16,c+16,O,7);S}if(n==17&&m>=8&&k>=16&&k<=2048){CF(B,O,8);oe(a,b+16,c+16,O);S}if(n<=16){if(k<16&&m%5==4)sm(B,O,n-8);else CF(B,O,n-8);S}if((n==18||n==19)&&m>=16&&k>=32&&k<=2048){CF(B,O,8);e3(a,b+n-3,c+n-3,O);S}if(n<=24&&(m<56||k<144)){Dq(B,O,n-8);S}wd(B,O);}LO BS void fc34(G6);F1 tc2(G3,L m,L k);LO Q0(noinline)void gm(Ak){if(m<=0||n<=0)S if(k<=0){F0(i,m*n)c[i]=0;S}
#if defined(__linux__)&&defined(MADV_HUGEPAGE)
if(EX(!hpi,0))ihp();
#endif
if(k==2&&n>=32&&m>=4){rk2(B,m,n);S}if(k==3&&n>=32&&m>=4){rk(B,m,n);S}if(k==4&&n>=32&&m>=4){rk4(B,m,n);S}if(n<=8){if(n==1)dt(B,m,k);else if((n==3||n==4)&&(((m<25||(m<32&&k>=16&&k<=20))&&k<=32+(m<18)*12+(n==4&&m<25)*4)||(n==4&&m>=25&&m<32&&k<=29)||(n==3&&m>=25&&m<32&&k==21)))fc34(B,O);else if(n==2&&m>=4&&(m<32&&k<=24||m<25&&k<=32)&&k>=8)tc2(B,m,k);else if(n<=4&&((m>=12&&k>=16)||(m>=6&&k>=48)||(m>=12/n&&k>=64))&&k<=4096)nd(B,O);else if(n==2&&m>=4&&k>=8)tc(B,m,k);else if(n<=4)fc34(B,O);else nr(B,O);S}if(m<=2&&n>=32){if(m==1)r1(B,n,k);else r2(B,n,k);S}if(k>=32){if(m==3&&n>=32&&(k>=64||!(n&31)||(n&31)>=20)){r3(B,n,k);S}if((m==6||m==9)&&n>=64&&(!(n&31)||(n>=96&&((n&31)>=20||n>=160)))&&(m==6||k<1024)){r3(B,n,k);r3(a+3*k,b,c+3*n,n,k);if(m==9)r3(a+6*k,b,c+6*n,n,k);S}}if(k>=64){if(m==4&&(n>=192||(n>=72&&n%24==0)||k>=512&&(n==95||n>=189&&n<192)||k>=1024&&n>=95&&n<192)){DT(B,n,k);S}if(m==5&&n>=192){r3(B,n,k);Dz(a+3*k,b,c+3*n,n,k);S}if(m==6&&n>=192){r3(B,n,k);r3(a+3*k,b,c+3*n,n,k);S}if(m==7&&n>=192&&k<1024){DT(B,n,k);r3(a+4*k,b,c+4*n,n,k);S}if(m==8&&n>=192&&k<1024){DT(B,n,k);DT(a+4*k,b,c+4*n,n,k);S}}if((unsigned)(n-25)<=7&&m>=3&&m!=4&&(m<=23||k<16)&&k>=2&&k<=4096&&(m<16||k<32||n>27)){Du(B,O,n-8);S}md(B,O);}
#define O4(o){V _v=C(b+(o));ST(c0+(o),u0*_v);ST(c1+(o),u1*_v);ST(c2+(o),u2*_v);ST(c3+(o),u3*_v);}
#define W4(r,u) ST((r)+j,(u)*b0);ST((r)+j+8,(u)*b1);
LO BS void o1(I a,I b,Y c,L m,L n){if(n>=8){L i=0;if(n<=384)for(;i+4<=m;i+=4){V u0=SP(a+i),u1=SP(a+i+1),u2=SP(a+i+2),u3=SP(a+i+3);Y c0=c+i*n,c1=c0+n,c2=c1+n,c3=c2+n;L j=0;for(;j+16<=n;j+=16){V b0=C(b+j),b1=C(b+j+8);W4(c0,u0)W4(c1,u1)W4(c2,u2)W4(c3,u3)}for(;j+8<n;j+=8)O4(j)if(j<n)O4(n-8)}for(;i<m;++i){V u=SP(a+i);Y cr=c+i*n;L j=0;for(;j+32<=n;j+=32){E(t,4)ST(cr+j+8*t,u*C(b+j+8*t));}for(;j+8<n;j+=8)ST(cr+j,u*C(b+j));if(j<n)ST(cr+n-8,u*C(b+n-8));}S}for(L i=0;i<m;i++)for(L j=0;j<n;j++)c[i*n+j]=a[i]*b[j];}
LO BS void n8f(GR){V b0=C(b),b1=C(b+8),b2=C(b+16),b3=C(b+24),b4=C(b+32),b5=C(b+40),b6=C(b+48),b7=C(b+56);E(i,8){I r=a+8*i;V x=SP(r)*b0+SP(r+1)*b1;x=f(SP(r+2),b2,x);x=f(SP(r+3),b3,x);x=f(SP(r+4),b4,x);x=f(SP(r+5),b5,x);x=f(SP(r+6),b6,x);x=f(SP(r+7),b7,x);ST(c+8*i,x);}}
A6 void challenge_gemm(GR,int d,int AY,int Aa){if(Aa==1){o1(a,b,c,d,AY);S}if(d==8&&AY==8&&Aa==8){n8f(B);S}if((unsigned)AY-5u<=3u&&Aa>=2){if(d==7){ET(B,AY,Aa);S}if(d==3){Ee(B,AY,Aa);S}if(d==6){EU(B,AY,Aa);S}if(d==5){EV(B,AY,Aa);S}}if((unsigned)AY-9u<=7u&&(unsigned)d-4u<=11u&&Aa>=2&&Aa<=64){if((Aa<=12&&Aa!=9)||(Aa>20?0x19C0:0x1840)>>d&1){CF(a,b,c,d,AY,Aa,AY-8);S}sm(B,d,AY,Aa,AY-8);S}if((unsigned)AY-17u<=7u&&(unsigned)d-3u<=12u&&Aa>=2&&Aa<=31){Dq(B,d,AY,Aa,AY-8);S}gm(B,d,AY,Aa);}LO BS void fc34(G6){I lt=b+(k-1)*n;AI AB=n==4?L4(lt):_mm_castsi128_ps(_mm_loadl_epi64((__m128i_u*)lt));if(n==3)AB=_mm_insert_ps(AB,_mm_load_ss(lt+2),32);L r=0;if(m>=8)for(;;r+=8){if(r+8>m&&m-r<5)break;L q=r+8<=m?r:m-8;AI x[8]={0};F0(p,k-1){AI w=L4(b+p*n);E(i,8)x[i]=MF(w,MB(a+(q+i)*k+p),x[i]);}E(i,8)x[i]=MF(AB,MB(a+(q+i)*k+k-1),x[i]);E(i,7)S4(c+(q+i)*n,x[i]);Cw(c+(q+7)*n,x[7]);if(q+8>=m){r=m;break;}}for(;r<m;r++){AI s[8]={0};L p=0;for(;p+8<k;p+=8){E(t,8)s[t]=MF(L4(b+(p+t)*n),MB(a+r*k+p+t),s[t]);}for(;p+1<k;p++)s[0]=MF(L4(b+p*n),MB(a+r*k+p),s[0]);AI x=MF(AB,MB(a+r*k+k-1),((s[0]+s[1])+(s[2]+s[3]))+((s[4]+s[5])+(s[6]+s[7])));Cw(c+r*n,x);}}F1 tc2(G3,L m,L k){__m256i d=SR(0,0,1,1,2,2,3,3),e=SR(4,4,5,5,6,6,7,7);V mk=mr(k);for(L bs=0;bs<m;bs+=4){L i=bs+4<=m?bs:m-4;V x[4],y[4];E(t,4){V u=AN(C(a+(i+t)*k+k-8),mk);x[t]=PV(u,d)*C(b+2*k-16);y[t]=PV(u,e)*C(b+2*k-8);}for(L p=0;p+8<k;p+=8){V v=C(b+2*p),w=C(b+2*p+8);E(t,4){V u=C(a+(i+t)*k+p);x[t]=f(PV(u,d),v,x[t]);y[t]=f(PV(u,e),w,y[t]);}}E(t,4){V u=x[t]+y[t];AI AV=C2(u)+E1(u);Ct((__m128i_u*)(c+2*(i+t)),Cq(AV+B4(AV,AV)));}}}
#endif
