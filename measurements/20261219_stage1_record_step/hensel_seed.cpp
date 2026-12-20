#include <cstdio>
#include <cstdint>
#include <random>
#include <numeric>
/* the exact modinv32 / montmul32 / montmul32_w from src/stage1/trans.h */
static uint32_t umulhi(uint32_t a, uint32_t b){ return (uint32_t)(((uint64_t)a*b)>>32); }
static uint32_t modsub32(uint32_t a,uint32_t b,uint32_t p){ return a-b+(a<b?p:0); }
static uint32_t montmul32(uint32_t a,uint32_t b,uint32_t n,uint32_t w){
    uint32_t acc0=a*b, acc1=umulhi(a,b), acc2=0; const uint32_t q=acc0*w;
    uint64_t s=(uint64_t)acc0+q*n; acc0=(uint32_t)s;
    s=(uint64_t)acc1+umulhi(q,n)+(s>>32); acc1=(uint32_t)s; acc2+=(uint32_t)(s>>32);
    if(acc2||acc1>=n) return acc1-n; return acc1;
}
static uint32_t montmul32_w(uint32_t n){ uint32_t r=2+n; r=r*(2+n*r); r=r*(2+n*r); r=r*(2+n*r); return r*(2+n*r); }
static uint32_t modinv32(uint32_t a,uint32_t p){
    uint32_t ps1=1,ps2=0,dividend=p,divisor=a,rem,q=1,t,parity=0;
    while(divisor>1){ rem=dividend-divisor; t=rem-divisor;
        while(rem>=divisor){ q+=ps1; rem=t; t-=divisor; }
        q+=ps2; parity=~parity; dividend=divisor; divisor=rem; ps2=ps1; ps1=q; }
    return parity==0?ps1:p-ps1;
}
int main(){
    std::mt19937_64 rng(7);
    long bad_hi=0, bad_seed=0, overflow=0, n=0;
    for(int t=0;t<400000;t++){
        uint32_t pbits = 17 + rng()%11;                 /* p in 2^16..2^27 */
        uint32_t p = (uint32_t)((1u<<(pbits-1)) + (rng()%(1u<<(pbits-1)))) | 1u;
        if (p<3) continue;
        uint64_t pp=(uint64_t)p*p;
        uint64_t u=(rng()%(pp-2))+1;
        if (std::gcd(u,pp)!=1ull) continue;
        n++;
        if (!((uint32_t)(u>>32) < p)) bad_hi++;          /* Gemini's u_hi < p claim */
        uint32_t w32=montmul32_w(p);
        uint32_t a = montmul32((uint32_t)u,1u,p,w32);
        uint64_t sum = (uint64_t)a + (uint32_t)(u>>32);  /* watch 32-bit wrap */
        if (sum >> 32) overflow++;
        uint32_t u32=(uint32_t)sum; if(u32>=p) u32-=p;
        uint32_t x = montmul32(modinv32(u32,p),1u,p,w32);
        /* truth: u^-1 mod p */
        uint32_t truth = modinv32((uint32_t)(u%p),p);
        if (x!=truth) bad_seed++;
    }
    printf("cases=%ld  u_hi>=p: %ld  32-bit sum overflow: %ld  seed wrong: %ld\n", n, bad_hi, overflow, bad_seed);
}
