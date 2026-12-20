#include <cstdio>
#include <cstdint>
#include <random>
/* iteration counts of the same extended-Euclid used in trans.h (the 9-deep
   subtract chain counts as one outer iteration; inner subtracts counted too) */
template <class T> void inv_count(T a, T p, long &outer, long &sub)
{
    T ps1=1, ps2=0, dividend=p, divisor=a, rem, q=1, t; unsigned parity=0;
    while (divisor > 1) {
        outer++;
        rem = dividend - divisor; t = rem - divisor; int k=0;
        while (rem >= divisor && k < 8) { q += ps1; rem = t; t -= divisor; k++; sub++; }
        if (rem >= divisor) { q = dividend/divisor; rem = dividend - q*divisor; q *= ps1; sub += 1; }
        q += ps2; parity = ~parity; dividend = divisor; divisor = rem; ps2 = ps1; ps1 = q;
    }
}
int main(){
    std::mt19937_64 rng(12345);
    for (uint64_t pbits : {17u, 22u, 27u}) {
        uint64_t plo = 1ull<<(pbits-1);
        long o64=0,s64=0,o32=0,s32=0; int N=20000;
        for (int i=0;i<N;i++){
            uint64_t p = plo + (rng()% plo) | 1; // odd, ~pbits bits (not necessarily prime; fine for cost)
            uint64_t pp = p*p;
            uint64_t u = (rng() % (pp-2)) + 1;
            if (std::__gcd(u,pp)!=1) { i--; continue; }
            inv_count<uint64_t>(u, pp, o64, s64);
            uint64_t up = u % p; if (up==0){ i--; continue; }
            inv_count<uint32_t>((uint32_t)up, (uint32_t)p, o32, s32);
        }
        printf("p ~ 2^%llu : modinv64(mod p^2) outer=%.1f sub=%.1f | modinv32(mod p) outer=%.1f sub=%.1f  -> outer ratio %.2fx\n",
               (unsigned long long)pbits, (double)o64/N, (double)s64/N, (double)o32/N, (double)s32/N, (double)o64/o32);
    }
}
