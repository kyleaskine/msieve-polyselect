// The host build must not contract a*b + c into an fma, because CADO's C code is
// unfused. fma() must still fuse, because the port calls it where CADO's
// double_poly.cpp fuses.
//
// mul_add is compiled with FMA enabled, so without -ffp-contract=off GCC would emit
// vfmadd here. With a = b = 1 + 2^-30 and c = -(1 + 2^-29), a*b rounds to 1 + 2^-29
// and the unfused result is 0, while the fused result is 2^-60.

#include <cmath>

#include "check.h"

__attribute__((target("fma"), noinline)) static double mul_add(double a, double b, double c)
{
    return a * b + c;
}

int main()
{
    volatile double a = 1 + 0x1p-30, b = 1 + 0x1p-30, c = -(1 + 0x1p-29);
    CHECK_BITS(mul_add(a, b, c), 0.0);
    CHECK_BITS(std::fma(a, b, c), 0x1p-60);
    return check_done("test_fp_host");
}
