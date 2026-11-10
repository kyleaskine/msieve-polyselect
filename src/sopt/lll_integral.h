/* Integral LLL reduction (de Weger's exact-integer LLL as given in H. Cohen, "A Course
 * in Computational Algebraic Number Theory", Algorithm 2.6.7), written for this
 * project. One implementation serves the host (GMP, through MpzArith in
 * sopt/sopt_exact.cpp) and the device (the fixed-width sign-and-size SzInt<L> of
 * sopt/szint.h, with overflow checks, through SzArith).
 *
 * Basis rows b_1..b_m of length n (1-based, as in Cohen), linearly independent;
 * delta = 1, i.e. rows k-1 and k are swapped while
 *     d_{k-1}^2 > d_k d_{k-2} + lambda_{k,k-1}^2,
 * where d_i is the Gram determinant of b_1..b_i and lambda_{k,j} = d_j mu_{k,j}. Every
 * swap lowers the product of the d_i, which are positive integers, so this terminates.
 * Size reduction rounds lambda_{k,l}/d_l to the nearest integer, halves toward zero.
 * A dependent row (some d_i = 0) is reported as LLL_DEPENDENT: size optimization's
 * lattice (f, g, x g, ..., x^(d-2) g with deg f = d, columns scaled by skew^j) never has
 * one, because its skew is at least 1 (sopt/sopt_skew.h).
 *
 * Copyright 2026 the msieve-polyselect authors, LGPL-2.1+.
 */
#pragma once

#include <gmp.h>

#include "core/hd.h"
#include "sopt/szint.h"

namespace ps { namespace dev {

enum { LLL_OK = 0, LLL_OVERFLOW = 1, LLL_DEPENDENT = 2 };

/* the arithmetic the algorithm needs; false means overflow (fixed width only).
 * Outputs never alias the inputs of mul, div_exact and divmod_floor; values are copied
 * only through set and exchange, never by assignment, so a fixed-width type can copy
 * just the limbs in use. */
template <int L> struct SzArith {
    using T = SzInt<L>;
    static PS_HD bool mul(T &r, const T &a, const T &b) { return sz::mul(r, a, b); }
    static PS_HD bool add(T &r, const T &a, const T &b) { return sz::add(r, a, b); }
    static PS_HD bool sub(T &r, const T &a, const T &b) { return sz::sub(r, a, b); }
    static PS_HD bool twice(T &r, const T &a) { return sz::twice(r, a); }
    static PS_HD bool neg(T &r, const T &a) { return sz::neg(r, a); }
    static PS_HD bool div_exact(T &q, const T &a, const T &b) { return sz::div_exact(q, a, b); }
    static PS_HD bool divmod_floor(T &q, T &r, const T &a, const T &b)
    {
        return sz::divmod_floor(q, r, a, b);
    }
    static PS_HD bool inc(T &r) { return sz::inc(r); }
    static PS_HD int cmp(const T &a, const T &b) { return sz::cmp(a, b); }
    static PS_HD int sgn(const T &a) { return sz::sgn(a); }
    static PS_HD void one(T &r) { sz::set_one(r); }
    static PS_HD void set(T &r, const T &a) { sz::set(r, a); }
    static PS_HD void exchange(T &a, T &b) { sz::exchange(a, b); }
};

template <class A, int M, int N> struct IntegralLLLState {
    using T = typename A::T;
    T B[M + 1][N + 1];   /* rows 1..m, columns 1..n */
    T D[M + 1];          /* D[0] = 1, D[i] = d_i */
    T lam[M + 1][M + 1]; /* lam[k][j] = lambda_{k,j}, j < k */
    T t, w, q, r;        /* temporaries, kept here rather than on a GPU thread's stack */
};

namespace lll_detail {

/* Gram-Schmidt data of row k from rows 1..k-1: lambda_{k,j} for j < k, then d_k */
template <class A, int M, int N> PS_HD int orthogonalize(IntegralLLLState<A, M, N> &S, int k, int n)
{
    typename A::T &t = S.t, &w = S.w, &u = S.q;
    for (int j = 1; j <= k; j++) {
        /* u = <b_k, b_j> */
        if (!A::mul(u, S.B[k][1], S.B[j][1]))
            return LLL_OVERFLOW;
        for (int c = 2; c <= n; c++)
            if (!A::mul(t, S.B[k][c], S.B[j][c]) || !A::add(u, u, t))
                return LLL_OVERFLOW;
        /* u = (d_i u - lambda_{k,i} lambda_{j,i}) / d_{i-1}, exactly */
        for (int i = 1; i < j; i++) {
            if (!A::mul(t, S.D[i], u) || !A::mul(w, S.lam[k][i], S.lam[j][i]) || !A::sub(t, t, w) ||
                !A::div_exact(u, t, S.D[i - 1]))
                return LLL_OVERFLOW;
        }
        if (j < k)
            A::set(S.lam[k][j], u);
        else if (A::sgn(u) == 0)
            return LLL_DEPENDENT;
        else
            A::set(S.D[k], u);
    }
    return LLL_OK;
}

/* size-reduce row k against row l < k, if 2 |lambda_{k,l}| > d_l */
template <class A, int M, int N> PS_HD int size_reduce(IntegralLLLState<A, M, N> &S, int k, int l, int n)
{
    typename A::T &t = S.t, &q = S.q, &r = S.r;
    if (!A::twice(t, S.lam[k][l]))
        return LLL_OVERFLOW;
    if (A::sgn(t) < 0 && !A::neg(t, t))
        return LLL_OVERFLOW;
    if (A::cmp(t, S.D[l]) <= 0)
        return LLL_OK;
    /* q: lambda_{k,l} / d_l to the nearest integer, halves toward zero */
    if (!A::divmod_floor(q, r, S.lam[k][l], S.D[l]) || !A::twice(t, r))
        return LLL_OVERFLOW;
    const int c = A::cmp(t, S.D[l]);
    if ((c > 0 || (c == 0 && A::sgn(q) < 0)) && !A::inc(q))
        return LLL_OVERFLOW;
    /* b_k -= q b_l; lambda_{k,l} -= q d_l; lambda_{k,i} -= q lambda_{l,i} for i < l */
    for (int col = 1; col <= n; col++)
        if (!A::mul(t, q, S.B[l][col]) || !A::sub(S.B[k][col], S.B[k][col], t))
            return LLL_OVERFLOW;
    if (!A::mul(t, q, S.D[l]) || !A::sub(S.lam[k][l], S.lam[k][l], t))
        return LLL_OVERFLOW;
    for (int i = 1; i < l; i++)
        if (!A::mul(t, q, S.lam[l][i]) || !A::sub(S.lam[k][i], S.lam[k][i], t))
            return LLL_OVERFLOW;
    return LLL_OK;
}

/* whether d_{k-1}^2 > d_k d_{k-2} + lambda_{k,k-1}^2 (the Lovasz test fails, delta = 1) */
template <class A, int M, int N> PS_HD int needs_swap(IntegralLLLState<A, M, N> &S, int k, bool &swap)
{
    typename A::T &t = S.t, &w = S.w, &r = S.r;
    if (!A::mul(t, S.D[k], S.D[k - 2]) || !A::mul(w, S.lam[k][k - 1], S.lam[k][k - 1]) ||
        !A::add(t, t, w) || !A::mul(r, S.D[k - 1], S.D[k - 1]))
        return LLL_OVERFLOW;
    swap = A::cmp(r, t) > 0;
    return LLL_OK;
}

/* exchange rows k-1 and k and update the Gram-Schmidt data (Cohen's SWAP) */
template <class A, int M, int N>
PS_HD int exchange_rows(IntegralLLLState<A, M, N> &S, int k, int kmax, int n)
{
    typename A::T &t = S.t, &w = S.w, &q = S.q, &r = S.r;
    for (int c = 1; c <= n; c++)
        A::exchange(S.B[k][c], S.B[k - 1][c]);
    for (int j = 1; j < k - 1; j++)
        A::exchange(S.lam[k][j], S.lam[k - 1][j]);
    /* lambda = lambda_{k,k-1}, which the exchange leaves as it is */
    const typename A::T &lambda = S.lam[k][k - 1];
    /* q = (d_{k-2} d_k + lambda^2) / d_{k-1}, the new d_{k-1} */
    if (!A::mul(t, S.D[k - 2], S.D[k]) || !A::mul(w, lambda, lambda) || !A::add(t, t, w) ||
        !A::div_exact(q, t, S.D[k - 1]))
        return LLL_OVERFLOW;
    for (int i = k + 1; i <= kmax; i++) {
        /* r = new lambda_{i,k} = (d_k lambda_{i,k-1} - lambda lambda_{i,k}) / d_{k-1};
         * new lambda_{i,k-1} = (q lambda_{i,k} + lambda r) / d_k, from the old lambda_{i,k},
         * which r then replaces */
        if (!A::mul(t, S.D[k], S.lam[i][k - 1]) || !A::mul(w, lambda, S.lam[i][k]) || !A::sub(t, t, w) ||
            !A::div_exact(r, t, S.D[k - 1]))
            return LLL_OVERFLOW;
        if (!A::mul(t, q, S.lam[i][k]) || !A::mul(w, lambda, r) || !A::add(t, t, w) ||
            !A::div_exact(S.lam[i][k - 1], t, S.D[k]))
            return LLL_OVERFLOW;
        A::exchange(S.lam[i][k], r);
    }
    A::set(S.D[k - 1], q);
    return LLL_OK;
}

} // namespace lll_detail

/* LLL-reduce rows 1..m (m <= M) of length n (n <= N) in place */
template <class A, int M, int N> PS_HD int integral_lll(IntegralLLLState<A, M, N> &S, int m, int n)
{
    A::one(S.D[0]);
    int k = 1, kmax = 0, st;
    while (k <= m) {
        if (k > kmax) {
            if ((st = lll_detail::orthogonalize(S, k, n)) != LLL_OK)
                return st;
            kmax = k;
        }
        if (k == 1) {
            k = 2;
            continue;
        }
        if ((st = lll_detail::size_reduce(S, k, k - 1, n)) != LLL_OK)
            return st;
        bool swap = false;
        if ((st = lll_detail::needs_swap(S, k, swap)) != LLL_OK)
            return st;
        if (swap) {
            if ((st = lll_detail::exchange_rows(S, k, kmax, n)) != LLL_OK)
                return st;
            if (k > 2)
                k--;
        } else {
            for (int l = k - 2; l >= 1; l--)
                if ((st = lll_detail::size_reduce(S, k, l, n)) != LLL_OK)
                    return st;
            k++;
        }
    }
    return LLL_OK;
}

/* the device interface sopt_lll.h uses: fixed width, M rows of length N */
template <int L, int M, int N> using LLLState = IntegralLLLState<SzArith<L>, M, N>;

template <int L, int M, int N> PS_HD int lll_exact(LLLState<L, M, N> &S)
{
    return integral_lll(S, M, N);
}

} } // namespace ps::dev
