"""Signs and largest rates of the seven schemes, without sampling.

Needs numpy, sympy and mpmath. With x = sin(kh/2)^2 the entries of A = (kh)^2 M,
M from pure diffusion, are rational functions of x. Exact counts of their
zeros (Sturm sequences) on 0 <= x <= 1 show for 0 < kh < pi:
  signs   D1 > 0, sum gamma sin > 0, Lambda > 0, Theta > 0
  m11>m22 assumption of the proposition on the order of the decay rates
  bound   both rates lie in [0, D1(0)/Theta(0)], from trace and determinant
Interval arithmetic shows r1 > r2 (PV decays first) on pi <= kh <= 2 pi.
The conditions of Proposition 2 and a test of Proposition 7 follow below.
"""
import numpy as np
import sympy as sp
from mpmath import iv, mp

R = sp.Rational
x = sp.symbols("x")
# Table 1: lambda, beta, gamma, theta, d, b, c
SCHEMES = {
    "MMEX4": (0, [2], [R(1, 2)], 0, -12, [R(15, 2)], [R(-3, 2)]),
    "MMEX6": (0, [R(9, 4), R(1, 36)], [R(2, 3)], 0, R(-27, 2),
              [R(209, 24), R(1, 24)], [-2]),
    "MMEX8": (0, [R(5, 2), R(7, 54)], [R(8, 9), R(1, 36)], 0, -15,
              [R(1439, 144), R(31, 144)], [R(-8, 3), R(-1, 24)]),
    "MMEX10": (0, [R(47, 18), R(7, 36), R(1, 900)], [1, R(1, 20)], 0,
               R(-47, 3), [R(38083, 3600), R(1183, 3600), R(1, 900)],
               [-3, R(-3, 40)]),
    "MMCOM6": (R(-1, 8), [3], [R(9, 8)], R(-1, 32), -15, [R(315, 32)],
               [R(-75, 32)]),
    "MMCOM8": (R(-1, 6), [R(13, 4), R(-1, 108)], [R(23, 18)], R(-1, 20),
               R(-159, 10), [R(421, 40), R(-1, 40)], [R(-51, 20)]),
    "MMCOM10": (R(-2, 9), [R(7, 2), R(-1, 18)], [R(38, 27), R(-1, 108)],
                R(-1, 12), R(-33, 2), [R(1175, 108), R(-5, 27)],
                [R(-89, 36), R(1, 36)]),
}


def odd(n, square):
    """T_n(c)/c as a polynomial in x, for c^2 = square."""
    c = sp.symbols("c", positive=True)
    p = sp.Poly(sp.expand(sp.chebyshevt(n, c)/c), c)
    return sum(a*square**(m[0]//2) for m, a in p.terms())


def total(coefficients, f):
    return sp.expand(sum(v*f(r) for r, v in enumerate(coefficients, 1)))


def positive(e):
    """True if the polynomial e has no zero on [0, 1] and is positive."""
    p = sp.Poly(sp.expand(e), x)
    return p.count_roots(0, 1) == 0 and p.eval(R(1, 2)) > 0


def rate_difference(k, scheme):
    """(kh)^2 (r1 - r2) in interval arithmetic."""
    lam, beta, gamma, theta, d, b, c = scheme

    def q(v):
        v = sp.Rational(v)
        return iv.mpf(int(v.p))/int(v.q)

    def s(a, f, shift):                     # 2 sum a_r f((r - shift/2) k)
        return 2*sum((q(v)*f(k*(iv.mpf(2*r - shift)/2))
                      for r, v in enumerate(a, 1)), iv.mpf(0))
    Lam, The = 1 + 2*q(lam)*iv.cos(k), 1 + 2*q(theta)*iv.cos(k)
    u = 2*iv.sin(k/2)
    a11, a12 = -(q(d) + s(c, iv.cos, 0))/The, -s(b, iv.cos, 1)*u/k/The
    a21, a22 = -k*s(gamma, iv.sin, 0)/Lam, u*s(beta, iv.sin, 1)/Lam
    return a11 + a12 - a21 - a22


def certified(scheme):
    """r1 > r2 on an interval that contains [pi, 2 pi], by bisection."""
    todo = [(mp.pi*mp.mpf("0.9999"), 2*mp.pi*mp.mpf("1.00001"))]
    while todo:
        lo, hi = todo.pop()
        if rate_difference(iv.mpf([lo, hi]), scheme).a > 0:
            continue
        if hi - lo < 1e-8:
            return False
        mid = (lo + hi)/2
        todo += [(lo, mid), (mid, hi)]
    return True


iv.prec = 80
for name, scheme in SCHEMES.items():
    lam, beta, gamma, theta, d, b, c = scheme
    cos = 1 - 2*x
    Lam, The = 1 + 2*lam*cos, 1 + 2*theta*cos
    D1 = total(b, lambda r: odd(2*r - 1, 1 - x))             # /2 cos(kh/2)
    G = total(gamma, lambda r: sp.chebyshevu(r - 1, cos))    # sum/sin(kh)
    B1 = total(beta, lambda r: (-1)**(r - 1)*odd(2*r - 1, x))
    # A = (kh)^2 M, multiplied by Theta or Lambda; P = a12 a21 Theta Lambda
    a11 = -(d + 2*total(c, lambda r: sp.chebyshevt(r, cos)))
    a22 = 4*x*B1
    P = 16*x*(1 - x)*D1*G
    top = a11.subs(x, 0)/sp.sympify(The).subs(x, 0)
    b11, b22 = top*The - a11, top*Lam - a22
    signs = all(positive(e) for e in (D1, G, Lam, The))
    gap = positive(a11*Lam - a22*The)
    # both determinants are x times a polynomial that has to be positive
    bound = all(positive(e) for e in (
        a11*Lam + a22*The, b11*Lam + b22*The,
        sp.cancel(sp.expand(a11*a22 - P)/x),
        sp.cancel(sp.expand(b11*b22 - P)/x)))
    print(f"{name:8s} signs {signs}, m11>m22 {gap}, rates in [0, {top}] "
          f"{bound}, r1>r2 beyond pi {certified(scheme)}")

# Conditions of Proposition 2 on 0 < kh < 2 pi: B1 > 0, T_D < 1 and
# B2 + 2 B1 > 0 (calligraphic). B1 > 0 is Proposition 6. With k = kh,
#   f = k^2 Lambda (1 - T_D)      = k^2 Lambda + k g - h
#   e = k^2 Lambda (B2 + 2 B1)    = 2 h - k g
#   g = 2 sum gamma_r sin rk,  h = 2 sum beta_r [cos (r-1)k - cos rk].
# Beyond pi, g < 0 (see signs) and h > 0, so e > 0. On (0, 4] the exact Taylor
# series is used: the zeros of a polynomial with rational coefficients are
# counted after a bound for all later terms is subtracted. For f > 0 on
# [4, 2 pi] interval arithmetic is used.


def series(scheme, N):
    """Coefficients of k^0, k^2, ..., k^(2N) of f and e."""
    lam, beta, gamma = scheme[:3]
    F = sp.factorial

    def g(j):                               # coefficient of k^(2j) in k g
        return 0 if j == 0 else 2*sum(
            v*R((-1)**(j - 1)*r**(2*j - 1), F(2*j - 1))
            for r, v in enumerate(gamma, 1))

    def h(j):
        return 0 if j == 0 else 2*sum(
            v*R((-1)**j*((r - 1)**(2*j) - r**(2*j)), F(2*j))
            for r, v in enumerate(beta, 1))

    def L(j):                               # coefficient in k^2 Lambda
        if j == 0:
            return 0
        return (1 if j == 1 else 0) + 2*lam*R((-1)**(j - 1), F(2*j - 2))
    f = [sp.sympify(L(j) + g(j) - h(j)) for j in range(N + 1)]
    e = [sp.sympify(2*h(j) - g(j)) for j in range(N + 1)]
    return f, e


def positive_series(scheme, c):
    """(True if the function with the coefficients c is positive on (0, 4],
    order of its first term)."""
    lam, beta, gamma = scheme[:3]
    y, y0, N = sp.symbols("y"), 16, len(c) - 1
    first = next(j for j, v in enumerate(c) if v != 0)
    size = 4*(abs(R(lam)) + sum(map(abs, beta)) + sum(map(abs, gamma)))
    # |c_j| <= size 9^j/(2j - 2)!; for j > N the terms more than halve
    assert 9*y0*2 < 2*N*(2*N + 1)
    tail = 2*size*R(9**(N + 1)*y0**(N + 1 - first), sp.factorial(2*N))
    p = sp.Poly(sum(v*y**(j - first) for j, v in enumerate(c) if j >= first)
                - tail, y)
    return p.eval(0) > 0 and p.count_roots(0, y0) == 0, 2*first


def positive_iv(scheme, lo, hi):
    """f > 0 on [lo, hi] by bisection in interval arithmetic."""
    lam, beta, gamma = scheme[:3]

    def q(v):
        v = sp.Rational(v)
        return iv.mpf(int(v.p))/int(v.q)
    todo = [(mp.mpf(lo), mp.mpf(hi))]
    while todo:
        a, b = todo.pop()
        k = iv.mpf([a, b])
        g = 2*sum((q(v)*iv.sin(r*k) for r, v in enumerate(gamma, 1)), iv.mpf(0))
        h = 2*sum((q(v)*(iv.cos((r - 1)*k) - iv.cos(r*k))
                   for r, v in enumerate(beta, 1)), iv.mpf(0))
        if (k*k*(1 + 2*q(lam)*iv.cos(k)) + k*g - h).a > 0:
            continue
        if b - a < 1e-7:
            return False
        todo += [(a, (a + b)/2), ((a + b)/2, b)]
    return True


print()
for name, scheme in SCHEMES.items():
    f, e = series(scheme, 30)
    f0, order = positive_series(scheme, f)
    e0, _ = positive_series(scheme, e)      # e: (0, 4] contains (0, pi]
    f1 = positive_iv(scheme, 4, 2*mp.pi*mp.mpf("1.00001"))
    print(f"{name:8s} T_D < 1: {bool(f0) and f1} (1 - T_D ~ (kh)^{order - 2}), "
          f"B2 + 2 B1 > 0: {bool(e0)}")

# Direct test of Proposition 7 and Corollary 2 in double precision: one
# eigenvalue lies between the initial rates, the other on the stated side, and
# a moment changes sign exactly once beyond pi (PV) and never below.
print()
kappa = np.linspace(0.02, 2*np.pi - 0.02, 1500)
kappa = kappa[np.abs(kappa - np.pi) > 2e-3]
tau = np.concatenate(([0], np.logspace(-3, 3, 4000)))
for name, scheme in SCHEMES.items():
    lam, beta, gamma, theta, d, b, c = [np.array(v, dtype=float) for v in scheme]
    failed = 0
    for k in kappa:
        r = [np.arange(1, len(v) + 1) for v in (beta, gamma, b, c)]
        Lam, The, u = 1 + 2*lam*np.cos(k), 1 + 2*theta*np.cos(k), 2*np.sin(k/2)
        m11 = -(d + 2*c@np.cos(r[3]*k))/The/k**2
        m12 = -2*b@np.cos((r[2] - 0.5)*k)*u/k/The/k**2
        m21 = -2*gamma@np.sin(r[1]*k)/Lam/k
        m22 = 2*u*beta@np.sin((r[0] - 0.5)*k)/Lam/k**2
        r1, r2 = m11 + m12, m21 + m22
        lo, hi = np.linalg.eigvals([[m11, m12], [m21, m22]]).real[
            np.argsort(np.linalg.eigvals([[m11, m12], [m21, m22]]).real)]
        p, s = (lo, hi) if k < np.pi else (hi, lo)
        ok = min(r1, r2) - 1e-9 <= p <= max(r1, r2) + 1e-9
        changes = []
        for rate in (r1, r2):
            a = (p - rate)/(p - s)
            # z exp(s tau), which has the sign of z and does not underflow
            z = (1 - a)*np.exp(-(p - min(p, s))*tau) + a*np.exp(-(s - min(p, s))*tau)
            z = z[np.abs(z) > 1e-13]
            changes.append(int(np.sum(z[1:]*z[:-1] < 0)))
        failed += not (ok and changes == ([0, 0] if k < np.pi else [1, 0]))
    print(f"{name:8s} {len(kappa)} wavenumbers, violations: {failed}")
