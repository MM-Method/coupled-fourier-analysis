"""Positivity of the norm weight w(kappa) for maximal-order MM schemes.

Checks Proposition 6 and Table 2 of the paper. Run this file (Spyder: F5).
Needs only numpy and scipy; takes under a minute.

Scheme with m, n, l coefficients beta, gamma, lambda and order 2(m+n+l)
(the paper writes s for this n, and n for the order):
  G_j + sum_s lam_s (G_{j+s} + G_{j-s})
    = (1/h) [sum_r beta_r (q_{j+r-1/2} - q_{j-r+1/2}) - sum_r gamma_r (p_{j+r} - p_{j-r})]
Weight: w = sum_r beta_r sin((r-1/2)k)/sin(k/2) / (1 + 2 sum_s lam_s cos(s k)).
"""
from fractions import Fraction as F

import numpy as np
from scipy.linalg import expm

K = np.linspace(0, np.pi, 4001)


def solve(a, b):
    """Exact solution of a x = b with fractions."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for i in range(n):
        p = next(j for j in range(i, n) if m[j][i] != 0)
        m[i], m[p] = m[p], m[i]
        m[i] = [x/m[i][i] for x in m[i]]
        for j in range(n):
            if j != i and m[j][i] != 0:
                f = m[j][i]
                m[j] = [x - f*y for x, y in zip(m[j], m[i])]
    return [row[-1] for row in m]


def scheme(m, n, l):
    """Coefficients beta, gamma, lambda: exact for x^k, k = 1, 3, 5, ..."""
    a, b = [], []
    for i in range(m + n + l):
        k = 2*i + 1
        a.append([F(2*(r**(k+1) - (r-1)**(k+1)), k+1) for r in range(1, m+1)]
                 + [F(-2*r**k) for r in range(1, n+1)]
                 + [F(-2*k*s**(k-1)) for s in range(1, l+1)])
        b.append(F(int(k == 1)))
    x = solve(a, b)
    return x[:m], x[m:m+n], x[m+n:]


def weight(beta, lam):
    num = sum(float(b)*(1 + 2*sum(np.cos(j*K) for j in range(1, r)))
              for r, b in enumerate(beta, 1))
    den = 1 + 2*sum((float(c)*np.cos(s*K) for s, c in enumerate(lam, 1)), 0*K)
    return num/den, den


def proved(m, n, l):
    """Cases (a)-(c) of Proposition 6."""
    return l == 0 or (n == 0 and l <= m) or (l <= n and l <= m <= n + 1)


def conservation(m, n, l, cells=40, seed=1):
    """Relative change of E and of the plain sum of squares, random data."""
    beta, gamma, lam = scheme(m, n, l)
    I = np.eye(cells)

    def shift(s):                            # (shift(s) v)_j = v_{j+s}
        return np.roll(I, s, axis=1)
    # q_{j+1/2} is stored at index j
    Q = sum(float(b)*(shift(r-1) - shift(-r)) for r, b in enumerate(beta, 1))
    P = sum((float(g)*(shift(r) - shift(-r)) for r, g in enumerate(gamma, 1)), 0*I)
    L = I + sum((float(c)*(shift(s) + shift(-s)) for s, c in enumerate(lam, 1)), 0*I)
    W = np.linalg.solve(L, sum(float(b)*sum(shift(j) for j in range(1-r, r))
                               for r, b in enumerate(beta, 1)))
    A = np.block([[np.linalg.solve(L, P), -np.linalg.solve(L, Q)],
                  [-(shift(1) - I), 0*I]])
    u = np.random.default_rng(seed).standard_normal(2*cells)
    H = np.block([[I, 0*I], [0*I, W]])
    change, plain = 0, 0
    for t in (3.1, 50.0):
        v = expm(A*t) @ u
        change = max(change, abs(v @ H @ v/(u @ H @ u) - 1))
        plain = max(plain, abs(v @ v/(u @ u) - 1))
    return change, plain


if __name__ == "__main__":
    print("Families, m = 1..8, n = 0..8, weight sampled at 4001 points")
    for l in range(5):
        rows = []
        for m in range(1, 9):
            for n in range(9):
                beta, gamma, lam = scheme(m, n, l)
                w, den = weight(beta, lam)
                rows.append((n, w.min(), den.min(), w[-1], proved(m, n, l)))
        print(f"l={l}: {len(rows)} schemes, order {2+2*l} to {32+2*l}, "
              f"proved {sum(r[4] for r in rows)}, "
              f"smallest w: n=0 {min(r[1] for r in rows if r[0] == 0):.4f}, "
              f"n>0 {min(r[1] for r in rows if r[0] > 0):.4f}; "
              f"smallest denominator {min(r[2] for r in rows):.2e}; "
              f"largest w(pi) {max(r[3] for r in rows):.6f} (pi^2/4 = {np.pi**2/4:.6f})")
    print("\nSingle schemes")
    for c in [(1, 0, 0), (1, 1, 0), (2, 1, 0), (2, 2, 0), (8, 8, 0),
              (1, 0, 1), (1, 1, 1), (2, 1, 1), (2, 2, 1), (2, 2, 2)]:
        beta, gamma, lam = scheme(*c)
        w, den = weight(beta, lam)
        print(c, "order", 2*sum(c), "beta", [str(x) for x in beta][:2],
              "gamma", [str(x) for x in gamma][:2], "lambda", [str(x) for x in lam][:2],
              f"w(0)={w[0]:.4f} w(pi)={w[-1]:.4f}")
    print("\nConservation, 40 cells, random data, at/h = 3.1 and 50")
    for c in [(1, 1, 0), (3, 3, 0), (1, 0, 1), (1, 1, 1), (2, 1, 1), (2, 2, 2), (5, 2, 1)]:
        e, p = conservation(*c)
        print(c, f"change of E {e:.1e}, of the plain sum {p:.1%}")
