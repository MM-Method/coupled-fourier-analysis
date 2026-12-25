"""Checks for two results of the paper (Propositions 5 and 8).

1. Conserved norm in pure convection:  E = sum p_j^2 + sum_{j,m} w_m q_j q_{j+m}.
   Test: random data on a periodic grid, exact time advance by matrix exponential.
2. Size of the secondary mode as kappa = kh -> 0, exact initial data.
   Test: leading coefficients of the paper against the exact 2x2 decomposition,
   evaluated with 60 digits.
Needs numpy, scipy, mpmath.   Run: python second_mode_and_norm_check.py
"""
import numpy as np, mpmath as mp
from scipy.linalg import expm
mp.mp.dps = 60
F = mp.mpf
# beta, gamma, d, b, c, order p, c_T (CV error), c_H (PV error in diffusion)
S = {
 "MMEX4": ([F(2)], [F(1)/2], F(-12), [F(15)/2], [F(-3)/2], 4, F(1)/360, F(1)/840),
 "MMEX6": ([F(9)/4, F(1)/36], [F(2)/3], F(-27)/2, [F(209)/24, F(1)/24], [F(-2)], 6, F(1)/5040, F(1)/15120),
 "MMEX8": ([F(5)/2, F(7)/54], [F(8)/9, F(1)/36], F(-15), [F(1439)/144, F(31)/144], [F(-8)/3, F(-1)/24], 8, F(1)/113400, F(1)/415800),
}

def conv_matrix(be, ga, n):
    """d/dt (p,q) = M (p,q) with a/h = 1; q[j] is the average of cell (j, j+1)."""
    M = np.zeros((2*n, 2*n))
    for j in range(n):
        for r, b in enumerate(be, 1):
            M[j, n+(j+r-1) % n] -= float(b); M[j, n+(j-r) % n] += float(b)
        for r, g in enumerate(ga, 1):
            M[j, (j+r) % n] += float(g); M[j, (j-r) % n] -= float(g)
        M[n+j, (j+1) % n] -= 1; M[n+j, j] += 1
    return M

def norm_matrix(be, n):
    """H = diag(I, W);  (Wq)_i = sum_r beta_r sum_{|m|<r} q_{i+m}."""
    W = np.zeros((n, n))
    for i in range(n):
        for r, b in enumerate(be, 1):
            for m in range(-r+1, r):
                W[i, (i+m) % n] += float(b)
    return np.block([[np.eye(n), np.zeros((n, n))], [np.zeros((n, n)), W]])

print("1. Conserved norm, 40 cells, random data, times up to 50 h/a")
rng = np.random.default_rng(1)
cases = {k: v[:2] for k, v in S.items()}
cases["central active flux"] = ([F(3)], [F(1)])
for name, (be, ga) in cases.items():
    n = 40; M = conv_matrix(be, ga, n); H = norm_matrix(be, n)
    u = rng.standard_normal(2*n); E0 = u @ H @ u
    dev = max(abs((v := expm(M*t) @ u) @ H @ v/E0 - 1) for t in (0.37, 3.1, 50.0))
    print(f"  {name:20s} |HM+(HM)^T| = {abs(H@M+(H@M).T).max():.1e}  max|E/E0-1| = {dev:.1e}"
          f"  eig(H) in [{np.linalg.eigvalsh(H).min():.4f}, {np.linalg.eigvalsh(H).max():.4f}]"
          f"  sum|u|^2 ratio at t=3.1: {np.sum((expm(M*3.1)@u)**2)/np.sum(u**2):.3f}")

def parts(name, k):
    be, ga, d, b, c, p, cT, cH = S[name]
    s = mp.sin(k/2)/(k/2)
    B2 = -2*sum(g*mp.sin(r*k) for r, g in enumerate(ga, 1))/k
    B1 = 2*sum(g*mp.sin((r-F(1)/2)*k) for r, g in enumerate(be, 1))*s/k
    C = d+2*sum(g*mp.cos(r*k) for r, g in enumerate(c, 1))
    D = 2*sum(g*mp.cos((r-F(1)/2)*k) for r, g in enumerate(b, 1))
    De = mp.sqrt(B2**2+4*B1); T1, T2 = (B2+De)/2, (B2-De)/2
    # convection, m=1: PV part C2*T2, CV part C2, normalized moments start at (1,1)
    C2 = (T1-1)/De
    r1, r2 = -(C+D*s)/k**2, B1+B2
    m11, m12 = -C/k**2, -D*s/k**2
    q = mp.sqrt((m11-B1)**2+4*m12*B2); rs, rp = (m11+B1+q)/2, (m11+B1-q)/2   # secondary, primary (kh < pi)
    return C2*T2, C2, (r1-rp)/(rs-rp), (r2-rp)/(rs-rp)

print("2. Secondary-mode parts / predicted leading term (-> 1)")
for name, (be, ga, d, b, c, p, cT, cH) in S.items():
    w0 = sum((2*r-1)*x for r, x in enumerate(be, 1)); d0 = -(d+2*sum(c))
    lead = (cT*w0/(1+w0)**2, -cT/(1+w0)**2, (cT-cH)/d0, (1-w0)*(cT-cH)/d0**2)
    print(f"  {name}: w0={mp.nstr(w0,6)} d0={mp.nstr(d0,6)}  1/coefficients:", [mp.nstr(1/x, 14) for x in lead])
    for k in (F("0.2"), F("0.1"), F("0.05")):
        pw = (p, p, p+2, p+4)
        print("    kh =", mp.nstr(k, 3), [mp.nstr(x/(l*k**m), 8) for x, l, m in zip(parts(name, k), lead, pw)])
print("3. Secondary-mode part at finite kh: convection PV, CV; diffusion PV, CV")
for name in S:
    for f in (F(1)/4, F(1)/2, F(9)/10):
        print(f"  {name} kh={mp.nstr(f,3)}pi", [mp.nstr(x, 3) for x in parts(name, f*mp.pi)])
