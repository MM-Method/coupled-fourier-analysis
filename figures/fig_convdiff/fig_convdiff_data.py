"""Data for fig_convdiff: MMEX4 branches near kh = pi and the RK4 limit.

Run this file (Spyder: F5), then compile fig_convdiff.tex in this folder.
Needs only numpy; takes some seconds. Writes
  branches_below.dat, branches_above.dat   panels (a), (b)
  rk4_MMEX4.dat, rk4_MMEX8.dat             panel (c)
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent      # data files go next to this script

# Coefficients of G and H, Table 1 of the paper: beta, gamma, d, b, c
SCHEMES = {
    "MMEX4": dict(beta=[2], gamma=[1/2], d=-12, b=[15/2], c=[-3/2]),
    "MMEX8": dict(beta=[5/2, 7/54], gamma=[8/9, 1/36], d=-15,
                  b=[1439/144, 31/144], c=[-8/3, -1/24]),
}


def symbols(scheme, kh):
    """Stencil symbols A, B, C, D and delta at one kh."""
    s = SCHEMES[scheme]
    A = -2j*sum(g*np.sin((r + 1)*kh) for r, g in enumerate(s["gamma"]))
    B = 2j*sum(g*np.sin((r + 0.5)*kh) for r, g in enumerate(s["beta"]))
    C = s["d"] + 2*sum(g*np.cos((r + 1)*kh) for r, g in enumerate(s["c"]))
    D = 2*sum(g*np.cos((r + 0.5)*kh) for r, g in enumerate(s["b"]))
    return A, B, C, D, 2j*np.sin(kh/2)


def save(name, header, columns):
    np.savetxt(HERE/name, np.column_stack(columns), fmt="%.10e",
               header=header, comments="")
    print("wrote", HERE/name)


def operator(scheme, kh, P):
    """Matrix L in units of nu/h^2; P = a h/nu (Gamma in the paper)."""
    A, B, C, D, delta = symbols(scheme, kh)
    return np.array([[-P*A + C, -P*B + D],
                     [-P*delta + delta*A, delta*B]], dtype=complex)


def follow(scheme, P, kh):
    """Both eigenvalues followed continuously; column 0 starts physical."""
    out = []
    for k in kh:
        w = np.linalg.eigvals(operator(scheme, k, P))
        # start: the physical mode is the one closest to the exact exponent
        old = out[-1] if out else [-1j*P*k - k**2, w[np.argmax(abs(w))]]
        if (abs(w[0] - old[0]) + abs(w[1] - old[1])
                > abs(w[1] - old[0]) + abs(w[0] - old[1])):
            w = w[::-1]
        out.append(w)
    return np.array(out)


# (a, b) decay rates at half and twice the threshold P* = sqrt(2)/8
kh = np.r_[np.linspace(0.02, np.pi - 0.05, 1500),
           np.linspace(np.pi - 0.05, np.pi + 0.05, 4000)[1:-1],
           np.linspace(np.pi + 0.05, 1.32*np.pi, 500)]
near = kh > 0.68*np.pi
for name, factor in (("below", 0.5), ("above", 2.0)):
    mu = follow("MMEX4", factor*np.sqrt(2)/8, kh)
    decay = -mu.real/kh[:, None]**2
    # keep every tenth point; the fine grid is needed only for following
    save(f"branches_{name}.dat", "kh_over_pi followed other",
         [kh[near][::10]/np.pi, decay[near, 0][::10], decay[near, 1][::10]])

# (c) largest nu dt/h^2 for which no mode grows with four-stage Runge-Kutta
peclet = np.logspace(-2, 3, 61)
kh = np.r_[1e-6, np.linspace(0.005, np.pi, 700)]
for scheme in SCHEMES:
    limit = []
    for P in peclet:
        mu = np.concatenate([np.linalg.eigvals(operator(scheme, k, P))
                             for k in kh])
        steps = np.linspace(0, 0.25 if P < 5 else 3/P, 1500)[1:]
        z = steps[:, None]*mu
        gain = np.abs(1 + z*(1 + z/2*(1 + z/3*(1 + z/4)))).max(axis=1)
        limit.append(steps[np.argmax(gain > 1 + 1e-9) - 1])
    save(f"rk4_{scheme}.dat", "P limit", [peclet, limit])
