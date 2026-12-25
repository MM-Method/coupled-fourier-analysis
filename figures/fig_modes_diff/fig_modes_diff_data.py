"""Data for fig_modes_diff: the two modes of pure diffusion.

Run this file (Spyder: F5), then compile fig_modes_diff.tex in this folder.
Needs only numpy. For each scheme it writes
  diff_<scheme>.dat  kh_over_pi rate_p rate_s share_PV share_CV
rate = (kh)^2*rho is the decay rate of a mode in units of nu/h^2.
share_PV, share_CV: initial amplitude coefficient of the secondary mode,
that is, its part of the initial value of the moment, which is one. Its sign is kept in the file and the magnitude is plotted. All
seven schemes of Table 1 are written; choose the ones to plot in the
.tex file.
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent      # data files go next to this script

# Table 1 of the paper: lambda, beta, gamma; theta, d, b, c
SCHEMES = {
    "MMEX4": (0, [2], [1/2], 0, -12, [15/2], [-3/2]),
    "MMEX6": (0, [9/4, 1/36], [2/3], 0, -27/2, [209/24, 1/24], [-2]),
    "MMEX8": (0, [5/2, 7/54], [8/9, 1/36],
              0, -15, [1439/144, 31/144], [-8/3, -1/24]),
    "MMEX10": (0, [47/18, 7/36, 1/900], [1, 1/20],
               0, -47/3, [38083/3600, 1183/3600, 1/900], [-3, -3/40]),
    "MMCOM6": (-1/8, [3], [9/8], -1/32, -15, [315/32], [-75/32]),
    "MMCOM8": (-1/6, [13/4, -1/108], [23/18],
               -1/20, -159/10, [421/40, -1/40], [-51/20]),
    "MMCOM10": (-2/9, [7/2, -1/18], [38/27, -1/108],
                -1/12, -33/2, [1175/108, -5/27], [-89/36, 1/36]),
}


def symbols(scheme, kh):
    """A/i, B/i, C and D of the paper, divided by the implicit symbols."""
    lam, beta, gamma, theta, d, b, c = SCHEMES[scheme]
    Lam, The = 1 + 2*lam*np.cos(kh), 1 + 2*theta*np.cos(kh)
    A = -2*sum(g*np.sin((r + 1)*kh) for r, g in enumerate(gamma))/Lam
    B = 2*sum(g*np.sin((r + 0.5)*kh) for r, g in enumerate(beta))/Lam
    C = (d + 2*sum(g*np.cos((r + 1)*kh) for r, g in enumerate(c)))/The
    D = 2*sum(g*np.cos((r + 0.5)*kh) for r, g in enumerate(b))/The
    return A, B, C, D


def S(kh):
    """Cell-averaging factor of a wave."""
    return np.sin(kh/2)/(kh/2)


def diffusion(scheme, kh):
    """rho_p, rho_s and the initial coefficients of the secondary mode in PV and CV."""
    A, B, C, D = symbols(scheme, kh)
    delta = 2*np.sin(kh/2)                  # delta/i
    m11, m12 = -C/kh**2, -D*S(kh)/kh**2
    m21, m22 = delta*A/S(kh)/kh**2, delta*B/kh**2
    r1, r2 = m11 + m12, m21 + m22
    root = np.sqrt((m11 - m22)**2 + 4*m12*m21)
    small, large = (m11 + m22 - root)/2, (m11 + m22 + root)/2
    below = kh < np.pi                      # Proposition on the initial rates
    p, s = np.where(below, small, large), np.where(below, large, small)
    # chi(r1) = m12 (r1 - r2) and chi(r2) = m21 (r2 - r1), chi(x)=(p-x)(s-x)
    a1 = -m12*(r1 - r2)/((s - r1)*(s - p))
    a2 = -m21*(r2 - r1)/((s - r2)*(s - p))
    return p, s, a1, a2


def save(name, header, columns):
    np.savetxt(HERE/name, np.column_stack(columns), fmt="%.10e",
               header=header, comments="")
    print("wrote", HERE/name)


if __name__ == "__main__":
    # a nan row at kh = pi breaks the curves there, where they jump
    kh = np.r_[np.linspace(0.05, np.pi - 1e-3, 400), np.nan,
               np.linspace(np.pi + 1e-3, 1.97*np.pi, 400)]
    for scheme in SCHEMES:
        p, s, pv, cv = diffusion(scheme, kh)
        # below 1e-10 the coefficients are rounding error
        pv = np.where(np.abs(pv) < 1e-10, np.nan, pv)
        cv = np.where(np.abs(cv) < 1e-10, np.nan, cv)
        save(f"diff_{scheme}.dat",
             "kh_over_pi rate_p rate_s share_PV share_CV",
             [kh/np.pi, kh**2*p, kh**2*s, pv, cv])
