"""Data for fig_modes_conv: the two modes of pure convection.

Run this file (Spyder: F5), then compile fig_modes_conv.tex in this folder.
Needs only numpy. For each scheme it writes
  conv_<scheme>.dat  kh_over_pi kstar_p kstar_s share_PV share_CV T_p T_s
kstar = kh*T is the modified wavenumber of a mode (frequency in a/h) and
T its phase speed divided by a.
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


def convection(scheme, kh):
    """T_p, T_s and the initial coefficients of the secondary mode in PV and CV."""
    A, B, _, _ = symbols(scheme, kh)
    B2, B1 = A/kh, B*S(kh)/kh
    Delta = np.sqrt(B2**2 + 4*B1)
    Tp, Ts = (B2 + Delta)/2, (B2 - Delta)/2
    # T_p - 1 = -(1 - T_D)/(1 - T_s) avoids the loss of digits at small kh
    Cs = -(1 - B1 - B2)/((1 - Ts)*Delta)
    return Tp, Ts, Cs*Ts, Cs


def save(name, header, columns):
    np.savetxt(HERE/name, np.column_stack(columns), fmt="%.10e",
               header=header, comments="")
    print("wrote", HERE/name)


if __name__ == "__main__":
    kh = np.linspace(0.05, 1.97*np.pi, 801)
    for scheme in SCHEMES:
        Tp, Ts, pv, cv = convection(scheme, kh)
        # below 1e-10 the coefficients are rounding error
        cut = np.where(np.abs(cv) < 1e-10, np.nan, 1)
        save(f"conv_{scheme}.dat",
             "kh_over_pi kstar_p kstar_s share_PV share_CV T_p T_s",
             [kh/np.pi, kh*Tp, kh*Ts, pv*cut, cv*cut, Tp, Ts])
