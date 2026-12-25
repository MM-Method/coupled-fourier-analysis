"""Data for fig_rates: decay rates under pure diffusion against kh/pi.

Run this file (Spyder: F5), then compile fig_rates.tex in this folder.
Needs only numpy. Writes rates_MMEX4.dat and rates_MMEX8.dat.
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


def S(kh):
    """Cell-averaging factor of a wave."""
    return np.sin(kh/2)/(kh/2)


def diffusion_rates(scheme, kh):
    """Primary and secondary eigenvalue, initial PV and CV rate, in nu k^2.

    The primary eigenvalue is the one between the two initial rates
    (proposition on the initial rates): the smaller one below kh = pi, the larger one above.
    """
    A, B, C, D, delta = symbols(scheme, kh)
    M = -np.array([[C, D*S(kh)], [delta*A/S(kh), delta*B]]).real/kh**2
    small, large = np.sort(np.linalg.eigvals(M).real)
    primary, secondary = (small, large) if kh < np.pi else (large, small)
    return primary, secondary, M[0].sum(), M[1].sum()


# the two sides of kh = pi are joined by a nan row, where the plot breaks
kh = np.r_[np.linspace(0.03, np.pi - 0.003, 500), np.nan,
           np.linspace(np.pi + 0.003, 2*np.pi - 0.03, 500)]
for scheme in SCHEMES:
    rates = np.array([diffusion_rates(scheme, k) if np.isfinite(k)
                      else [np.nan]*4 for k in kh])
    save(f"rates_{scheme}.dat", "kh_over_pi rho_primary rho_secondary r_PV r_CV",
         [kh/np.pi, *rates.T])
