"""Data for fig_reversal: MMEX4 under pure diffusion beyond and below kh = pi.

Run this file (Spyder: F5), then compile fig_reversal.tex in this folder.
Needs only numpy. Writes reversal.dat and below_pi.dat.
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


#======================== SELECTION: EDIT HERE ========================
scheme = "MMEX4"
CASES = {"reversal.dat": 10*np.pi/9,        # panels (a), (b): beyond pi
         "below_pi.dat": 3*np.pi/4}         # panels (c), (d): below pi
tau = np.linspace(0, 14, 4001)[1:]          # tau = nu k^2 t
#======================================================================

for name, kh in CASES.items():
    rho_p, rho_s, r_pv, r_cv = diffusion_rates(scheme, kh)
    columns, moments, alphas = [tau], [], []
    for r in (r_pv, r_cv):                  # two-mode solution
        alpha = (r - rho_p)/(rho_s - rho_p)     # initial coefficient of the secondary mode
        z = (1 - alpha)*np.exp(-rho_p*tau) + alpha*np.exp(-rho_s*tau)
        columns += [np.abs(z), -np.log(np.abs(z))/tau]
        moments.append(z)
        alphas.append(alpha)

    # Norm that pure convection conserves: E = PV^2 + w CV^2 for one
    # wavenumber, with the weight w(kh) of the conserved norm (MMEX4: w = 2).
    w = sum(b*np.sin((r + 0.5)*kh)
            for r, b in enumerate(SCHEMES[scheme]["beta"]))/np.sin(kh/2)
    E = moments[0]**2 + w*(S(kh)*moments[1])**2
    norm = np.sqrt(E/(1 + w*S(kh)**2))      # sqrt(E/E(0)); exact: exp(-tau)
    one = np.ones_like(tau)
    save(name, "tau amp_PV rate_PV amp_CV rate_CV exact "
         "rho_primary rho_secondary norm",
         columns + [np.exp(-tau), rho_p*one, rho_s*one, norm])
    print(f"  kh = {kh/np.pi:.4f} pi: rho_p = {rho_p:.4f}, rho_s = {rho_s:.4f}, "
          f"r_PV = {r_pv:.4f}, r_CV = {r_cv:.4f}\n"
          f"  initial coefficient of the secondary mode: PV {alphas[0]:.4f}, CV {alphas[1]:.4f}")
    flips = np.flatnonzero(np.diff(np.sign(moments[0])))
    print("  PV changes sign near tau =", tau[flips] if flips.size else "never")
