"""Data for fig_maxrate: largest decay rate of the secondary mode against order.

Pure diffusion. The rates are in units of nu/h^2, that is kappa^2 rho with
kappa = kh, because this is the quantity that limits the time step.

Run this file (Spyder: F5), then compile fig_maxrate.tex in this folder.
Needs only numpy. Writes maxrate_explicit.dat, maxrate_compact.dat and, for a
closer look, rate_vs_kh_<scheme>.dat (both rates against kh/pi).
"""
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent      # data files go next to this script

# Table 1 of the paper. First derivative: lam, beta, gamma.
# Second derivative: theta, d, b, c. lam and theta are the implicit coefficients.
SCHEMES = {
    "MMEX4":   dict(order=4, lam="", beta="2", gamma="1/2",
                    theta="", d="-12", b="15/2", c="-3/2"),
    "MMEX6":   dict(order=6, lam="", beta="9/4 1/36", gamma="2/3",
                    theta="", d="-27/2", b="209/24 1/24", c="-2"),
    "MMEX8":   dict(order=8, lam="", beta="5/2 7/54", gamma="8/9 1/36",
                    theta="", d="-15", b="1439/144 31/144", c="-8/3 -1/24"),
    "MMEX10":  dict(order=10, lam="", beta="47/18 7/36 1/900", gamma="1 1/20",
                    theta="", d="-47/3", b="38083/3600 1183/3600 1/900",
                    c="-3 -3/40"),
    "MMCOM6":  dict(order=6, lam="-1/8", beta="3", gamma="9/8",
                    theta="-1/32", d="-15", b="315/32", c="-75/32"),
    "MMCOM8":  dict(order=8, lam="-1/6", beta="13/4 -1/108", gamma="23/18",
                    theta="-1/20", d="-159/10", b="421/40 -1/40", c="-51/20"),
    "MMCOM10": dict(order=10, lam="-2/9", beta="7/2 -1/18",
                    gamma="38/27 -1/108", theta="-1/12", d="-33/2",
                    b="1175/108 -5/27", c="-89/36 1/36"),
}
RK4_REAL_LIMIT = 2.785293563405             # |R(-x)| = 1 for four-stage RK4


def numbers(text):
    return [float(Fraction(t)) for t in text.split()]


def rates(scheme, kh):
    """Primary and secondary rate in nu/h^2 for 0 < kh < pi.

    Below pi the primary rate is the smaller eigenvalue (proposition on the initial rates). The
    eigenvalues at kh and 2 pi - kh are the same, so this is all of them.
    """
    s = {key: numbers(val) for key, val in SCHEMES[scheme].items()
         if key != "order"}
    cos = lambda coef, shift: 2*sum(
        (g*np.cos((r - shift)*kh) for r, g in enumerate(coef, 1)), 0*kh)
    sin = lambda coef, shift: 2*sum(
        (g*np.sin((r - shift)*kh) for r, g in enumerate(coef, 1)), 0*kh)
    Lam, Theta = 1 + cos(s["lam"], 0), 1 + cos(s["theta"], 0)
    C, D = (s["d"][0] + cos(s["c"], 0))/Theta, cos(s["b"], 0.5)/Theta
    delta = 2*np.sin(kh/2)
    m11, m22 = -C, delta*sin(s["beta"], 0.5)/Lam
    m12m21 = D*delta*sin(s["gamma"], 0)/Lam       # S cancels in the product
    mean, half = (m11 + m22)/2, np.sqrt(((m11 - m22)/2)**2 + m12m21)
    return mean - half, mean + half


kh = np.r_[1e-6, np.linspace(0, np.pi, 20001)[1:]]
rows = {"explicit": [], "compact": []}
for name, s in SCHEMES.items():
    primary, secondary = rates(name, kh)
    i = secondary.argmax()
    family = "explicit" if name.startswith("MMEX") else "compact"
    rows[family].append([s["order"], secondary[i], kh[i]/np.pi, primary.max(),
                         RK4_REAL_LIMIT/secondary[i]])
    print(f"{name:8s} largest secondary rate {secondary[i]:.5f} at kh = "
          f"{kh[i]/np.pi:.4f} pi, largest primary {primary.max():.5f}, "
          f"RK4 limit nu dt/h^2 = {RK4_REAL_LIMIT/secondary[i]:.4f}")
    np.savetxt(HERE/f"rate_vs_kh_{name}.dat",
               np.c_[kh, primary, secondary][::50]/[np.pi, 1, 1], fmt="%.8e",
               header="kh_over_pi primary secondary", comments="")
for family, data in rows.items():
    np.savetxt(HERE/f"maxrate_{family}.dat", data, fmt="%d %.6f %.6f %.6f %.5f",
               header="order secondary_max at_kh_over_pi primary_max rk4_limit",
               comments="")
    print("wrote", HERE/f"maxrate_{family}.dat")
