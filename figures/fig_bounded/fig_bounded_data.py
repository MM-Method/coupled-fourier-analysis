"""Data for fig_bounded: the amplitudes are bounded, the CV ratio is not.

Run this file (Spyder: F5), then compile fig_bounded.tex in this folder.
Needs only numpy. Pure convection, exact initial data with PV amplitude one, so
the CV amplitude starts at S = sin(kh/2)/(kh/2). It writes
  peak_<scheme>.dat   kh_over_pi ratio_CV actual_CV bound S PV_min
                      ratio_CV  = largest CV amplitude in time over its initial value
                      actual_CV = largest CV amplitude in time
                      bound     = sqrt(S^2 + 1/w) from the conserved norm
                      PV_min    = smallest PV amplitude (the largest is one)
  history.dat         x PV CV                    MMEX4, kh = 1.9 pi, x = a t/h
  history_sim.dat     x PV CV                    the same from the stencils with RK4
All seven schemes of Table 1 are written; choose the ones to plot in the .tex file.
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent      # data files go next to this script

# Table 1 of the paper: lambda, beta, gamma
SCHEMES = {
    "MMEX4": (0, [2], [1/2]),
    "MMEX6": (0, [9/4, 1/36], [2/3]),
    "MMEX8": (0, [5/2, 7/54], [8/9, 1/36]),
    "MMEX10": (0, [47/18, 7/36, 1/900], [1, 1/20]),
    "MMCOM6": (-1/8, [3], [9/8]),
    "MMCOM8": (-1/6, [13/4, -1/108], [23/18]),
    "MMCOM10": (-2/9, [7/2, -1/18], [38/27, -1/108]),
}

#======================== SELECTION: EDIT HERE ========================
WAVES, CELLS = 19, 20                       # panel (c): kh = 2 pi*WAVES/CELLS
END, DT = 15, 0.05                          # last at/h and time step a dt/h
#======================================================================


def convection(scheme, kh):
    """T_p, T_s, initial coefficients in PV and CV, S and weight w of the norm."""
    lam, beta, gamma = SCHEMES[scheme]
    Lam = 1 + 2*lam*np.cos(kh)
    S = np.sin(kh/2)/(kh/2)
    w = sum(b*np.sin((r + 0.5)*kh) for r, b in enumerate(beta))/np.sin(kh/2)/Lam
    B2 = -2*sum(g*np.sin((r + 1)*kh) for r, g in enumerate(gamma))/Lam/kh
    B1 = w*S**2
    delta = np.sqrt(B2**2 + 4*B1)
    Tp, Ts = (B2 + delta)/2, (B2 - delta)/2
    alpha_cv = (Tp - 1)/delta
    return Tp, Ts, alpha_cv*Ts, alpha_cv, S, w


def simulate(kh, steps):
    """MMEX4 stencils with RK4, h = a = 1: amplitudes of PV and CV."""
    x = np.arange(CELLS)
    p = np.exp(1j*kh*x)
    q = np.sin(kh/2)/(kh/2)*np.exp(1j*kh*(x + 0.5))     # q[j] is CV j+1/2

    def rhs(p, q):
        grad = 2*(q - np.roll(q, 1)) - (np.roll(p, -1) - np.roll(p, 1))/2
        return -grad, -(np.roll(p, -1) - p)

    out = [(abs(p).mean(), abs(q).mean())]
    for _ in range(steps):
        k1 = rhs(p, q)
        k2 = rhs(p + DT/2*k1[0], q + DT/2*k1[1])
        k3 = rhs(p + DT/2*k2[0], q + DT/2*k2[1])
        k4 = rhs(p + DT*k3[0], q + DT*k3[1])
        p = p + DT/6*(k1[0] + 2*k2[0] + 2*k3[0] + k4[0])
        q = q + DT/6*(k1[1] + 2*k2[1] + 2*k3[1] + k4[1])
        out.append((abs(p).mean(), abs(q).mean()))
    return np.array(out)


def save(name, header, columns):
    np.savetxt(HERE/name, np.column_stack(columns), header=header,
               comments="", fmt="%.8g")


# (a), (b) largest amplitudes in time against kh
kh = np.concatenate((np.linspace(0.005, 1.95, 390), np.linspace(1.9505, 1.998, 96)))*np.pi
for scheme in SCHEMES:
    Tp, Ts, a_pv, a_cv, S, w = convection(scheme, kh)
    ratio = 1 - 2*a_cv
    save(f"peak_{scheme}.dat", "kh_over_pi ratio_CV actual_CV bound S PV_min",
         (kh/np.pi, ratio, S*ratio, np.sqrt(S**2 + 1/w), S, 1 - 2*a_pv))
    print(f"{scheme}: largest actual CV {(S*ratio).max():.4f}, "
          f"at kh = {kh[-1]/np.pi:.3f} pi {S[-1]*ratio[-1]:.4f}, ratio {ratio[-1]:.0f}")

# (c) history of one wave
k = 2*np.pi*WAVES/CELLS
Tp, Ts, a_pv, a_cv, S, w = convection("MMEX4", k)


def history(x):
    beat = np.exp(1j*k*(Tp - Ts)*x)
    return abs((1 - a_pv) + a_pv*beat), S*abs((1 - a_cv) + a_cv*beat)


x = np.linspace(0, END, 601)
save("history.dat", "x PV CV", (x, *history(x)))
sim = simulate(k, round(END/DT))
xs = DT*np.arange(len(sim))
gap = max(abs(a - b).max() for a, b in zip(history(xs), sim.T))
save("history_sim.dat", "x PV CV", (xs[::10], *sim[::10].T))
print(f"kh = {k/np.pi:.2f} pi: S = {S:.4f}, largest CV {S*(1 - 2*a_cv):.4f} "
      f"= {1 - 2*a_cv:.2f} S, smallest PV {1 - 2*a_pv:.4f}, "
      f"difference to simulation {gap:.1e}")
