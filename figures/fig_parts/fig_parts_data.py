"""Data for fig_parts: primary and secondary part of PV and CV, convection.

Run this file (Spyder: F5), then compile fig_parts.tex in this folder.
Needs only numpy. MMEX4 at kh = 4 pi/3 (1.5 cells per wavelength).
Writes parts.dat with the columns
  akt  PV PV_primary PV_secondary  CV CV_primary CV_secondary  amp_PV amp_CV
The first six are the signal cos(k x - ...) at one grid point (x = 0) for PV
and at one cell centre for CV, over the initial amplitude; amp is |z|.
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent      # data files go next to this script
KH = 4*np.pi/3

# transfer functions of MMEX4, beta = 2 and gamma = 1/2
B2 = -np.sin(KH)/KH
B1 = 4*np.sin(KH/2)*np.sin(KH/2)/(KH/2)/KH
Delta = np.sqrt(B2**2 + 4*B1)
Tp, Ts = (B2 + Delta)/2, (B2 - Delta)/2
Cp, Cs = (1 - Ts)/Delta, (Tp - 1)/Delta
print(f"T_p = {Tp:.6f}, T_s = {Ts:.6f}, beat period akt = {2*np.pi/Delta:.4f}")
print(f"PV parts {Cp*Tp:.4f} {Cs*Ts:.4f}, CV parts {Cp:.4f} {Cs:.4f}")

tau = np.linspace(0, 20, 1001)
primary, secondary = np.exp(-1j*Tp*tau), np.exp(-1j*Ts*tau)
columns = [tau]
for wp, ws in ((Cp*Tp, Cs*Ts), (Cp, Cs)):
    columns += [(wp*primary + ws*secondary).real, (wp*primary).real,
                (ws*secondary).real]
columns += [abs(Cp*Tp*primary + Cs*Ts*secondary), abs(Cp*primary + Cs*secondary)]
np.savetxt(HERE/"parts.dat", np.column_stack(columns), fmt="%.8e", comments="",
           header="akt PV PV_primary PV_secondary CV CV_primary CV_secondary "
                  "amp_PV amp_CV")
print("wrote", HERE/"parts.dat")
