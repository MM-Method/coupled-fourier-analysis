"""Data for fig_transition: amplitude and speed of PV and CV in convection.

Run this file (Spyder: F5), then compile fig_transition.tex in this folder.
Needs only numpy. MMEX4 at kh = 0.9 pi, a = 1. Writes
  theory.dat      two-mode solution
  simulation.dat  stencils with classical Runge-Kutta on 40 cells
with the columns
  akt  amp_PV amp_CV  local_PV local_CV  mean_PV mean_CV
amp:   amplitude over its initial value
local: phase speed at this instant, c/a
mean:  distance travelled divided by the time, c/a (the speed that a fit
       with phi(x - c t) returns)
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent      # data files go next to this script
KH = 0.9*np.pi                              # a multiple of 2 pi/40
END = 20                                    # last a k t


def S(kh):
    """Cell-averaging factor of a wave."""
    return np.sin(kh/2)/(kh/2)


# transfer functions of MMEX4, beta = 2 and gamma = 1/2
B2 = -np.sin(KH)/KH
B1 = 4*np.sin(KH/2)*S(KH)/KH
Delta = np.sqrt(B2**2 + 4*B1)
Tp, Ts = (B2 + Delta)/2, (B2 - Delta)/2
Cp, Cs = (1 - Ts)/Delta, (Tp - 1)/Delta


def history(tau, z1, z2):
    """Table columns from the two normalized moments at the times tau = akt."""
    local_cv = (z1/z2).real                 # from dz2/dtau = -i z1
    local_pv = (B2 + B1*z2/z1).real         # from dz1/dtau = -i(B2 z1 + B1 z2)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = [-np.unwrap(np.angle(z))/tau for z in (z1, z2)]
    mean[0][0], mean[1][0] = B1 + B2, 1     # limits at tau = 0
    return np.column_stack([tau, abs(z1), abs(z2), local_pv, local_cv, *mean])


def save(name, table):
    np.savetxt(HERE/name, table, fmt="%.10e", comments="",
               header="akt amp_PV amp_CV local_PV local_CV mean_PV mean_CV")
    print("wrote", HERE/name)


# two-mode solution
tau = np.linspace(0, END, 1201)
z1 = Cp*Tp*np.exp(-1j*Tp*tau) + Cs*Ts*np.exp(-1j*Ts*tau)
z2 = Cp*np.exp(-1j*Tp*tau) + Cs*np.exp(-1j*Ts*tau)
save("theory.dat", history(tau, z1, z2))

# simulation: N periodic cells, h = a = 1
N, steps = 40, 4000
dt = END/KH/steps
x = np.arange(N)
u = np.array([np.sin(KH*x), (np.cos(KH*x) - np.cos(KH*(x + 1)))/KH])


def rhs(u):
    p, q = u                                # q[j] is the cell from j to j+1
    G = 2*(q - np.roll(q, 1)) - (np.roll(p, -1) - np.roll(p, 1))/2
    return np.array([-G, -(np.roll(p, -1) - p)])


def amplitudes(u):
    """Fourier coefficients of PV and CV at KH, each at its own location."""
    wave = np.exp(-1j*KH*x)
    return u @ wave


start = amplitudes(u)
z = [start/start]
for _ in range(steps):
    k1 = rhs(u)
    k2 = rhs(u + dt/2*k1)
    k3 = rhs(u + dt/2*k2)
    k4 = rhs(u + dt*k3)
    u = u + dt/6*(k1 + 2*k2 + 2*k3 + k4)
    z.append(amplitudes(u)/start)
z = np.array(z).T
sim = history(KH*dt*np.arange(steps + 1), *z)
save("simulation.dat", sim[::100])

# largest difference between the simulation and the two-mode solution
tau = sim[:, 0]
z1 = Cp*Tp*np.exp(-1j*Tp*tau) + Cs*Ts*np.exp(-1j*Ts*tau)
z2 = Cp*np.exp(-1j*Tp*tau) + Cs*np.exp(-1j*Ts*tau)
print("largest difference:", abs(sim - history(tau, z1, z2)).max())
print(f"T_D = {B1 + B2:.6f}, T_p = {Tp:.6f}, first crossing a k t = "
      f"{np.pi/Delta:.4f}, beat period = {2*np.pi/Delta:.4f}")
