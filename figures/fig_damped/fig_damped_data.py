"""Data for fig_damped: amplitude and speed when diffusion is present.

Run this file (Spyder: F5), then compile fig_damped.tex in this folder.
Needs only numpy. MMEX4 at kh = pi/2 and a h/nu = 20 (Gamma in the paper), with nu = h = 1.
Writes theory.dat (two-mode solution) and simulation.dat (stencils with
classical Runge-Kutta on 40 cells), with the columns
  time  amp_PV amp_CV  local_PV local_CV
amp:   amplitude over its initial value and over the decay of the primary mode
local: phase speed at this instant, c/a
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent      # data files go next to this script
KH, P, END = 0.5*np.pi, 20, 0.6

# symbols of MMEX4 and the matrix L of the paper
A, B = -1j*np.sin(KH), 4j*np.sin(KH/2)
C, D, delta = -12 - 3*np.cos(KH), 15*np.cos(KH/2), 2j*np.sin(KH/2)
S = np.sin(KH/2)/(KH/2)
L = np.array([[-P*A + C, (-P*B + D)*S],     # acts on the normalized moments
              [(-P*delta + delta*A)/S, delta*B]])
mu, V = np.linalg.eig(L)
primary = np.argmin(abs(mu - (-1j*KH*P - KH**2)))    # nearest the exact value
print("eigenvalues, primary first:", mu[primary], mu[1 - primary])
print("primary speed c/a:", -mu[primary].imag/(KH*P))


def history(t, z):
    decay = np.exp(-mu[primary].real*t)
    local = -((L @ z)/z).imag/(KH*P)
    return np.column_stack([t, *(abs(z)*decay), *local])


def two_mode(t):
    return (V*np.linalg.solve(V, [1, 1])) @ np.exp(np.outer(mu, t))


def save(name, table):
    np.savetxt(HERE/name, table, fmt="%.10e", comments="",
               header="time amp_PV amp_CV local_PV local_CV")
    print("wrote", HERE/name)


t = np.linspace(0, END, 1201)
save("theory.dat", history(t, two_mode(t)))

N, steps = 40, 1200
dt = END/steps
x = np.arange(N)
u = np.array([np.sin(KH*x), (np.cos(KH*x) - np.cos(KH*(x + 1)))/KH])


def rhs(u):
    p, q = u                                # q[j] is the cell from j to j+1
    G = 2*(q - np.roll(q, 1)) - (np.roll(p, -1) - np.roll(p, 1))/2
    H = -12*p + 7.5*(q + np.roll(q, 1)) - 1.5*(np.roll(p, -1) + np.roll(p, 1))
    F = P*p - G
    return np.array([-P*G + H, F - np.roll(F, -1)])


wave = np.exp(-1j*KH*x)
start = u @ wave
z = [start/start]
for _ in range(steps):
    k1 = rhs(u)
    k2 = rhs(u + dt/2*k1)
    k3 = rhs(u + dt/2*k2)
    k4 = rhs(u + dt*k3)
    u = u + dt/6*(k1 + 2*k2 + 2*k3 + k4)
    z.append((u @ wave)/start)
t = dt*np.arange(steps + 1)
sim = history(t, np.array(z).T)
save("simulation.dat", sim[::60])
print("largest difference:", abs(sim - history(t, two_mode(t))).max())
