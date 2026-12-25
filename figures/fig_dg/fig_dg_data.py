"""Data for fig_dg: amplitude at each node of a nodal DG scheme.

u_t + a u_x = 0 with h = a = 1, Gauss-Lobatto nodes, exact integrals and
nodal values initialized to exp(i k x). The solution is summed over all
modes, so there is no time-stepping error.

Run this file (Spyder: F5), then compile fig_dg.tex in this folder.
Needs only numpy. Writes dg_central.dat and dg_upwind.dat, and prints the
values of Table B.1.
"""
from pathlib import Path

import numpy as np
from numpy.polynomial import legendre

HERE = Path(__file__).resolve().parent      # data files go next to this script

#======================== SELECTION: EDIT HERE ========================
p = 3               # degree; there are p + 1 nodes (fig_dg.tex expects 4)
kh_plot = np.pi
periods = 5
#======================================================================


def dg_symbol(p, upwind, kh):
    """Nodes on [0, 1], mass matrix and the matrix of du/dt for one wave."""
    c = np.zeros(p + 1)
    c[p] = 1
    x = np.r_[-1, np.sort(legendre.legroots(legendre.legder(c)).real), 1]
    to_modes = np.linalg.inv(legendre.legvander(x, p))
    xq, wq = legendre.leggauss(p + 2)
    basis = legendre.legvander(xq, p) @ to_modes
    slope = np.column_stack([
        legendre.legval(xq, legendre.legder(np.eye(p + 1)[i])) if i
        else np.zeros_like(xq) for i in range(p + 1)]) @ to_modes
    mass = basis.T @ (wq[:, None]*basis)/2
    left, right = np.eye(p + 1)[0], np.eye(p + 1)[-1]
    # flux = up*(value left of the face) + down*(value right of the face)
    up, down = (1.0, 0.0) if upwind else (0.5, 0.5)
    rhs = (slope.T @ (wq[:, None]*basis)
           - up*np.outer(right, right) + down*np.outer(left, left)
           + up*np.outer(left, right)*np.exp(-1j*kh)
           - down*np.outer(right, left)*np.exp(1j*kh))
    return (x + 1)/2, mass, np.linalg.solve(mass, rhs)


def amplitudes(p, upwind, kh, t):
    """|u| at every node, and root mean square over the cell, in time."""
    x, mass, A = dg_symbol(p, upwind, kh)
    w, V = np.linalg.eig(A)
    weight = np.linalg.solve(V, np.exp(1j*kh*x))
    u = (V*weight) @ np.exp(np.outer(w, t))
    rms = np.sqrt(np.einsum("it,ij,jt->t", u.conj(), mass, u).real)
    return np.abs(u), rms/rms[0]


for upwind, name in ((False, "central"), (True, "upwind")):
    cycles = np.linspace(0, periods, 1501)
    nodes, rms = amplitudes(p, upwind, kh_plot, cycles*2*np.pi/kh_plot)
    np.savetxt(HERE/f"dg_{name}.dat", np.column_stack([cycles, *nodes, rms]),
               fmt="%.10e", comments="", header="periods "
               + " ".join(f"node{i + 1}" for i in range(p + 1)) + " rms")
    print("wrote", HERE/f"dg_{name}.dat")

print("\nTable B.1: ten periods, nodes from left to right")
for kh in (np.pi/2, np.pi):
    for upwind, name in ((False, "central"), (True, "upwind")):
        nodes, _ = amplitudes(p, upwind, kh, np.linspace(0, 20*np.pi/kh, 20001))
        print(f"kh/pi = {kh/np.pi:.1f} {name:8s}max", nodes.max(axis=1).round(3),
              "min", nodes.min(axis=1).round(3))
