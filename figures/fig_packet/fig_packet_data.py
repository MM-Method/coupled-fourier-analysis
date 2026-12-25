"""Data for fig_packet: a wave packet separates the two modes in convection.

Run this file (Spyder: F5), then compile fig_packet.tex in this folder.
Needs only numpy. MMEX4, h = a = 1. The packet is that of
local_wave_package_experiment.py, a wave under a Gaussian, with exact cell
averages from 16-point Gauss quadrature. Here kh = pi/2 and the standard
deviation is 10h, and the wave is complex, so that its magnitude is the
envelope. Writes
  group_velocity.dat  kh_over_pi v_p v_s, the group velocities over a
  envelope_00.dat, envelope_40.dat   simulation at at/h = 0 and 40
        columns: x_PV PV x_CV CV, magnitudes over their initial maxima
  peaks.dat   predicted secondary packet at at/h = 40: x PV CV
  speed.dat   local speed of CV at the centre of the main packet
        columns: at wave packet upper lower; wave is the two-mode solution
        of a single wave, packet the simulation, upper and lower the
        predicted range Tp +- (1 - Tp) exp(-(v_p - v_s)^2 t^2/(2 sigma^2))
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent      # data files go next to this script
KH = np.pi/2                                # wavenumber of the packet
SIGMA = 10                                  # its standard deviation over h
N = 400                                     # periodic cells
END, DT = 40, 0.02                          # last time and time step, at/h


def transfer(kh):
    """Delta, Tp and Ts of MMEX4 (beta = 2, gamma = 1/2)."""
    b2 = -np.sin(kh)/kh
    b1 = 4*np.sin(kh/2)*(np.sin(kh/2)/(kh/2))/kh
    delta = np.sqrt(b2**2 + 4*b1)
    return delta, (b2 + delta)/2, (b2 - delta)/2


def group_velocity(kh, mode, e=1e-4):
    """d(kh T)/d(kh); mode 1 is the primary, mode 2 the secondary one."""
    return ((kh + e)*transfer(kh + e)[mode]
            - (kh - e)*transfer(kh - e)[mode])/(2*e)


def save(name, header, columns):
    np.savetxt(HERE/name, np.column_stack(columns), fmt="%.10e",
               header=header, comments="")
    print("wrote", HERE/name)


def rhs(u):
    p, q = u                                # q[j] is the cell from j to j+1
    G = 2*(q - np.roll(q, 1)) - (np.roll(p, -1) - np.roll(p, 1))/2
    return np.array([-G, -(np.roll(p, -1) - p)])


# ---- group velocities ------------------------------------------------------
r = np.linspace(0.005, 1.995, 399)
save("group_velocity.dat", "kh_over_pi v_p v_s",
     [r, group_velocity(r*np.pi, 1), group_velocity(r*np.pi, 2)])
delta, Tp, Ts = transfer(KH)
vp, vs = group_velocity(KH, 1), group_velocity(KH, 2)
Cp, Cs = (1 - Ts)/delta, (Tp - 1)/delta
print(f"v_p = {vp:.4f}, v_s = {vs:.4f}, Tp = {Tp:.6f}")
print(f"initial coefficients: PV {Cs*Ts:.5f}, CV {Cs:.5f}")

# ---- simulation of the packet, classical Runge-Kutta ------------------------
x = np.arange(N) - N//2
nodes, weights = np.polynomial.legendre.leggauss(16)


def packet(y):
    return np.exp(-y**2/(2*SIGMA**2) + 1j*KH*y)


u = np.array([packet(x), sum(w/2*packet(x + 0.5 + s/2)
                             for s, w in zip(nodes, weights))])
top = abs(u).max(1)
m = 2*np.pi*np.fft.fftfreq(N)               # wavenumbers -pi..pi
m = np.where(m < KH - np.pi, m + 2*np.pi, m)     # those around the packet
S = np.sinc(m/2/np.pi)


def ratio(u, xc):
    """z1/z2 of the packet at the point xc, by its Fourier series."""
    p, q = np.fft.fft(u)
    wave = np.exp(1j*m*(xc - x[0]))
    return (p*wave).sum()/(q*np.exp(-0.5j*m)/S*wave).sum()


def envelope(name, u):
    p, q = abs(u)/top[:, None]
    save(name, "x_PV PV x_CV CV", [x, p, x + 0.5, q])
    left = x < (vp + vs)/2*END              # between the two packets
    print(f"  largest value on the left: PV {p[left].max():.5f} at "
          f"{x[left][p[left].argmax()]}, CV {q[left].max():.5f}; right: "
          f"PV {p[~left].max():.4f}, CV {q[~left].max():.4f}")


envelope("envelope_00.dat", u)
at, speed = [0], [ratio(u, 0).real]
for n in range(1, round(END/DT) + 1):
    k1 = rhs(u)
    k2 = rhs(u + DT/2*k1)
    k3 = rhs(u + DT/2*k2)
    k4 = rhs(u + DT*k3)
    u = u + DT/6*(k1 + 2*k2 + 2*k3 + k4)
    if n % 4 == 0:
        at.append(n*DT)
        speed.append(ratio(u, vp*n*DT).real)
envelope("envelope_40.dat", u)
save("peaks.dat", "x PV CV", [[vs*END], [abs(Cs*Ts)], [abs(Cs)]])

at, speed = np.array(at), np.array(speed)
beat = np.exp(1j*KH*delta*at)
wave = ((Cp*Tp + Cs*Ts*beat)/(Cp + Cs*beat)).real
fade = (1 - Tp)*np.exp(-((vp - vs)*at/SIGMA)**2/2)
save("speed.dat", "at wave packet upper lower",
     [at, wave, speed, Tp + fade, Tp - fade])
print("formula - simulation, largest:",
      abs(Tp + fade*beat.real - speed).max())
for t in (5, 10, 15, 20):
    print(f"at/h >= {t}: |c2/a - Tp| <= {abs(speed - Tp)[at >= t].max():.2e}")
print(f"single wave: {wave.min():.4f} to {wave.max():.4f}")
