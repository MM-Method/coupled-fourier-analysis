"""Data for fig_example: pure diffusion with classical Runge-Kutta.

Run this file (Spyder: F5), then compile fig_example.tex in this folder.
Needs only numpy. h = nu = 1. Writes
  history_theory.dat  two-mode solution of MMEX4 at kh = 10 pi/9
  history_<step>.dat  simulation with nu dt/h^2 = 0.02 and 0.10
        columns: tau z_PV z_CV, the signed amplitudes over their initial value
  points.dat, curves.dat  the grid values and the waves k and k' at tau = 10
  pulse_<scheme>.dat  spectrum of a narrow pulse for 0 < kh < 2 pi
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent      # data files go next to this script

# Table 1 of the paper: beta, gamma, d, b, c
SCHEMES = {
    "MMEX4": dict(beta=[2], gamma=[1/2], d=-12, b=[15/2], c=[-3/2]),
    "MMEX8": dict(beta=[5/2, 7/54], gamma=[8/9, 1/36], d=-15,
                  b=[1439/144, 31/144], c=[-8/3, -1/24]),
}


def save(name, header, columns):
    np.savetxt(HERE/name, np.column_stack(columns), fmt="%.10e",
               header=header, comments="")
    print("wrote", HERE/name)


def rhs(scheme, u):
    """Right-hand side for pure diffusion; q[j] is the cell from j to j+1."""
    s = SCHEMES[scheme]
    p, q = u
    G = (sum(g*(np.roll(q, -r) - np.roll(q, r + 1))
             for r, g in enumerate(s["beta"]))
         - sum(g*(np.roll(p, -r - 1) - np.roll(p, r + 1))
               for r, g in enumerate(s["gamma"])))
    H = (s["d"]*p + sum(g*(np.roll(q, -r) + np.roll(q, r + 1))
                        for r, g in enumerate(s["b"]))
         + sum(g*(np.roll(p, -r - 1) + np.roll(p, r + 1))
               for r, g in enumerate(s["c"])))
    return np.array([H, np.roll(G, -1) - G])


def step(scheme, u, dt):
    k1 = rhs(scheme, u)
    k2 = rhs(scheme, u + dt/2*k1)
    k3 = rhs(scheme, u + dt/2*k2)
    k4 = rhs(scheme, u + dt*k3)
    return u + dt/6*(k1 + 2*k2 + 2*k3 + k4)


# ---- one wave beyond kh = pi, MMEX4 on 36 cells, 20 wavelengths ----------
N, KH = 36, 10*np.pi/9
S = np.sin(KH/2)/(KH/2)
C, D = -12 - 3*np.cos(KH), 15*np.cos(KH/2)
delta, A, B = 2*np.sin(KH/2), -np.sin(KH), 4*np.sin(KH/2)   # without i
M = np.array([[-C, -D*S], [delta*A/S, delta*B]])/KH**2
rho, V = (a.real for a in np.linalg.eig(M))  # real for diffusion
part = V*np.linalg.solve(V, [1, 1])         # row: moment, column: mode
print("rates", rho, "parts", part)


# the same with the Runge-Kutta factors R(-rho nu k^2 dt) of the two modes
a1 = part[0, np.argmin(rho)]                # initial coefficient of the slower mode in PV
for dt in (0.02, 0.10, 0.16):
    y = -np.sort(rho)*KH**2*dt
    slow, fast = 1 + y + y**2/2 + y**3/6 + y**4/24
    n = np.log((1 - a1)/-a1)/np.log(slow/fast)
    print(f"dt {dt}: predicted sign change at tau = {n*KH**2*dt:.3f}")


def theory(tau):
    return part @ np.exp(-np.outer(rho, tau))


tau = np.linspace(0, 14, 1401)
save("history_theory.dat", "tau z_PV z_CV", [tau, *theory(tau)])

x = np.arange(N)
start = np.array([np.sin(KH*x), (np.cos(KH*x) - np.cos(KH*(x + 1)))/KH])
for dt in (0.02, 0.10):
    u, z = start.copy(), [np.ones(2)]
    steps = int(round(14/KH**2/dt))
    for _ in range(steps):
        u = step("MMEX4", u, dt)
        z.append((u*start).sum(1)/(start**2).sum(1))
    z = np.array(z)
    t = KH**2*dt*np.arange(steps + 1)
    every = 2 if dt < 0.1 else 1
    save(f"history_{dt:.2f}.dat", "tau z_PV z_CV", [t[::every], *z[::every].T])
    i = np.argmax(z[:, 0] < 0)              # first step with reversed PV
    zero = t[i-1] + (t[i] - t[i-1])*z[i-1, 0]/(z[i-1, 0] - z[i, 0])
    print(f"dt {dt}: PV changes sign between tau = {t[i-1]:.2f} and "
          f"{t[i]:.2f} (linear interpolation {zero:.3f}); largest distance "
          f"from the theory {abs(z.T - theory(t)).max():.2e}")

# the field at tau = 10, from an RK4 run that ends exactly there
steps = 100
u = start.copy()
for _ in range(steps):
    u = step("MMEX4", u, 10/KH**2/steps)
z1, z2 = (u*start).sum(1)/(start**2).sum(1)
k, k2 = KH, 2*np.pi - KH                    # the wave and its partner
xi, xi2 = (k*z1 + k2*z2)/(k + k2), k2*(z1 - z2)/(k + k2)
print(f"tau = 10: z = {z1:.4e} {z2:.4e}, wave {xi:.4e}, partner {xi2:.4e}, "
      f"exact {np.exp(-10):.4e}")
save("points.dat", "x PV", [x[:19], u[0, :19]*1e4])
fine = np.linspace(0, 18, 1801)
wave, partner = xi*np.sin(k*fine), -xi2*np.sin(k2*fine)
save("curves.dat", "x sum partner exact",
     [fine, (wave + partner)*1e4, partner*1e4, np.exp(-10)*np.sin(k*fine)*1e4])

# ---- a narrow pulse: all waves at once ------------------------------------
# phi = exp(-x^2/(2 s^2)); its moments are built from waves with |kh| < 2 pi
N, s, T, dt = 200, 0.5, 0.2, 0.01
x = np.arange(N) - N//2
m = np.arange(-N + 1, N)
kh = 2*np.pi*m/N
amp = np.exp(-(kh*s)**2/2)
Skh = np.sinc(m/N)                          # sin(kh/2)/(kh/2)
E = np.exp(1j*np.outer(x, kh))
u0 = np.array([(E @ amp).real, (E*np.exp(1j*kh/2) @ (amp*Skh)).real])
print("part of the pulse beyond 2 pi:", np.exp(-(2*np.pi*s)**2/2))


def spectrum(u):
    """Split PV and CV into the waves 0 < kh < 2 pi (two waves per bin)."""
    m = np.arange(1, N)                     # wave k = 2 pi m/N, partner N-m
    k, k2 = 2*np.pi*m/N, 2*np.pi*(N - m)/N
    ph = u[0] @ np.exp(-1j*np.outer(x, k))/N
    qh = u[1] @ np.exp(-1j*np.outer(x + 0.5, k))/N
    S1, S2 = np.sin(k/2)/(k/2), np.sin(k2/2)/(k2/2)
    # p = f(k) + f(-k'), q = S(k) f(k) - S(k') f(-k')
    return k, ((qh + S2*ph)/(S1 + S2)).real


for scheme in SCHEMES:
    u = u0.copy()
    for _ in range(int(round(T/dt))):
        u = step(scheme, u, dt)
    k, f0 = spectrum(u0)
    k, f = spectrum(u)
    exact0 = np.exp(-(k*s)**2/2)
    exact = exact0*np.exp(-k**2*T)
    ratio = f/exact
    for q in (0.5, 0.9, 1.0, 1.1, 1.25, 1.5):
        i = np.argmin(abs(k/np.pi - q))
        print(scheme, f"kh/pi {k[i]/np.pi:.2f} numerical {f[i]:.3e} exact {exact[i]:.3e}")
    print(scheme, "error of the split at t = 0:", abs(f0 - exact0).max(),
          " peak of the pulse", u[0].max(), "exact", (amp*np.exp(-kh**2*T)).sum())
    save(f"pulse_{scheme}.dat", "kh_over_pi initial numerical exact",
         [k/np.pi, f0, np.abs(f), exact])
