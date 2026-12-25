"""Step limit and transient growth with classical four-stage Runge-Kutta.

Needs only numpy; runs for less than a minute. For the schemes of Table 1:
  limit    nu dt/h^2 = r/d0 of pure diffusion, with d0 = D1(0)/Theta(0), the
           coefficients of Table 1 divided by Theta(0) for compact schemes
  Gamma    up to which cell Peclet number a h/nu the step r/d0 stays stable
  growth   largest value of the norm E^(1/2) in all steps and at all
           wavenumbers, divided by its initial value, for Gamma from 0 to 100,
           for any data (matrix norm) and for exact initial data
The last two are found by sampling and bisection. They are not proofs.
"""
import numpy as np

# Table 1: lambda, beta, gamma, theta, d, b, c
SCHEMES = {
    "MMEX4": (0, [2], [1/2], 0, -12, [15/2], [-3/2]),
    "MMEX6": (0, [9/4, 1/36], [2/3], 0, -27/2, [209/24, 1/24], [-2]),
    "MMEX8": (0, [5/2, 7/54], [8/9, 1/36], 0, -15, [1439/144, 31/144],
              [-8/3, -1/24]),
    "MMEX10": (0, [47/18, 7/36, 1/900], [1, 1/20], 0, -47/3,
               [38083/3600, 1183/3600, 1/900], [-3, -3/40]),
    "MMCOM6": (-1/8, [3], [9/8], -1/32, -15, [315/32], [-75/32]),
    "MMCOM8": (-1/6, [13/4, -1/108], [23/18], -1/20, -159/10,
               [421/40, -1/40], [-51/20]),
    "MMCOM10": (-2/9, [7/2, -1/18], [38/27, -1/108], -1/12, -33/2,
                [1175/108, -5/27], [-89/36, 1/36]),
}
I = np.eye(2)


def matrices(scheme, k):
    """L = Gamma*C + D of Eq. (8) and the weight w, for an array of kh."""
    lam, beta, gamma, theta, d, b, c = SCHEMES[scheme]

    def s(a, f, shift):
        return 2*sum(v*f((r - shift)*k) for r, v in enumerate(a, 1))
    Lam, The = 1 + 2*lam*np.cos(k), 1 + 2*theta*np.cos(k)
    B2, B1 = -1j*s(gamma, np.sin, 0)/Lam, 1j*s(beta, np.sin, 0.5)/Lam
    D2, D1 = (d + s(c, np.cos, 0))/The, s(b, np.cos, 0.5)/The
    delta = 2j*np.sin(k/2)
    C = np.array([[-B2, -B1], [-delta, 0*k]]).transpose(2, 0, 1)
    D = np.array([[D2, D1], [delta*B2, delta*B1]]).transpose(2, 0, 1)
    return C, D, (B1/delta).real


def factor(z):
    return 1 + z*(1 + z/2*(1 + z/3*(1 + z/4)))


def step_matrix(Z):
    return I + Z@(I + Z@(I + Z@(I + Z/4)/3)/2)


def largest_factor(eigenvalues, dt):
    return np.abs(factor(dt*eigenvalues)).max()


def step_limit(eigenvalues):
    """Largest stable nu dt/h^2: coarse search from zero, then bisection."""
    top = 3.5/np.abs(eigenvalues).max()
    dt = np.linspace(0, top, 400)[1:]
    bad = np.argmax([largest_factor(eigenvalues, t) > 1 + 1e-9 for t in dt])
    lo, hi = dt[bad - 1], dt[bad]
    for _ in range(30):
        mid = (lo + hi)/2
        lo, hi = (lo, mid) if largest_factor(eigenvalues, mid) > 1 + 1e-9 else (mid, hi)
    return lo


def growth(scheme, Gamma, dt, k):
    """Largest E^(1/2) over its initial value: any data, exact data."""
    C, D, w = matrices(scheme, k)
    G = step_matrix(dt*(Gamma*C + D))
    root = np.sqrt(w)                       # state (p, sqrt(w) q)
    G[:, 0, 1] /= root
    G[:, 1, 0] *= root
    start = np.array([np.ones_like(k), root*np.sin(k/2)/(k/2)]).T
    start /= np.linalg.norm(start, axis=1)[:, None]
    P, done, any_data, exact = np.array([I]*len(k), complex), 0, 0, 0
    for n in STEPS:
        P, done = P@np.linalg.matrix_power(G, n - done), n
        any_data = max(any_data, np.linalg.norm(P, 2, axis=(1, 2)).max())
        exact = max(exact, np.linalg.norm(
            np.einsum("kij,kj->ki", P, start), axis=1).max())
    return any_data, exact


# real-axis limit r of the method: factor(-r) = 1
lo, hi = 2.5, 3.0
for _ in range(60):
    mid = (lo + hi)/2
    lo, hi = (mid, hi) if factor(-mid) < 1 else (lo, mid)
REAL = lo
print(f"real-axis limit {REAL:.4f}\n")

fine = np.linspace(0, np.pi, 4001)[1:]
print("scheme    d0       limit r/d0   without Theta   stable up to Gamma")
for name, (lam, beta, gamma, theta, d, b, c) in SCHEMES.items():
    d0 = 2*sum(b)/(1 + 2*theta)
    dt = REAL/d0*(1 - 1e-7)
    C, D, w = matrices(name, fine)

    def unstable(Gamma):
        return largest_factor(np.linalg.eigvals(Gamma*C + D), dt) > 1 + 1e-9
    hi = next(g for g in np.arange(0.05, 6, 0.05) if unstable(g))
    lo = hi - 0.05
    for _ in range(12):
        mid = (lo + hi)/2
        lo, hi = (lo, mid) if unstable(mid) else (mid, hi)
    print(f"{name:8s}{d0:8.4f}{REAL/d0:12.5f}{REAL/2/sum(b):15.5f}{hi:17.3f}")

STEPS = np.unique(np.r_[np.arange(1, 31), np.geomspace(30, 1e4, 20).astype(int)])
small = np.geomspace(1e-3, 0.1, 10)
waves = np.r_[small, np.linspace(0.13, 2*np.pi - 0.13, 90), 2*np.pi - small[::-1]]
near = np.pi*np.linspace(0.9, 1.1, 41)
print("\nlargest E^(1/2)/E0^(1/2), any data | exact data, at a fraction of the limit")
print("scheme  " + "".join(f"{f:>16}" for f in (0.1, 0.5, 0.9, 0.99, 1.0))
      + "   near the double eigenvalue")
for name in SCHEMES:
    C, D, w = matrices(name, np.array([np.pi]))
    star = abs(D[0, 0, 0] - D[0, 1, 1])/2/np.sqrt(-D[0, 1, 1])
    C, D, w = matrices(name, fine[::10])
    peclet = np.r_[0, star.real, np.geomspace(0.1, 100, 19)]
    limits = [step_limit(np.linalg.eigvals(g*C + D))
              for g in peclet]
    row = ""
    for f in (0.1, 0.5, 0.9, 0.99, 1.0):
        r = np.array([growth(name, g, f*t, waves) for g, t in zip(peclet, limits)])
        row += f"{r[:, 0].max():9.3f}|{r[:, 1].max():.3f} "
    at_star = max(growth(name, star.real, f*limits[1], near)[0] for f in (0.5, 0.9, 1.0))
    print(f"{name:8s}{row}  {at_star:.3f}")
