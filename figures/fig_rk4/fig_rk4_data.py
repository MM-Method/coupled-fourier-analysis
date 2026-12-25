"""Data for fig_rk4: the two modes under four-stage Runge-Kutta (RK4).

Run this file (Spyder: F5), then compile fig_rk4.tex in this folder.
Needs only numpy. It writes
  factor_<scheme>.dat   kh_over_pi g_p g_s       pure convection, Courant number CO
  below_pi.dat          x PV CV                  MMEX4, kh = 3 pi/4, amplitude divided
                                                 by that of the primary mode, x = a t/h
  above_pi.dat          x PV CV PV_prim PV_sec   MMEX4, kh = 5 pi/4, amplitudes
  *_sim.dat             x PV CV                  the same from the stencils with RK4
  diffusion.dat         r g_p g_s e_p e_s        MMEX4, kh = pi/2, r = nu dt/h^2, factors
                                                 of RK4 and of exact time integration
g_p and g_s are the magnitudes of the factors of the two modes per time step.
The largest difference between formula and simulation is printed.
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent      # data files go next to this script
CO = 0.5                                    # Courant number a dt/h in convection

# Table 1 of the paper: lambda, beta, gamma; theta, d, b, c
SCHEMES = {
    "MMEX4": (0, [2], [1/2], 0, -12, [15/2], [-3/2]),
    "MMEX8": (0, [5/2, 7/54], [8/9, 1/36],
              0, -15, [1439/144, 31/144], [-8/3, -1/24]),
    "MMCOM6": (-1/8, [3], [9/8], -1/32, -15, [315/32], [-75/32]),
}


def rk4(z):
    """Stability polynomial of classical four-stage Runge-Kutta."""
    return 1 + z + z**2/2 + z**3/6 + z**4/24


def symbols(scheme, kh):
    """A/i, B/i, C and D of the paper, divided by the implicit symbols."""
    lam, beta, gamma, theta, d, b, c = SCHEMES[scheme]
    Lam, The = 1 + 2*lam*np.cos(kh), 1 + 2*theta*np.cos(kh)
    A = -2*sum(g*np.sin((r + 1)*kh) for r, g in enumerate(gamma))/Lam
    B = 2*sum(g*np.sin((r + 0.5)*kh) for r, g in enumerate(beta))/Lam
    C = (d + 2*sum(g*np.cos((r + 1)*kh) for r, g in enumerate(c)))/The
    D = 2*sum(g*np.cos((r + 0.5)*kh) for r, g in enumerate(b))/The
    return A, B, C, D


def convection(scheme, kh):
    """T_p, T_s and the initial coefficients of the secondary mode in PV and CV."""
    A, B, _, _ = symbols(scheme, kh)
    B2, B1 = A/kh, B*np.sin(kh/2)/(kh/2)/kh
    delta = np.sqrt(B2**2 + 4*B1)
    Tp, Ts = (B2 + delta)/2, (B2 - delta)/2
    share_cv = -(1 - B1 - B2)/((1 - Ts)*delta)
    return Tp, Ts, share_cv*Ts, share_cv


def diffusion(scheme, kh):
    """Decay rates of the primary and secondary mode in nu/h^2, 0 < kh < pi."""
    A, B, C, D = symbols(scheme, kh)
    M = np.array([[C, D], [-2*np.sin(kh/2)*A, -2*np.sin(kh/2)*B]])
    return np.sort(-np.linalg.eigvals(M).real)


def simulate(kh, cells, steps):
    """MMEX4 stencils with RK4, pure convection, h = a = 1: complex PV, CV."""
    x = np.arange(cells)
    p = np.exp(1j*kh*x)
    q = np.sin(kh/2)/(kh/2)*np.exp(1j*kh*(x + 0.5))     # q[j] is CV j+1/2
    p0, q0 = p.copy(), q.copy()

    def rhs(p, q):
        grad = 2*(q - np.roll(q, 1)) - (np.roll(p, -1) - np.roll(p, 1))/2
        return -grad, -(np.roll(p, -1) - p)

    out = [(1, 1)]
    for _ in range(steps):
        k1 = rhs(p, q)
        k2 = rhs(p + CO/2*k1[0], q + CO/2*k1[1])
        k3 = rhs(p + CO/2*k2[0], q + CO/2*k2[1])
        k4 = rhs(p + CO*k3[0], q + CO*k3[1])
        p = p + CO/6*(k1[0] + 2*k2[0] + 2*k3[0] + k4[0])
        q = q + CO/6*(k1[1] + 2*k2[1] + 2*k3[1] + k4[1])
        out.append((np.mean(p/p0), np.mean(q/q0)))
    return np.array(out)


def save(name, header, columns):
    np.savetxt(HERE/name, np.column_stack(columns), header=header,
               comments="", fmt="%.8g")


# (a) factors of the two modes against kh
kh = np.linspace(0.002, 1.998, 999)*np.pi
for s in SCHEMES:
    Tp, Ts, _, _ = convection(s, kh)
    save(f"factor_{s}.dat", "kh_over_pi g_p g_s",
         (kh/np.pi, abs(rk4(-1j*kh*Tp*CO)), abs(rk4(-1j*kh*Ts*CO))))

# (b), (c) one wave below and one above kh = pi
for name, m, x_end in (("below_pi", 0.75, 30), ("above_pi", 1.25, 60)):
    k = m*np.pi
    Tp, Ts, a_pv, a_cv = convection("MMEX4", k)
    gp, gs = rk4(-1j*k*Tp*CO), rk4(-1j*k*Ts*CO)
    x = np.linspace(0, x_end, 3001)
    steps = round(x_end/CO)
    sim = simulate(k, 40, steps)
    n = np.arange(steps + 1)
    err = max(abs((1 - a)*gp**n + a*gs**n - sim[:, i]).max()
              for i, a in enumerate((a_pv, a_cv)))
    print(f"{name}: |g_p| = {abs(gp):.4f}, |g_s| = {abs(gs):.4f}, "
          f"largest difference {err:.1e}")
    n = x/CO
    pv = abs((1 - a_pv)*gp**n + a_pv*gs**n)
    cv = abs((1 - a_cv)*gp**n + a_cv*gs**n)
    xs = CO*np.arange(steps + 1)
    if name == "below_pi":
        prim = np.outer(abs(gp)**n, (1 - a_pv, 1 - a_cv))
        prims = np.outer(abs(gp)**(xs/CO), (1 - a_pv, 1 - a_cv))
        save("below_pi.dat", "x PV CV", (x, pv/prim[:, 0], cv/prim[:, 1]))
        save("below_pi_sim.dat", "x PV CV", (xs, *(abs(sim)/prims).T))
        print(f"  exact time integration: PV within 1 +- {a_pv/(1 - a_pv):.4f}, "
              f"CV within 1 +- {-a_cv/(1 - a_cv):.4f}")
    else:
        save("above_pi.dat", "x PV CV PV_prim PV_sec",
             (x, pv, cv, (1 - a_pv)*abs(gp)**n, a_pv*abs(gs)**n))
        save("above_pi_sim.dat", "x PV CV", (xs, *abs(sim).T))
        for label, a in (("PV", a_pv), ("CV", a_cv)):
            cross = CO*np.log((1 - a)/abs(a))/np.log(abs(gs)/abs(gp))
            print(f"  {label}: modes equal at at/h = {cross:.1f}")

# (d) diffusion, factors against the time step
r = np.linspace(0, 0.19, 381)
rate_p, rate_s = diffusion("MMEX4", np.pi/2)
save("diffusion.dat", "r g_p g_s e_p e_s",
     (r, rk4(-r*rate_p), rk4(-r*rate_s), np.exp(-r*rate_p), np.exp(-r*rate_s)))
