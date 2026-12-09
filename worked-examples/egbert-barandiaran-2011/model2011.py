"""Reimplementation of the metabolism of Egbert & Barandiaran (ECAL 2011),
extended with a cost of movement.

From the paper: reaction 2A + F <-> 3A, kf = 1.0, kb = 0.45, decay kd = 1.0,
    dA/dt = -kb*A^3/6 + kf*F*A^2/2 - kd*A
run-and-tumble rule (tumble when A decreased since the previous iteration; a tumble
blocks tumbling for 5 iterations), and a 'perfect gradient climber'.

NOT given in the paper, chosen here (see README): the shape of the F field, the
speed k, the time step, the initial conditions, and everything about the cost.
"""
import numpy as np

KF, KB, KD = 1.0, 0.45, 1.0
F_PEAK, SIGMA = 1.4, 1.0          # our choice: F(d) = F_PEAK * exp(-d^2 / (2 SIGMA^2))
F_BIF = 2.0 * np.sqrt(4.0 * (KB / 6.0) * KD) / KF  # bifurcation value of F (about 1.095)


def f(A, F):
    return -KB * A**3 / 6.0 + KF * F * A**2 / 2.0 - KD * A


def fixed_points(F):
    """Non-zero fixed points (unstable A_u, stable A_s), or None below the bifurcation."""
    disc = (KF * F / 2.0) ** 2 - 4.0 * (KB / 6.0) * KD
    if disc < 0:
        return None
    r = np.sqrt(disc)
    return ((KF * F / 2.0 - r) / (2 * KB / 6.0), (KF * F / 2.0 + r) / (2 * KB / 6.0))


def F_field(d):
    return F_PEAK * np.exp(-d**2 / (2.0 * SIGMA**2))


def A_u_at(d):
    fp = fixed_points(F_field(d))
    return np.inf if fp is None else fp[0]


def climber_survives(A0, d0, k, c, dt=1e-3, tmax=200.0):
    """Perfect gradient climber: moves straight to the peak at speed k, paying c per unit
    distance from A (dA/dt = f - c*k while moving). It stops as soon as stopping is safe
    (A above the unstable fixed point at the local F). Dies if A <= 0 or if it reaches the
    peak below the boundary. Returns True/False."""
    A, d, t = A0, d0, 0.0
    while t < tmax:
        if A > A_u_at(d):
            return True
        if A <= 0.0:
            return False
        if d <= 0.0:
            return False  # at the peak, not moving, below the boundary: decays to 0
        A += dt * (f(A, F_field(d)) - c * k)
        d = max(d - k * dt, 0.0)
        t += dt
    return False


def kernel_threshold(d0, k, c, Amax=30.0, tol=1e-3):
    """Smallest initial A from which the climber survives, by bisection (survival is
    monotone in A0). Returns np.inf if even Amax fails."""
    if not climber_survives(Amax, d0, k, c):
        return np.inf
    lo, hi = 0.0, Amax
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if climber_survives(mid, d0, k, c):
            hi = mid
        else:
            lo = mid
    return hi


def run_and_tumble(A0, d0, k, c, rng, dt=0.05, T=400.0, stop_when_safe=False, eps=1e-3):
    """The paper's run-and-tumble agent in 2D. It always runs (so always pays c*k) unless
    stop_when_safe is set, in which case it stands still while A is not decreasing.
    Returns True if alive at the end (A above eps and above the local boundary or rising)."""
    x, y = d0, 0.0
    alpha = rng.uniform(0, 2 * np.pi)
    A, Aprev, block = A0, A0, 0
    n = int(T / dt)
    for _ in range(n):
        d = np.hypot(x, y)
        dec = A < Aprev
        Aprev = A
        moving = True
        if stop_when_safe and not dec:
            moving = False
        if moving:
            if dec and block == 0:
                alpha = rng.uniform(0, 2 * np.pi)
                block = 5
            elif block > 0:
                block -= 1
            x += k * np.cos(alpha) * dt
            y += k * np.sin(alpha) * dt
        A += dt * (f(A, F_field(d)) - (c * k if moving else 0.0))
        if A <= eps:
            return False
    return A > 1.0
