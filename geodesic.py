"""Part 1- The Schwarzschild background spacetime and the particle's radial geodesic.

The particle starts from rest at infinity, so its conserved energy is E = 1.
"""
import numpy as np
from scipy.special import wrightomega

def f(r, M = 1.0):
    """Metric function f = 1 - 2M/r."""
    return 1.0 - 2.0*M/r

def rstar(r, M = 1.0):
    """Tortoise coordinate r* = r + 2M ln(r/2M - 1)."""
    return r + 2.0*M*np.log(r/(2.0*M) - 1.0)

def r_of_rstar(rs, M = 1.0):
    """Invert r*(r): r = 2M[1 + W(exp(r*/2M - 1))], with W(e^y) = wrightomega(y) (no overflow)."""
    return 2.0*M + 2.0*M*np.real(wrightomega(rs/(2.0*M) - 1.0))

def T_of_r(r, M = 1.0):
    """Coordinate time at which the particle passes radius r (arbitrary origin).

    T(r) = -2M [ (2/3) x^3 + 2x + ln((x-1)/(x+1)) ],  x = sqrt(r/2M).
    """
    x = np.sqrt(r/2.0*M)
    return -2.0*M*((2.0/3.0)*x**3 + 2.0*x + np.log((x - 1.0)/(x + 1.0)))

def u_t(r):
    """Contravariant four-velocity u^t = E/f."""
    return 1.0/f(r)

def u_r(r, M = 1.0):
    """Contravariant four-velocity u^r = dr/dtau = -sqrt(2M/r) (infalling)."""
    return -np.sqrt(2.0*M/r)

def speed(r, M = 1.0):
    """|dR/dt| = f sqrt(2M/r), the coordinate speed seen from infinity."""
    return f(r) * np.sqrt(2.0*M/r)
