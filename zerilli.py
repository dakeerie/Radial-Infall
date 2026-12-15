"""Part 2- The Zerilli potential and the frequency-domain source for radial infall.

Units: G = c = M = 1 and particle mass m = 1 (results scale as Psi ~ m, E ~ m^2/M).
Fourier convention: Psi(t) = (1/2pi) int [Psi~(omega) e^{-i omega t} d omega].

Master equation, Martel & Poisson (2005) eq. (4.25) multiplied by f:
    d^2 Psi^~/dr*^2 + (omega^2 - V_Z) Psi^~ = S^~(omega, r),
    with V_Z = f V_even and S = f S_even.
Psi is the Zerilli-Moncrief function in Martel-Poisson normalisation (their eq. 4.23).

Notation: lam = (l-1)(l+2)/2. This is mu/2 in Martel-Poisson's notation,
where mu = (l-1)(l+2) and lambda = l(l+1).
"""
import numpy as np
from .geodesic import f, T_of_r

def lam(l):
    """lam = (l-1)(l+2)/2"""
    return (l - 1)*(l + 2)/2.0

def potential(r, l):
    """Zerilli potential V_Z(r) = f V_even, Martel-Poisson eq. (4.26) times f.

    V_Z = f [2 lam^2 (lam+1) r^3 + 6 lam^2 r^2 + 18 lam r + 18] / [r^3 (lam r + 3)^2]
    """
    L = lam(l)
    num = 2*L**2*(L + 1)*r**3 + 6*L**2*r**2 + 18*L*r + 18
    return f(r)*num/(r**3*(L*r + 3)**2)

def source(r, omega, l):
    """Fourier-transformed source S^~(omega, r) for a particle released from rest at infinity.

    Obtained from Martel-Poisson Appendix C (with Q^a = Q^flat = Q^sharp = 0 for radial
    motion), multiplied by f, then Fourier transformed with delta(r - R(t)) -> e^{i omega T(r)}/|dR/dt|:

    S~ = 8 pi Y0 e^{i omega T(r)} / [(lam+1)(lam r + 3)]
         * { sqrt(r/2) P(r) / [r (lam r + 3)]  -  i omega r^2 f / 2 },
    P(r) = -lam(lam + 1/2) r^2 + (2 lam^2 - 2 lam + 9/2) r + 3(2 lam - 3),
    Y0 = sqrt((2l+1)/4pi), the m = 0 harmonic at the particle's position (theta = 0).

    The i omega term comes from the delta' part of the source acting on the phase e^{i omega T};
    the other term comes from the delta part and from delta' acting on 1/|dR/dt|.
    """
    L = lam(l)
    Y0 = np.sqrt((2 * l + 1) / (4 * np.pi))
    P = -L * (L + 0.5) * r**2 + (2 * L**2 - 2 * L + 4.5) * r + 3 * (2 * L - 3)
    amp = np.sqrt(r / 2.0) * P / (r * (L * r + 3)) - 0.5j * omega * r**2 * f(r)
    return 8 * np.pi * Y0 / ((L + 1) * (L * r + 3)) * amp * np.exp(1j * omega * T_of_r(r))
