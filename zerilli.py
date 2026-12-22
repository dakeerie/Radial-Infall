"""Part 2- the Zerilli potential and the frequency-domain source for radial infall.

Master equation (Martel-Poisson normalisation of the Zerilli-Moncrief function Psi):
    d^2 Psi/dr*^2 + (omega^2 - V_Z) Psi = S(omega, r)
"""
import numpy as np
from geodesic import f, T_of_r

def lam(l):
    """lambda = (l-1)(l+2)/2."""
    return (l - 1)*(l + 2)/2.0


def potential(r, l):
    """Zerilli potential V_Z(r)."""
    L = lam(l)
    num = 2*L**2*(L + 1)*r**3 + 6*L**2*r**2 + 18*L*r + 18
    return f(r)*num/(r**3*(L*r + 3)**2)


def source(r, omega, l):
    """Fourier-transformed source S~(omega, r) for a particle released from rest at infinity.

    S~ = -2 C f e^{i omega T} / [(mu+2)(mu r + 6M)]
         * { sqrt(r/2M) [mu(mu+1) r + 6M(mu-3)] / (mu r + 6M)  +  i omega r^2 / M },
    C = 8 pi m Y0,  Y0 = sqrt((2l+1)/4pi),  mu = (l-1)(l+2)  (Martel-Poisson's mu).
    The i omega term comes from the delta' part of the source acting on the phase e^{i omega T}.
    """
    M, m = 1.0, 1.0
    mu = (l - 1)*(l + 2)
    C = 8*np.pi*m*np.sqrt((2*l + 1)/(4*np.pi)) #Y_0 spherical harmonic
    D = mu*r + 6*M
    bracket = np.sqrt(r/(2*M))*(mu*(mu + 1)*r + 6*M*(mu - 3))/D + 1j*omega*r**2/M
    return -2*C*f(r)*np.exp(1j*omega*T_of_r(r))/((mu + 2)*D)*bracket


def g_field(r, omega, l):
    """Non-radiating field removed by integration by parts:

        g = 4 i C r e^{i omega T} / [omega (mu+2)(mu r + 6M)],   C = 8 pi m Y0.

    It satisfies  source - Delta[g] = source_dec,  Delta = d^2/dr*^2 + omega^2 - V_Z.
    Not used by the solver, kept so the identity can be tested.
    """
    M, m = 1.0, 1.0
    mu = (l - 1)*(l + 2)
    C = 8*np.pi*m*np.sqrt((2*l + 1)/(4*np.pi))
    return 4j*C*r*np.exp(1j*omega*T_of_r(r))/(omega*(mu + 2)*(mu*r + 6*M))


def source_dec(r, omega, l):
    """Decaying source S~_dec = S~ - Delta[g]  (|S~_dec| ~ r^{-1/2} at large r):

        S~_dec = -2 C f e^{i omega T} / ((mu r + 6M) [ sqrt(r/2M) - 2 i mu / (omega (mu r + 6M))]).

    Equal to sqrt(2 pi) * eq. (4) of Mitsou (2010), the sqrt(2 pi) is his Fourier normalisation.
    """
    M, m = 1.0, 1.0
    mu = (l - 1)*(l + 2)
    C = 8*np.pi*m*np.sqrt((2*l + 1)/(4*np.pi))
    D = mu*r + 6*M
    return -2*C*f(r)*np.exp(1j*omega*T_of_r(r))/D*(np.sqrt(r/(2*M)) - 2j*mu/(omega*D))
