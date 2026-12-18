"""Part 4- Energy spectrum, waveform and ringdown fit from X(omega).

X(omega) is the amplitude of the outgoing wave at infinity, Psi~(omega, r*) -> X e^{i omega r*},
with the Fourier convention Psi~(omega) = int Psi(t) e^{+i omega t} dt.

Frequencies where the solver returned no estimate (X = NaN) are dropped before integrating.
"""
import numpy as np
from scipy.optimize import curve_fit

def lfactor(l):
    """(l+2)!/(l-2)! = (l-1) l (l+1) (l+2)."""
    return (l + 2)*(l + 1)*l*(l - 1)

def _finite(omega, X):
    """Keep only frequencies with a finite X (the solver gives NaN if no interval was completed)."""
    keep = np.isfinite(X)
    return omega[keep], X[keep]

def energy_spectrum(l, omega, X):
    """dE/domega = (1/64 pi^2) (l+2)!/(l-2)! omega^2 |X|^2  for omega > 0  (units of mu^2).

    From Martel & Poisson (2005) eq. (6.16), dE/du = (1/64 pi) (l+2)!/(l-2)! (dPsi/du)^2,
    integrated over u using Parseval's theorem and taking advantage of omega^2 |X|^2 being even in omega.
    """
    return lfactor(l)*omega**2*np.abs(X)**2/(64*np.pi**2)

def total_energy(omega, dEdw):
    """E = int_0^inf dE/domega domega (trapezoid rule), adding omega = 0 where the spectrum vanishes."""
    omega, dEdw = _finite(np.asarray(omega), np.asarray(dEdw))
    w = np.r_[0.0, omega]
    e = np.r_[0.0, dEdw]
    return np.trapezoid(e, w)

def waveform(omega, X, u):
    """Psi(u) = (1/pi) Re int_0^inf X(w) e^{-i w u} dw, with u = t - r* (retarded time).

    Uses X(-w) = conj X(w) (Psi(u) is real). Frequencies below omega[0] are missing, which leaves
    Psi undetermined up to a slowly varying offset- dPsi/du is insensitive to it.
    """
    omega, X = _finite(np.asarray(omega), np.asarray(X))
    u = np.atleast_1d(u)
    integrand = (X[None, :]*np.exp(-1j*np.outer(u, omega))).real # rows: u, columns: omega
    return np.trapezoid(integrand, omega, axis=1)/np.pi

def dPsi(omega, X, u):
    """dPsi/du, computed in frequency space (d/du e^{-i w u} = -i w e^{-i w u})."""
    return waveform(omega, -1j*np.asarray(omega)*np.asarray(X), u)

def fit_ringdown(u, y, u0, u1, guess = 0.37367 - 0.08896j):
    """Fit y = A e^{-w_I (u-u0)} cos(w_R u + phi) on [u0, u1].

    guess : starting value w_R - i w_I (default: l = 2, n = 0 QNM; pass the right one for other l)
    Returns (w_R, w_I, params, model) with params = [A, w_R, w_I, phi].
    """
    m = (u >= u0) & (u <= u1)
    model = lambda x, A, wr, wi, ph: A*np.exp(-wi*(x - u0))*np.cos(wr*x + ph)
    A0 = np.max(np.abs(y[m]))
    p, _ = curve_fit(model, u[m], y[m], p0=[A0, guess.real, -guess.imag, 0.0], maxfev=50000)
    return p[1], abs(p[2]), p, model
