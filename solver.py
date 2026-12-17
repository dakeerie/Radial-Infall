"""Part 3- Green's-function solution of the sourced Zerilli equation, one frequency at a time.

Integrate the homogeneous solution R_in (purely ingoing at the horizon) outward in r*,
accumulating I(r*) = int R_in S_dec dr* along the way. At large r,
R_in -> A_in e^{-i w r*} + A_out e^{+i w r*}, and the outgoing wave at infinity is
Psi(omega, r*) -> X(omega) e^{i omega r*} with
    X(omega) = lim_{r* -> inf} A(r*),   A(r*) = I(r*) / (2 i omega A_in(r*)).
S_dec is the integrated-by-parts source (Step 4a), equal to Mitsou's eq. (4) up to sqrt(2 pi).

The limit is taken by interval averaging (Mitsou 2010, arXiv:1012.2028, Appendix A2):
average A(r*) over consecutive intervals of length n_periods * 2 pi / omega to get A_n, and stop
when the last n_last values of |A_n|^2 (relative) and arg A_n (absolute) lie within eps of their mean.
All frequencies are integrated simultaneously (vectorised RK4), each one stops when it converges.
"""
import numpy as np
from .geodesic import r_of_rstar
from .zerilli import potential, source_dec


def has_converged(A_n, n_last, eps):
    """Mitsou's stopping test on the interval averages A_n of one frequency."""
    if len(A_n) < n_last:
        return False
    last = np.array(A_n[-n_last:])
    mean = last.mean()
    spread_abs2 = np.max(np.abs(np.abs(last)**2 - np.abs(mean)**2))/np.abs(mean)**2
    spread_phase = np.max(np.abs(np.angle(last/mean)))
    return spread_abs2 < eps and spread_phase < eps


def solve(l, omega, rs_min=-60.0, rs_cap=12000.0, h=0.02, n_periods=1, n_last=10, eps=1e-4):
    """Return (X, converged, rs_stop) for multipole l.

    rs_min    : starting tortoise coordinate (deep in the near-horizon region)
    rs_cap    : r* at which to give up, X is then the mean of the last n_last averages
    h         : RK4 step in r*
    n_periods : averaging interval in units of 2 pi / omega
    n_last    : number of interval averages that must agree
    eps       : tolerance of the stopping test
    """
    omega = np.atleast_1d(np.asarray(omega, dtype=float))
    N = len(omega)
    L_avg = n_periods*2*np.pi/omega

    def rhs_parts(rs, w):
        r = r_of_rstar(rs)
        return potential(r, l) - w**2, source_dec(r, w, l)

    # Boundary condition at the horizon: R_in = e^{-i w r*}
    R = np.exp(-1j*omega*rs_min)
    dR = -1j*omega*R
    I = np.zeros_like(R) #Integral essentially vanishes in near-horizon region

    # Interval-averaging bookkeeping (one entry per frequency)
    run_sum = np.zeros(N, dtype=complex)    # sum of A(r*) in the current interval
    run_current = np.zeros(N, dtype=int)        # number of steps in the current interval
    interval = np.zeros(N, dtype=int)       # index n of the current interval
    A_n = [[] for _ in range(N)]            # completed interval averages
    X = np.full(N, np.nan + 0j)
    converged = np.zeros(N, dtype=bool)
    rs_stop = np.full(N, rs_cap)
    act = np.arange(N)                      # active frequencies still being integrated

    #RK4 integrator
    x = rs_min
    k0, s0 = rhs_parts(x, omega)
    while x < rs_cap and len(act) > 0:
        w = omega[act]
        km, sm = rhs_parts(x + 0.5*h, w)
        k1_, s1 = rhs_parts(x + h, w)
        Ra, Da = R[act], dR[act] #current R and R' for active frequencies
        # R'' = (V - w^2) R,  I' = R S_dec
        #RK4 coefficients:
        a1, b1, c1 = Da, k0*Ra, Ra*s0
        R2, D2 = Ra + 0.5*h*a1, Da + 0.5*h*b1
        a2, b2, c2 = D2, km*R2, R2*sm
        R3, D3 = Ra + 0.5*h*a2, Da + 0.5*h*b2
        a3, b3, c3 = D3, km*R3, R3*sm
        R4, D4 = Ra + h*a3, Da + h*b3
        a4, b4, c4 = D4, k1_*R4, R4*s1
        #RK4 update
        R[act] = Ra + h/6*(a1 + 2*a2 + 2*a3 + a4)
        dR[act] = Da + h/6*(b1 + 2*b2 + 2*b3 + b4)
        I[act] = I[act] + h/6*(c1 + 2*c2 + 2*c3 + c4)
        #Step coefficients and advance r*
        k0, s0 = k1_, s1
        x = x + h

        # A_in(r*) from the 1/r-corrected ingoing wave u_- = e^{-i w r*} (1 - i l(l+1)/(2 w r))
        a = l*(l + 1)/(2*w*r_of_rstar(x)) #1/r correction term
        um = np.exp(-1j*w*x)*(1 - 1j*a) #u_- plane wave basis function with 1/r correction as potential goes as 1/r^2 for large r
        A_in = (1j*w*R[act] - dR[act])/(2j*w*um) #approximate relation with O(1/r^2) corrections
        A_now = I[act]/(2j*w*A_in) #current iteration of the amplitude. A_now -> X(omega) for r_* -> infty

        # Close any interval that has just ended, then apply the stopping test
        n_now = ((x - rs_min)//L_avg[act]).astype(int)
        finished = []
        for k in np.nonzero(n_now != interval[act])[0]:
            j = act[k]
            A_n[j].append(run_sum[j]/run_current[j])
            run_sum[j], run_current[j], interval[j] = 0.0, 0, n_now[k]
            if has_converged(A_n[j], n_last, eps):
                X[j] = np.mean(A_n[j][-n_last:])
                converged[j], rs_stop[j] = True, x
                finished.append(k)
        run_sum[act] += A_now
        run_current[act] += 1

        # Stop integrating the frequencies that have converged
        if finished:
            keep = np.ones(len(act), dtype=bool)
            keep[finished] = False
            act, k0, s0 = act[keep], k0[keep], s0[keep]

    # Frequencies that reached rs_cap without converging: report the mean of their last averages
    for j in act:
        if A_n[j]:
            X[j] = np.mean(A_n[j][-n_last:])
    return X, converged, rs_stop
