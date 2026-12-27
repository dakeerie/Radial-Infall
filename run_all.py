"""Part 5- Compute spectra, energies and the l=2 ringdown, then make all figures.

Usage:  python scripts/run_all.py          (results cached in results/)
        python scripts/run_all.py --plot   (re-plot from cached results only)
"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from solver import solve
from observables import energy_spectrum, total_energy, waveform, dPsi, fit_ringdown
from zerilli import potential
from geodesic import rstar, T_of_r

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results", "spectra.npz")
FIG = os.path.join(ROOT, "figures")
QNM = {2: 0.37367 - 0.08896j, 3: 0.59944 - 0.09270j, 4: 0.80918 - 0.09416j}  #Dominant QNMs from Leaver's continued fractions paper
LS = (2, 3, 4)


def compute():
    out = {}
    for l in LS:
        t0 = time.time()

        n_hi = 280 if l == 2 else 145        
        w_lo = np.linspace(0.005, 0.1, 40)
        w_hi = np.linspace(0.105, 1.5, n_hi)

        # low frequencies have long averaging windows (2 pi / omega), so they need a larger r* cap
        X_lo, ok_lo, _ = solve(l, w_lo, rs_cap = 60000, h = 0.02)
        X_hi, ok_hi, _ = solve(l, w_hi, rs_cap = 40000, h = 0.02)
        out[f"w{l}"], out[f"X{l}"] = np.r_[w_lo, w_hi], np.r_[X_lo, X_hi]
        out[f"ok{l}"] = np.r_[ok_lo, ok_hi]
        print(f"l = {l}: Worked for {time.time()-t0:.0f} seconds:")
        print(f"Out of {len(out[f'X{l}'])} frequencies, {out[f'ok{l}'].sum()} met Mitsou's stopping test")
    os.makedirs(os.path.dirname(RES), exist_ok=True)
    np.savez(RES, **out)
    return out

def save(fig, name):
    """Save a figure as both PDF (vector, for LaTeX) and PNG (for the README and LinkedIn)."""
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    print("Running main...")
    data = np.load(RES) if ("--plot" in sys.argv and os.path.exists(RES)) else compute()
    if ("--plot" in sys.argv and os.path.exists(RES)):
        print("Plotting only...")
    plt.rcParams.update({
    "font.size": 14,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.family": "serif",
    "font.serif": ["cmr10"],                # Computer Modern, as in the LaTeX body
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,    # cmr10 has no minus sign; this draws tick labels in maths mode
    })
    colours = {2: "#1f4e79", 3: "#c0504d", 4: "#7f9f3f", 5: "#efbf04"}
    os.makedirs(FIG, exist_ok=True)

    #Energies
    print("\nRadiated energy (units of m_p^2/M):")
    Etot = 0.0
    for l in LS:
        w, X = data[f"w{l}"], data[f"X{l}"]
        E = total_energy(w, energy_spectrum(l, w, X))
        Etot += E
        print(f"  l = {l}: {E:.3e}")
    print(f"  sum l = 2..4: {Etot:.4e}   (Davis, Ruffini, Press & Price 1971: 0.0104 summed over all l)")

    #Energy spectrum
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for l in LS:
        w, X = data[f"w{l}"], data[f"X{l}"]
        e = energy_spectrum(l, w, X)

        for a in ax:
            a.plot(w, e, color = colours[l], lw = 2, label = f"$l={l}$")
            a.axvline(QNM[l].real, color = colours[l], ls = ":", lw = 2)
        # frequencies that did not meet Mitsou's stopping test before rs_cap
        if f"ok{l}" in data:
            ok = data[f"ok{l}"]
            ax[1].plot(w[~ok], e[~ok], "x", color = colours[l], ms = 5, alpha = 0.6)

    ax[0].set_xlim(0, 1.2)
    ax[1].set_yscale("log")
    ax[1].set_xlim(0, 1.6)
    ax[1].set_ylim(1e-12, 0.1)

    for a in ax:
        a.set_xlabel(r"$M\omega$")
        a.set_ylabel(r"$dE_l/d\omega$" + r" (units of $m_p^2$)")
        a.grid(True)

    ax[0].legend(frameon = False)
    ax[1].legend(frameon = False)
    # ax[0].set_title("Energy spectrum (dotted: QNM frequencies)", loc="left", fontsize=11)
    # ax[1].set_title("Log scale: exponential cutoff above the QNM", loc="left", fontsize=11)
    fig.tight_layout()
    save(fig, "energy_spectrum")

    #Waveform and Ringdown
    w, X = data["w2"], data["X2"]
    u = np.linspace(-150, 120, 5401)
    psi = waveform(w, X, u)
    dpsi = dPsi(w, X, u)
    up = u[np.argmax(np.abs(dpsi))]
    wr, wi, p, model = fit_ringdown(u, dpsi, up + 10, up + 50, guess = QNM[2])
    print(f"\nl = 2 ringdown fit: M omega = {wr:.4f} - {wi:.4f} i   (exact n = 0 QNM: 0.3737 - 0.0890 i)")
    fig, ax = plt.subplots(1, 3, figsize = (15, 4.2))
    ax[0].plot(u, psi, color = "gray", lw = 2)
    ax[0].set_xlabel(r"$(t - r_*)/M$") 
    ax[0].set_ylabel(r"$\Psi$" + r" (units of $m_p$)")
    # ax[0].set_title("Zerilli-Moncrief waveform, $l = 2$", loc = "left", fontsize = 11)

    ax[1].plot(u, dpsi, color = "gray", lw = 2)
    ax[1].set_xlabel(r"$(t - r_*)/M$")
    ax[1].set_ylabel(r"$M\,d\Psi/du$" + r" (units of $m_p$)")
    ax[1].set_xlim(-60, 100)
    # ax[1].set_title("Time derivative: burst then ringdown", loc = "left", fontsize = 11)
    m = (u > up - 20) & (u < up + 110)
    ax[2].plot(u[m], np.abs(dpsi[m]), color = "gray", lw = 2, label = "Numerical")
    uf = u[(u >= up + 10) & (u <= up + 80)]
    env = abs(p[0])*np.exp(-wi*(uf - (up + 10)))
    ax[2].plot(uf, env, "k--", lw = 1.5, label = f"Fit: $M\\omega = {wr:.3f} - {wi:.3f}i$")
    ax[2].set_yscale("log")
    ax[2].set_xlabel(r"$(t - r_*)/M$")
    ax[2].set_ylabel(r"$|M\,d\Psi/du|$" + r" (units of $m_p$)")
    # ax[2].set_title("Ringdown (exact QNM: 0.374 - 0.089i)", loc = "left", fontsize = 11)
    ax[2].legend(frameon = False)
    for axis in ax:
        axis.grid()

    fig.tight_layout()
    save(fig, "waveform_ringdown")

    #Zerilli potential plot
    r = np.linspace(2.0001, 60, 20000)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for l in LS:
        ax.plot(rstar(r), potential(r, l), color = colours[l], lw = 2, label = f"$l = {l}$")
    ax.set_xlim(-30, 40)
    ax.set_xlabel(r"$r_*/M$")
    ax.set_ylabel(r"$M^2 V^+$")
    # ax.set_title("Zerilli potential (peaks near the light ring, r = 3M)", fontsize=11)
    ax.legend(frameon=False)
    ax.grid(True)
    fig.tight_layout() 
    save(fig, "zerilli_potential")

    #Particle's trajectory
    rr = np.geomspace(2.000001, 200, 5000) # r/M, from just outside the horizon outwards
    rr_tau = np.geomspace(0.01, 200, 6000)
    t_p = T_of_r(rr) - T_of_r(6.0) # coordinate time, zero at r = 6M
    tau_p = (2/3)*(6.0**1.5 - rr_tau**1.5)/np.sqrt(2.0) # proper time (E = 1), zero at r = 6M

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.5))

    #Panel 1, coordinate time and proper time against r
    ax[0].plot(rr, t_p, color = colours[2], lw = 2, label = "Coordinate time, $T$")
    ax[0].plot(rr_tau, tau_p, color = colours[3], lw = 2, ls = "--", label = r"Proper time, $\tau$")
    ax[0].axvline(2, color = "k", lw = 1.0, label = 'Event horizon')# horizon, r = 2M
    ax[0].set_xlim(0, 20)
    ax[0].set_ylim(-60, 30)
    ax[0].set_xlabel(r"$r/M$")
    ax[0].set_ylabel(r"time$/M$")
    ax[0].legend(frameon = False, loc = "lower center")
    ax[0].grid(True)
    # ax[0].set_title(r"Frozen in $t$, crosses the horizon in $\tau$", loc = "left", fontsize=11)

    #Panel 2, spacetime diagram in (r*, t): outgoing light rays are u = t - r* = const, at 45 degrees
    ax[1].plot(rstar(rr), t_p, color = colours[2], lw = 2, label = r"Particle, $t = T(r)$")
    for r0 in (2.05, 4.0, 6.0, 8.0, 10.0):
        s0, t0 = rstar(r0), T_of_r(r0) - T_of_r(6.0)
        ax[1].plot([s0, s0 + 80], [t0, t0 + 80], ls = '--', color = colours[5], lw = 2)
    ax[1].plot([], [], color = colours[5], ls = '--', lw = 2, label = "Outgoing light rays")
    ax[1].set_xlim(-30, 50)
    ax[1].set_ylim(-50, 30)
    ax[1].set_aspect("equal")
    ax[1].set_xlabel(r"$r_*/M$")
    ax[1].set_ylabel("$t/M$")
    ax[1].legend(frameon = False, loc = "lower left")
    ax[1].grid()
    # ax[1].set_title("Spacetime diagram", loc = "left", fontsize = 11)

    fig.tight_layout() 
    save(fig, "trajectory")

    #Particle radius against retarded time, with the l = 2 signal
    #No time shift: the source uses the same T(r), so this u is the waveform's u.
    fig, a2 = plt.subplots(figsize=(6.5, 4.3))
    a3 = a2.twinx()
    a3.spines["right"].set_visible(True)
    a3.plot(u, dpsi, color = "gray", lw = 1.5, label = r"$M\,d\Psi/du$")
    a3.set_ylabel(r"$M\,d\Psi/du$" + r" (units of $m_p$)")
    a2.plot(T_of_r(rr) - rstar(rr), rr, color = colours[2], lw = 1.5, label = r"Particle, $u = T(r) - r_*(r)$")
    a2.axhline(3, color = colours[5], ls = "--", lw = 1.2, label = r'Light ring, $r = 3M$')# light ring, r = 3M

    a2.set_xlim(-60, 60)
    a2.set_ylim(2, 15)
    a2.set_xlabel(r"$u/M = (t - r_*)/M$")
    a2.set_ylabel(r"Particle $r/M$")
    a2.grid(True)

    handles, labels = [], []
    for ax in fig.axes:
        h, l = ax.get_legend_handles_labels()
        handles.extend(h)
        labels.extend(l)

    order = [0, 2, 1]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc = "upper center", frameon = False)
    # a2.set_title("Particle position vs signal arrival", loc = "left", fontsize = 11)
    fig.tight_layout() 
    save(fig, "trajectory_signal")

    print(f"\nFigures written to {os.path.abspath(FIG)}")

    print("Yeah:", T_of_r(3) - rstar(3), u[np.argmax(np.abs(dpsi))], rr[np.argwhere(u[np.argmax(np.abs(dpsi))])])


if __name__ == "__main__":
    main()
