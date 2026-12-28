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

#Latex figures
#A4 (21 cm) minus two 2.2 cm margins = 16.6 cm.
TEXT_W = 16.6/2.54 #inches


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
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi = 300)
    plt.close(fig)

def main():
    print("Running main...")
    data = np.load(RES) if ("--plot" in sys.argv and os.path.exists(RES)) else compute()
    if ("--plot" in sys.argv and os.path.exists(RES)):
        print("Plotting only...")
    plt.rcParams.update({
    "font.size": 16, "axes.labelsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
    "lines.linewidth": 1.2,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.family": "serif",
    "font.serif": ["cmr10"],                # Computer Modern, as in the LaTeX body
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,    # cmr10 has no minus sign; this draws tick labels in maths mode
    "figure.constrained_layout.use": True,  # fits labels inside the fixed figure size (replaces tight_layout)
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
    fig, ax = plt.subplots(1, 2, figsize = (TEXT_W, 2.5))
    for l in LS:
        w, X = data[f"w{l}"], data[f"X{l}"]
        e = energy_spectrum(l, w, X)
        for a in ax:
            a.plot(w, e, color = colours[l], label = f"$l = {l}$")
            a.axvline(QNM[l].real, color = colours[l], ls = ":", lw = 1)

    ax[0].set_xlim(0, 1.2)
    ax[0].set_ylim(bottom = 0)
    ax[1].set_yscale("log")
    ax[1].set_xlim(0, 1.6)
    ax[1].set_ylim(1e-12, 0.1)
    for a in ax:
        a.set_xlabel(r"$M\omega$")
        a.set_ylabel(r"$dE_l/d\omega$ (units of $m_p^2$)")
        a.grid(True, lw = 0.4)
        a.legend(frameon = False, loc = "upper right")
    save(fig, "energy_spectrum")

    #Waveform and Ringdown
    w, X = data["w2"], data["X2"]
    u = np.linspace(-150, 120, 5401)
    psi = waveform(w, X, u)
    dpsi = dPsi(w, X, u)
    up = u[np.argmax(np.abs(dpsi))]
    wr, wi, p, model = fit_ringdown(u, dpsi, up + 10, up + 50, guess = QNM[2])
    print(f"\nl = 2 ringdown fit: M omega = {wr:.4f} - {wi:.4f} i   (exact n = 0 QNM: 0.3737 - 0.0890 i)")

    fig, ax = plt.subplots(1, 2, figsize = (TEXT_W, 2.4))
    ax[0].plot(u, psi, color = "gray")
    ax[0].set_xlabel(r"$(t - r_*)/M$")
    ax[0].set_ylabel(r"$\Psi$ (units of $m_p$)")

    m = (u > up - 20) & (u < up + 110)
    ax[1].plot(u[m], np.abs(dpsi[m]), color = "gray", label = "Numerical")

    uf = u[(u >= up + 10) & (u <= up + 80)]
    env = abs(p[0])*np.exp(-wi*(uf - (up + 10)))

    ax[1].plot(uf, env, "k--", lw = 1, label = f"Fit: $M\\omega = {wr:.3f} - {wi:.3f}i$")
    ax[1].set_yscale("log")
    ax[1].set_xlabel(r"$(t - r_*)/M$")
    ax[1].set_ylabel(r"$|M\,d\Psi/du|$ (units of $m_p$)")
    ax[1].legend(frameon = False, loc = "lower left")

    for a in ax:
        a.grid(True, lw = 0.4)

    save(fig, "waveform_ringdown")


    #Zerilli potential plot
    r = np.linspace(2.0001, 60, 20000)
    fig, ax = plt.subplots(figsize = (TEXT_W/2, 2.4))
    for l in LS:
        ax.plot(rstar(r), potential(r, l), color = colours[l], label = f"$l = {l}$")
    ax.set_xlim(-30, 40)
    ax.set_xlabel(r"$r_*/M$")
    ax.set_ylabel(r"$M^2 V^+$")
    # ax.set_title("Zerilli potential (peaks near the light ring, r = 3M)", fontsize=11)
    ax.legend(frameon=False)
    ax.grid(True)
    save(fig, "zerilli_potential")

    #Particle's trajectory
    rr = np.geomspace(2.000001, 200, 5000) # r/M, from just outside the horizon outwards
    rr_tau = np.geomspace(0.01, 200, 6000)
    t_p = T_of_r(rr) - T_of_r(6.0) # coordinate time, zero at r = 6M
    tau_p = (2/3)*(6.0**1.5 - rr_tau**1.5)/np.sqrt(2.0) # proper time (E = 1), zero at r = 6M

    fig, ax = plt.subplots(1, 2, figsize = (0.8*TEXT_W, 0.8*TEXT_W/2))

    #Panel 1, coordinate time and proper time against r
    ax[0].plot(rr, t_p, color = colours[2], label = "$T(r)$")
    ax[0].plot(rr_tau, tau_p, color = colours[3], ls = "--", label = r"$\tau(r)$")
    ax[0].axvline(2, color = "k", label = 'Event horizon')# horizon, r = 2M
    ax[0].set_xlim(0, 20)
    ax[0].set_ylim(-60, 30)
    ax[0].set_xlabel(r"$r/M$")
    ax[0].set_ylabel(r"time$/M$")
    ax[0].legend(frameon = False, loc = "lower center")
    ax[0].grid(True)
    # ax[0].set_title(r"Frozen in $t$, crosses the horizon in $\tau$", loc = "left", fontsize=11)

    #Panel 2, spacetime diagram in (r*, t): outgoing light rays are u = t - r* = const, at 45 degrees
    ax[1].plot(rstar(rr), t_p, color = colours[2], label = r"$T(r)$")
    for r0 in (2.05, 4.0, 6.0, 8.0, 10.0):
        s0, t0 = rstar(r0), T_of_r(r0) - T_of_r(6.0)
        ax[1].plot([s0, s0 + 80], [t0, t0 + 80], ls = '--', color = colours[5])
    ax[1].plot([], [], color = colours[5], ls = '--', label = "Null rays")
    ax[1].set_xlim(-30, 50)
    ax[1].set_ylim(-50, 30)
    ax[1].set_xlabel(r"$r_*/M$")
    ax[1].set_ylabel("$t/M$")
    ax[1].legend(frameon = False, loc = "lower left")
    ax[1].grid()
    # ax[1].set_title("Spacetime diagram", loc = "left", fontsize = 11)
    for a in ax:
        a.set_box_aspect(1)   # square plotting boxes, same size, aligned x-axes

    save(fig, "trajectory")

    #Particle radius against retarded time, with the l = 2 signal
    #No time shift: the source uses the same T(r), so this u is the waveform's u.
    fig, a2 = plt.subplots(figsize = (0.8*TEXT_W, 3.4))
    a3 = a2.twinx()
    a3.spines["right"].set_visible(True)
    a3.plot(u, dpsi, color = "gray", label = r"$M\,d\Psi/du$")
    a3.set_ylabel(r"$M\,d\Psi/du$" + r" (units of $m_p$)")
    a2.plot(T_of_r(rr) - rstar(rr), rr, color = colours[2], label = r"Particle, $u = T(r) - r_*(r)$")
    a2.axhline(3, color = colours[5], ls = "--", label = r'Light ring, $r = 3M$')# light ring, r = 3M

    a2.set_xlim(-60, 60)
    a2.set_ylim(2, 15)
    a2.set_xlabel(r"$u/M = (t - r_*)/M$")
    a2.set_ylabel(r"Particle $r/M$")
    a2.grid(True)

    handles, labels = [], []
    for a in (a2, a3):
        h, lab = a.get_legend_handles_labels()
        handles.extend(h)
        labels.extend(lab)
    order = [0, 2, 1]
    # legend above the axes, so it cannot cover the signal
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc = "outside upper center", ncol = 3, frameon = False)
    save(fig, "trajectory_signal")

    print(f"\nFigures written to {os.path.abspath(FIG)}")

if __name__ == "__main__":
    main()
