"""Print the numbers quoted in the Results section, from the saved spectra."""
import numpy as np
from scipy.optimize import brentq
from observables import energy_spectrum, total_energy, dPsi
from geodesic import rstar, T_of_r

d = np.load("results/spectra.npz")
mitsou_t1 = {2: (0.61992, 3.5943e-2, 0.5224, 0.1961),   # Mitsou Table I: 2M w*, f*, 2M <w>, 2M sigma
          3: (1.0534, 3.3977e-3, 0.8747, 0.271),
          4: (1.4685, 4.0757e-4, 1.226, 0.329)}
mitsou_t3 = {2: (5.34, -12.34, -3.03), 3: (10.06, -12.26, -4.20), 4: (14.81, -12.18, -5.42)} # Mitsou Table III: High frequency energy spectra fit coefficients
QNM_R = {2: 0.37367, 3: 0.59944, 4: 0.80918} #Real part of dominant qnm

print("In Mitsou's conventions, w* is the peak frequency, f* is the peak of the energy spectrum")
for l in (2, 3, 4):
    w, X, ok = d[f"w{l}"], d[f"X{l}"], d[f"ok{l}"]
    e = energy_spectrum(l, w, X)
    E = total_energy(w, e)

    i = np.argmax(e) #peak, interpolate by a parabola through 3 points
    y0, y1, y2 = e[i - 1:i + 2]
    dw = w[i+1] - w[i]
    s = 0.5*(y0 - y2)/(y0 - 2*y1 + y2) #quadratic interpolation
    w_pk, f_pk = w[i] + s*dw, y1 - 0.25*(y0 - y2)*s

    mean = total_energy(w, w*e)/E #mean frequency
    sig = np.sqrt(total_energy(w, w**2*e)/E - mean**2) #sig**2 = <w**2> - <w>**2
    lo = QNM_R[l] + 0.13 # tail window: same offset above the QNM for every l
    m = (w >= lo) & (w <= lo + 0.5) & (e > 0) # Mitsou eq. (29) in his variable x = 2M w
    b, c, a = np.linalg.lstsq(np.c_[2*w[m], np.log(2*w[m]), np.ones(m.sum())], np.log(e[m]), rcond=None)[0]
    bad = w[~ok]
    share = total_energy(w, np.where(ok, 0.0, e))/E # energy carried by non-converged frequencies
    print(f"l = {l}: E = {E:.4e}  2Mw* = {2*w_pk:.4f}  f* = {f_pk:.4e}  2M<w>={2*mean:.4f}  2Msigma={2*sig:.4f}")
    print(f"      Mitsou:      2Mw* = {mitsou_t1[l][0]}  f* = {mitsou_t1[l][1]:.4e}  2M<w> = {mitsou_t1[l][2]}  2Msigma = {mitsou_t1[l][3]}")
    print(f"      eq.(29) fit on {lo:.2f} <= Mw <= {lo+0.5:.2f}: a = {a:.2f} b = {b:.2f} c = {c:.2f}   Mitsou: {mitsou_t3[l]}")
    print(f"      not converged: {len(bad)}  (Mw < 0.1: {np.sum(bad < 0.1)}, 0.1 - {lo:.2f}: "
          f"{np.sum((bad >= 0.1) & (bad < lo))}, above: {np.sum(bad >= lo)})  energy share: {100*share:.1f}%")
    print()

w, X = d["w2"], d["X2"]
u = np.linspace(-150, 120, 5401)
up = u[np.argmax(np.abs(dPsi(w, X, u)))]
r_pk = brentq(lambda r: T_of_r(r) - rstar(r) - up, 2.0000001, 50)
print(f"\nl = 2 dPsi peaks at u = {up:.2f} M, particle then at r = {r_pk:.3f} M")
print(f"Particle crosses light ring r = 3M at u = {T_of_r(3.0) - rstar(3.0):.2f} M")