"""Expand the Zerilli potential V_Z in powers of 1/r at large r.

    V_Z = f [2 lam^2 (lam+1) r^3 + 6 lam^2 M r^2 + 18 lam M^2 r + 18 M^3] / [r^3 (lam r + 3M)^2],
    f = 1 - 2M/r,  lam = (l-1)(l+2)/2.

Usage:  python scripts/zerilli_series.py            (general l, up to 1/r^5)
        python scripts/zerilli_series.py 2          (l = 2 only)
        python scripts/zerilli_series.py 2 7        (l = 2, up to 1/r^7)
"""
import sys
import sympy as sp

r, M, l, eps = sp.symbols('r M l epsilon', positive=True)

#Zerilli potential
lam = (l - 1)*(l + 2)/2
f = 1 - 2*M/r
V = f*(2*lam**2*(lam + 1)*r**3 + 6*lam**2*M*r**2 + 18*lam*M**2*r + 18*M**3)/(r**3*(lam*r + 3*M)**2)

#Command line options
l_value = int(sys.argv[1]) if len(sys.argv) > 1 else None
n_max = int(sys.argv[2]) if len(sys.argv) > 2 else 5 #highest power of 1/r to keep
if l_value is not None:
    V = V.subs(l, l_value)

#Expand: put r = 1/eps, so large r is small eps and Taylor-expand in eps
series = sp.series(V.subs(r, 1/eps), eps, 0, n_max + 1).removeO()
coeffs = {k: sp.factor(sp.simplify(series.coeff(eps, k))) for k in range(n_max + 1)}

print("V_Z = sum_k (c_k/r^k) with" + (f"  l = {l_value}" if l_value is not None else "  general l"))
for k, ck in coeffs.items():
    if ck != 0:
        print(f"c_{k} = {ck}")

#Check 1: Leading term should be the centrifugal barrier l(l+1)/r^2
lead = l*(l + 1) if l_value is None else l_value*(l_value + 1)
print("\nc_2 - l(l+1) =", sp.simplify(coeffs[2] - lead), "  (should be 0)")
print("c_0 and c_1 vanish:", coeffs[0] == 0 and coeffs[1] == 0)

#Check 2: Truncated series against the exact potential at a few radii (M = 1)
if l_value is not None:
    approx = sum(ck/r**k for k, ck in coeffs.items())
    print("\n   r/M     exact V_Z          series            relative error")
    for rv in (20, 50, 100, 1000):
        ex = float(V.subs({M: 1, r: rv}))
        ap = float(approx.subs({M: 1, r: rv}))
        print(f"  {rv:5d}   {ex:.10e}   {ap:.10e}   {abs(ap - ex) / ex:.1e}")
