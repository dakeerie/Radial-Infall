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

#Plane wave correction checks
#r* and r are treated as two separate symbols; d/dr* is then a total derivative (see d_drs below).
rs = sp.Symbol('rs', real=True)
w = sp.Symbol('w', positive=True)
c = sp.Symbol('c')

u = sp.exp(sp.I*w*rs)*(1 + c/r)

def d_drs(F):
    """Total derivative d/dr* of F(r*, r): explicit r* dependence plus (dr/dr*) d/dr, with dr/dr* = f."""
    return sp.diff(F, rs) + f*sp.diff(F, r)

#First and second derivatives, divided by the phase so only the r-dependence is left
du = d_drs(u)
d2u = d_drs(du)
phase = sp.exp(sp.I*w*rs)
print("\nu'/e^{i w r*} =", sp.simplify(du/phase))
print("u''/e^{i w r*} =", sp.simplify(sp.expand(d2u/phase)))

#Compare with the hand-derived forms
du_hand = sp.I*w*(1 + c/r) - f*c/r**2
d2u_hand = -w**2*(1 + c/r) - 2*sp.I*w*f*c/r**2 - f*sp.diff(f*c/r**2, r)
print("u'  matches hand result:", sp.simplify(du/phase - du_hand) == 0)
print("u'' matches hand result:", sp.simplify(d2u/phase - d2u_hand) == 0)

#Residual of the Zerilli equation u'' + (w^2 - V) u = 0, divided by the phase
residual = sp.expand((d2u + (w**2 - V)*u)/phase)

#Expand the residual in eps = 1/r and read off the coefficients of 1/r^k
res_series = sp.series(residual.subs(r, 1/eps), eps, 0, 4).removeO()
res_coeffs = {k: sp.factor(res_series.coeff(eps, k)) for k in range(4)}
print("\nResidual = sum_k (R_k/r^k):")
for k, Rk in res_coeffs.items():
    print(f"R_{k} = {Rk}")

#Choose c so that the 1/r^2 term vanishes
c_sol = sp.solve(res_coeffs[2], c)[0]
print("\nc =", c_sol)
print("c - i l(l+1)/(2w) =", sp.simplify(c_sol - sp.I*lead/(2*w)), "  (should be 0)")
print("With this c, R_2 =", sp.simplify(res_coeffs[2].subs(c, c_sol)),
      "and R_3 =", sp.factor(res_coeffs[3].subs(c, c_sol)))

#A_in identity: A = (i w Psi - Psi')/(2 i w u_-), up to O(1/r^2)
A, B = sp.symbols('A, B')
up = u.subs(c, c_sol)    
um = sp.conjugate(up)        
print("\nu_- =", um)

Psi = A*um + B*up
dPsi = d_drs(Psi)
err = sp.simplify(A - (sp.I*w*Psi - dPsi)/(2*sp.I*w*um))
print("A - (i w Psi - Psi')/(2 i w u_-) =", err)

#The error should be exactly (A delta_- + B delta_+)/(2 i w u_-), with delta_pm = u_pm' -+ i w u_pm
expected = (A*(d_drs(um) + sp.I*w*um) + B*(d_drs(up) - sp.I*w*up))/(2*sp.I*w*um)
print("equals (A delta_- + B delta_+)/(2 i w u_-):", sp.simplify(err - expected) == 0)

#...and it should fall off like 1/r^2
print("r * error -> 0 as r -> infty:", sp.limit(sp.simplify(err*r), r, sp.oo) == 0)
print("r^2 * error as r -> infty:", sp.simplify(sp.limit(sp.simplify(err*r**2), r, sp.oo)))