(* Propagation equation, [C05] Eqs. (2), (4). Envelope convention exp(-I w0 t). *)
Get["check.wl"];

(* Linear operator *)
check["(U + L/2k) L/U = (k(w)^2 - k^2 U^2)/(2 k U)",
  zero[(U + L/(2 k)) L/U - ((k U + L)^2 - (k U)^2)/(2 k U)]];

(* T = 1 + (I/w0) d/dt acts on exp(-I W t) as 1 + W/w0 *)
mode = Exp[-I W t];
check["T -> 1 + W/w0", zero[(mode + I/w0 D[mode, t])/mode - (1 + W/w0)]];

(* Kerr coefficient, E = (1/2)(A exp + c.c.) *)
chi = 4/3 eps0 c n0^2 n2;
kk = n0 w/c;
int = n0 c eps0 A2/2;
check["Kerr: 3 w^2 chi |A|^2/(8 k c^2) = k0 n2 I",
  zero[3 w^2 chi A2/(8 kk c^2) - w/c n2 int]];

(* Shock: dA/dz = -(n2/c) d(|A|^2 A)/dt for a real envelope *)
int1 = a[t]^2;
check["shock: dI/dz = -(3 n2 I/c) dI/dt",
  zero[2 a[t] (-(n2/c) D[a[t]^3, t]) + 3 n2 int1/c D[int1, t]]];

(* Gaussian input: exact solution of the paraxial equation, and [C05] form at z = 0 *)
q = 1 + I (z - d)/zr;
gauss = Exp[-r^2/(wf^2 q)]/q;
lap = D[gauss, {r, 2}] + D[gauss, r]/r;
check["focused Gaussian solves dA/dz = (I/2k) lap A, zr = k wf^2/2",
  zero[(D[gauss, z] - I/(2 k) lap /. zr -> k wf^2/2)/gauss]];
w0sq = wf^2 (1 + d^2/zr^2);
f = d + zr^2/d;
check["curvature: exponent = -r^2/w0^2 - I k r^2/(2f)",
  zero[(-1/(wf^2 (1 - I d/zr)) + 1/w0sq + I k/(2 f)) /. zr -> k wf^2/2]];

(* Raman response *)
omr2 = 1/ts^2 + 1/td^2;
prim = -Exp[-t/td] (Sin[t/ts]/td + Cos[t/ts]/ts)/omr2;
check["primitive of exp(-t/td) sin(t/ts)", zero[D[prim, t] - Exp[-t/td] Sin[t/ts]]];
check["int_0^oo R dt = 1", zero[-omr2 ts (prim /. t -> 0) - 1]];
lapl = omr2/((1/td + s)^2 + 1/ts^2);  (* Laplace transform at s = I w *)
check["R^(0) = 1", zero[(lapl /. s -> 0) - 1]];

(* GVD from the Sellmeier fit *)
lam[w_] := 2 Pi 299792458/w 10^6;
nsell[w_] := Sqrt[1 + 0.6961663 lam[w]^2/(lam[w]^2 - 0.0684043^2)
   + 0.4079426 lam[w]^2/(lam[w]^2 - 0.1162414^2) + 0.8974794 lam[w]^2/(lam[w]^2 - 9.896161^2)];
wp = N[2 Pi 299792458/(8*10^-7), 20];
h = wp/1000;
kof[w_] := nsell[w] w/299792458;
k2 = (kof[wp + h] - 2 kof[wp] + kof[wp - h])/h^2;
check["k'' = 361 fs^2/cm at 800 nm", near[k2 10^28, 361, 0.01]];
Print["failures: ", failures];
