(* Keldysh rate, [C05] Eqs. (7)-(8). EllipticK/E take the parameter m = k^2. *)
Get["check.wl"];
G = g^2/(1 + g^2); X = 1/(1 + g^2);
al[g_] := Pi (EllipticK[g^2/(1 + g^2)] - EllipticE[g^2/(1 + g^2)])/EllipticE[1/(1 + g^2)];
be[g_, div_] := Pi^2/(div EllipticK[1/(1 + g^2)] EllipticE[1/(1 + g^2)]);

(* Multiphoton limit g -> oo *)
check["beta -> 1 with divisor 4", near[be[10.^4, 4], 1, 10^-6]];
check["beta -> 2 with divisor 2", near[be[10.^4, 2], 2, 10^-6]];
check["exp(-alpha) -> e^2/(16 g^2)", near[Exp[-al[10.^3]], E^2/(16 10.^6), 10^-4]];
xx[g_, u_] := 2/Pi u EllipticE[1/(1 + g^2)]/Sqrt[g^2/(1 + g^2)];
check["x -> (U/hw)(1 + 1/(4 g^2)): ponderomotive shift of the gap",
  near[(xx[100., 1] - 1) 100^2, 1/4, 10^-3]];

(* Dawson function F(x) = exp(-x^2) int_0^x exp(y^2) dy, evaluated with Rybicki's sum *)
check["Dawson equation F' = 1 - 2 x F",
  zero[(D[Exp[-x^2] prim[x], x] /. prim'[x] -> Exp[x^2]) - (1 - 2 x Exp[-x^2] prim[x])]];
daw[x_] := Sum[Exp[-(x - 0.3 n)^2]/n, {n, -45, 45, 2}]/Sqrt[N[Pi]];
check["Dawson F(1) = 0.5380795069", near[daw[1.], 0.5380795069, 10^-8]];
check["Dawson F(5) = 0.1021340744", near[daw[5.], 0.1021340744, 10^-8]];

(* Rate at the intensities quoted by the article *)
hb = 1.054571817*10^-34; me = 9.1093837*10^-31; qe = 1.602176634*10^-19;
e0 = 8.8541878128*10^-12; cc = 299792458.; w0 = 2. Pi cc/(8*10^-7);
u = 9 qe; m = 0.64 me; n0 = 1.4533;
gam[int_] := w0 Sqrt[m u]/(qe Sqrt[2 int/(n0 cc e0)]);
xw[g_] := xx[g, u/(hb w0)];
series[g_, b_] := Sum[Exp[-n al[g]] daw[Sqrt[b (n + 2 (Floor[xw[g] + 1] - xw[g]))]], {n, 0, 25}];
rateg[g_, div_] := 2 w0/(9 Pi) (w0 m/(hb Sqrt[g^2/(1 + g^2)]))^1.5 Sqrt[Pi/(2 N[EllipticK[1/(1 + g^2)]])] *
  series[g, be[g, div]] Exp[-al[g] Floor[xw[g] + 1]]*10^-6;
rate[int_, div_] := rateg[gam[int], div];
check["gamma(3.5e13 W/cm2) = 1", near[gam[3.5*10^17], 1, 0.005]];
mpi[i_] := 9.6*10^-70 i^6 2.1*10^22;
check["W -> sigma6 I^6 rho_at (divisor 4)", near[rate[10.^14, 4], mpi[10.^10], 0.02]];
(* Exact limits and the built-in Dawson function: the Wolfram kernel only *)
If[StringFreeQ[$Version, "Mathics"],
  check["exact: beta -> 1", Limit[be[g, 4], g -> Infinity] === 1];
  check["exact: g^2 exp(-alpha) -> e^2/16", Limit[Exp[-al[g]] g^2, g -> Infinity] === E^2/16];
  check["exact: g^2 (x hw/U - 1) -> 1/4", Limit[(xx[g, 1] - 1) g^2, g -> Infinity] === 1/4];
  check["Rybicki sum = DawsonF on [1/4, 5]",
    And @@ Table[near[daw[N[y]], DawsonF[N[y]], 10^-8], {y, 1/4, 5, 1/4}]]];
Print["W/W_MPI at 1e10 W/cm2, divisor 2: ", rate[10.^14, 2]/mpi[10.^10]];
Print["W(3.5e13), divisor 4 and 2: ", rate[3.5*10^17, 4], "  ", rate[3.5*10^17, 2],
  "  (quoted: 1.6e32)"];
done[If[StringFreeQ[$Version, "Mathics"], 13, 9]];
