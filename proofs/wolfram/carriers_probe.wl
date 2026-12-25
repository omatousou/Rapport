(* Exact exchange step, relaxation, probe index, Abel weights, holography. *)
Get["check.wl"];

(* source' = -(w + b target) source, target' = +(same) *)
tot = a0 + t0;
qq = Exp[-(w + b tot) tau];
src = a0 qq (w + b tot)/(w + b t0 + b a0 qq);
tgt = tot - src;
check["exchange: ODE", zero[D[src, tau] + (w + b tgt) src]];
check["exchange: initial value", zero[(src /. tau -> 0) - a0]];
check["exchange: target written without cancellation",
  zero[tgt - (t0 + a0 (w + b t0) (1 - qq)/(w + b t0 + b a0 qq))]];

(* e' = -p e, s' = p e - r s *)
ee = e0 Exp[-p tau];
ss = s0 Exp[-r tau] + e0 p (Exp[-r tau] - Exp[-p tau])/(p - r);
check["relaxation: ODE", zero[D[ss, tau] - p ee + r ss]];
check["relaxation: initial value", zero[(ss /. tau -> 0) - s0]];

(* Drude index at first order: dn = -N/(2 n0 Nc) *)
drude = Sqrt[n0^2 - eta] /. eta -> 0;
check["d sqrt(n0^2 - N/Nc)/dN at 0 = -1/(2 n0 Nc)",
  zero[(D[Sqrt[n0^2 - nn/nc], nn] /. nn -> 0) + 1/(2 Sqrt[n0^2] nc)]];
check["collisions multiply Re(eps) by w^2/(w^2 + g^2)",
  zero[ComplexExpand[Re[1/(w1^2 + I w1 g1)]] - 1/(w1^2 + g1^2)]];

(* Plateau over trough, Table II of [Ma97], probe 515 nm = 2.4075 eV *)
wp = 2.4075; gep = 1.5*10^15*6.582119569*10^-16;
line[en_, f_, ga_] := f (en^2 - wp^2)/((en^2 - wp^2)^2 + wp^2 ga^2);
stesum = line[5.2, 0.4, 1.5] + line[4.2, 0.15, 1.0];
free = 1/0.5/(wp^2 + gep^2);
Print["plateau/trough at full trapping, 515 nm: ", -stesum/free];

(* Abel weights on one linear segment *)
s = Sqrt[r^2 - x^2];
check["int r/s = s", zero[D[s, r] - r/s]];
check["int r^2/s = (r s + x^2 log(r + s))/2",
  zero[D[(r s + x^2 Log[r + s])/2, r] - r^2/s]];

(* Interferogram: two waves of intensities i1, i2 *)
check["|E1 + E2|^2 = i1 + i2 + 2 sqrt(i1 i2) cos(phi)",
  zero[ComplexExpand[(a1 + a2 Exp[I ph]) (a1 + a2 Exp[-I ph])] - (a1^2 + a2^2 + 2 a1 a2 Cos[ph])]];
check["cos^2(pi f x) oscillates at f, not f/2 (sampled)",
  And @@ Table[near[Cos[N[th]]^2, (1 + Cos[2. th])/2, 10^-12], {th, 1/10, 3, 1/5}]];
Print["failures: ", failures];
