(* Shared helper: check[name, statement] prints OK/FAIL and counts failures. *)
failures = 0;
check[name_, statement_] := Module[{ok = TrueQ[statement]},
  If[!ok, failures = failures + 1];
  Print[If[ok, "OK    ", "FAIL  "], name]];
zero[expr_] := Simplify[Together[expr]] === 0;
near[a_, b_, rel_] := Abs[N[a] - N[b]] <= rel*Abs[N[b]];
