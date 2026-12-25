(* check[name, statement] prints OK/FAIL. done[n] fails if fewer than n checks ran: a statement the
   kernel gives up on would otherwise vanish from the output without being counted. *)
$IterationLimit = 10^6;      (* Mathics stops at 4096 inside nested sums *)
failures = 0; ran = 0;
check[name_, statement_] := Module[{ok = TrueQ[statement]},
  ran = ran + 1;
  If[!ok, failures = failures + 1];
  Print[If[ok, "OK    ", "FAIL  "], name]];
zero[expr_] := Simplify[Together[expr]] === 0;
near[a_, b_, rel_] := Abs[N[a] - N[b]] <= rel*Abs[N[b]];
done[n_] := (If[ran != n, failures = failures + 1; Print["FAIL  ", ran, " checks ran, ", n, " expected"]];
  Print["failures: ", failures]);
