/-!
# Rate equations: conservation, positivity, exact exchange step

`g + e + s = 1`: intact, free, trapped fractions of the SiO₂ units.
-/

namespace Filament

open Lean.Grind

variable {K : Type} [Field K]

/-- Mao et al. 2004: trapping and re-ionisation cancel in `N + N_STE`. -/
theorem mao_total (a I N Ns σ τ R : K) :
    (a * I * N + σ - N / τ + R * Ns) + (N / τ - R * Ns) = a * I * N + σ := by
  grind

/-- The three populations of the solver keep `g + e + s` constant. -/
theorem sites_conserved (P R trap back g e s : K) :
    (-(P * g) + back * s) + (P * g + R * s - trap * e) + (trap * e - R * s - back * s) = 0 := by
  grind

/-- One exchange step of `carriers._excite`. `q = exp(-(w + bT)dt)`, `T = a + t`. -/
def exciteSource (a t w b q : K) : K := a * q * (w + b * t + b * a) / (w + b * t + b * a * q)
def exciteTarget (a t w b q : K) : K := t + a * (w + b * t) * (1 - q) / (w + b * t + b * a * q)

theorem excite_conserves (a t w b q : K) (h : w + b * t + b * a * q ≠ 0) :
    exciteSource a t w b q + exciteTarget a t w b q = a + t := by
  unfold exciteSource exciteTarget; grind

/-- `a/(w + b t)` is multiplied by `q`: this is the exact flow of
`a' = -(w + b t)a, t' = (w + b t)a`, for which `d/dτ [a/(w+bt)] = -(w + bT) a/(w+bt)`
(next theorem). -/
theorem excite_exact (a t w b q : K) (h : w + b * t + b * a * q ≠ 0) (h0 : w + b * t ≠ 0) :
    exciteSource a t w b q
      = q * (a / (w + b * t)) * (w + b * exciteTarget a t w b q) := by
  unfold exciteSource exciteTarget; grind

/-- Quotient rule for the invariant: with `u = w + b t`, `a' = -u a`, `u' = b u a`,
`a' u - a u' = -(w + b(a+t)) a u`. -/
theorem excite_rate (a t w b : K) :
    (-(w + b * t) * a) * (w + b * t) - a * (b * ((w + b * t) * a))
      = -(w + b * (a + t)) * a * (w + b * t) := by
  grind

variable [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]

theorem mul_nonneg' {a b : K} (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a * b :=
  OrderedRing.mul_nonneg ha hb

/-- Sites are never over-filled: at `g = 0` the free + trapped total cannot grow. -/
theorem full_is_a_ceiling (P back s : K) (hb : 0 ≤ back) (hs : 0 ≤ s) :
    P * 0 - back * s ≤ 0 := by
  have := mul_nonneg' hb hs
  grind

/-- The original kernel used the depletion `1 - e` instead of `1 - e - s`. With every site
trapped (`e = 0`, `s = 1`, no decay) its total still grows at the rate `W > 0`: this is why it
needed a clamp. -/
theorem original_depletion_overfills (W back : K) (hW : 0 < W) (hb : back = 0) :
    0 < W * (1 - 0) - back * 1 := by
  grind

end Filament
