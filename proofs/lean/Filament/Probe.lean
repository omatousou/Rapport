/-!
# What the probe reads

Per trapped electron the dielectric constant changes by `P·S - χ/N`: `P = e²/(ε₀m)`,
`S = Σ f_j/(ω_j² - ω²)` for the bound lines, `χ = n₀² - 1`, `N` the number of valence
oscillators per unit volume.
-/

namespace Filament

open Lean.Grind

variable {K : Type} [Field K] [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K]
  [OrderedRing K]

/-- After complete trapping the phase plateau over the free-carrier trough does not depend on
the density `n`: `(P S n)/(-(P/(m ω²)) n) = -m ω² S`. -/
theorem plateau_over_trough (P S m w2 n : K) (hP : P ≠ 0) (hm : m ≠ 0) (hw : w2 ≠ 0)
    (hn : n ≠ 0) : (P * S * n) / (-(P / (m * w2)) * n) = -(m * w2 * S) := by
  grind

/-- The plateau is positive iff the bound lines beat the removed valence oscillator: counting
SiO₂ units instead of valence electrons (`N` eight times too small) flips its sign. -/
theorem plateau_positive_iff (PS q : K) : 0 < PS - q ↔ q < PS := by grind

omit [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] in
/-- Imaging in glass: the measured phase carries `η - n₀`, not `η - 1`. -/
theorem phase_reference (k η n₀ L : K) : k * η * L - k * n₀ * L = k * (η - n₀) * L := by grind

end Filament
