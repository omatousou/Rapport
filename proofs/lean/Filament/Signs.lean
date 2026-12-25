/-!
# Sign of the plasma term in Couairon et al. 2005, Eqs. (2) and (4)

`Û ∂z E = i[...]E + N(E)`. Printed with a global `i` in front of `N`, the plasma term
`-(σ/2)(1 + iω₀τ_c)ρE` amplifies the pulse. The loss rate of `|E|²` is `-2 Re(...)`.
-/

namespace Filament

open Lean.Grind

/-- Complex numbers over an ordered field: core Lean has none. -/
structure Cx (K : Type) where
  re : K
  im : K

namespace Cx
variable {K : Type} [Field K]

def mul (a b : Cx K) : Cx K := ⟨a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re⟩
def I : Cx K := ⟨0, 1⟩
def scale (s : K) (a : Cx K) : Cx K := ⟨s * a.re, s * a.im⟩

end Cx

variable {K : Type} [Field K]

/-- `-(σ/2)(1 + i w)` with `w = ω₀ τ_c`. -/
def plasma (σ w : K) : Cx K := Cx.scale (-(σ / 2)) ⟨1, w⟩

theorem plasma_correct (σ w : K) : (plasma σ w).re = -(σ / 2) := by
  simp only [plasma, Cx.scale]; grind

theorem plasma_correct_defocuses (σ w : K) : (plasma σ w).im = -(σ * w / 2) := by
  simp only [plasma, Cx.scale]; grind

/-- Read literally (`i N`), the real part is `+σ w / 2`. -/
theorem plasma_printed (σ w : K) : (Cx.mul Cx.I (plasma σ w)).re = σ * w / 2 := by
  simp only [plasma, Cx.scale, Cx.mul, Cx.I]; grind

variable [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]

theorem half_pos {a : K} (h : 0 < a) : 0 < a / 2 := by grind

/-- The printed sign makes the plasma a gain medium. -/
theorem printed_sign_amplifies {σ w : K} (hσ : 0 < σ) (hw : 0 < w) :
    0 < (Cx.mul Cx.I (plasma σ w)).re := by
  rw [plasma_printed]
  exact half_pos (OrderedRing.mul_pos hσ hw)

theorem correct_sign_absorbs {σ w : K} (hσ : 0 < σ) : (plasma σ w).re < 0 := by
  rw [plasma_correct]; grind

end Filament
