/-!
# Off-axis holography: separation of the diffraction orders

The zero order (autocorrelation of the object) fills a disk of radius `2r`, the first order a
disk of radius `r` around the carrier `ν`. Along the line joining the centres they are the
intervals `[-2r, 2r]` and `[ν - r, ν + r]`. Khare, Eq. (14.6): `ν ≥ 3r`.
-/

namespace Filament

open Lean.Grind

variable {K : Type} [Field K] [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K]
  [OrderedRing K]

/-- `ν ≥ 3r` is sufficient (open disks)... -/
theorem orders_separated {ν r x : K} (h : 3 * r ≤ ν) : ¬ (x < 2 * r ∧ ν - r < x) := by
  grind

/-- ...and necessary: below it, some frequency belongs to both orders. -/
theorem orders_overlap {ν r : K} (hr : 0 < r) (h : ν < 3 * r) (hν : r ≤ ν) :
    ∃ x, -(2 * r) < x ∧ x < 2 * r ∧ ν - r < x ∧ x < ν + r :=
  ⟨(ν - r + 2 * r) / 2, by grind, by grind, by grind, by grind⟩

/-- The condition of the report, `ν > √3 r`, allows overlap: any `s` with `s² = 3`, `s ≥ 0`
satisfies `s < 2`, so `ν = 2r` passes the test and violates `ν ≥ 3r`. -/
theorem sqrt3_not_enough {s r : K} (hs : s * s = 3) (h0 : 0 ≤ s) (hr : 0 < r) :
    s < 2 ∧ 2 * r < 3 * r := by
  refine ⟨?_, by grind⟩
  by_cases h : s < 2
  · exact h
  · have h2 : 0 ≤ s - 2 := by grind
    have := OrderedRing.mul_nonneg h2 h2
    have := OrderedRing.mul_nonneg h2 h0
    grind

end Filament
