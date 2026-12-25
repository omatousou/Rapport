/-!
# Algebra of the propagation equation

`k(ω) = k + k'Ω + L`, `kU = k + k'Ω`. Reference: Couairon 2005 Eq. (2),
Couairon & Mysyrowicz 2007 Eq. (47).
-/

namespace Filament

open Lean.Grind

section Linear
variable {K : Type} [Field K] [IsCharP K 0]

omit [IsCharP K 0] in
/-- Nothing is neglected in `L`: the square of the full dispersion relation. In
particular `k'²Ω²` is not a small term, it is inside `(kU)²`. -/
theorem dispersion_square (k k₁ Ω L : K) :
    (k + k₁ * Ω + L) ^ 2 = (k + k₁ * Ω) ^ 2 + 2 * (k + k₁ * Ω) * L + L ^ 2 := by
  grind

/-- [C05] Eq. (2) and [CM07] Eq. (47) are the same operator:
`(U + L/2k) L / U = (k(ω)² - k²U²)/(2kU)`. -/
theorem linear_operator_forms (k U L : K) (hk : k ≠ 0) (hU : U ≠ 0) :
    (U + L / (2 * k)) * L / U = ((k * U + L) ^ 2 - (k * U) ^ 2) / (2 * k * U) := by
  grind

/-- The exponent used by the solver. -/
theorem linear_operator_solver (k U L : K) (hk : k ≠ 0) (hU : U ≠ 0) :
    (U + L / (2 * k)) * L / U = L + L ^ 2 / (2 * k * U) := by
  grind

end Linear

section Coefficients
variable {K : Type} [Field K] [IsCharP K 0]

/-- SI to intensity units, Kerr term. `χ = (4/3)ε₀ c n₀² n₂`, `I = n₀ c ε₀ |E|²/2`,
`k = n₀ω/c`: `3ω²χ/(8kc²) |E|² = (ω/c) n₂ I`. The `3/4` of a real field and the `1/2`
of the intensity require `E = ½(𝓔 e^{…} + c.c.)`. -/
theorem kerr_coefficient (ε c n₀ n₂ ω E2 : K) (hc : c ≠ 0) (hn : n₀ ≠ 0) (hω : ω ≠ 0)
    :
    3 * ω ^ 2 * (4 / 3 * ε * c * n₀ ^ 2 * n₂) / (8 * (n₀ * ω / c) * c ^ 2) * E2
      = ω / c * n₂ * (n₀ * c * ε * E2 / 2) := by
  grind

/-- With `E = 𝓔 e^{…} + c.c.` instead, `I = 2 n₀ c ε₀ |E|²` and the cubic source is
`3χ|E|²E`: same `n₂I`, four times larger in both, so the two conventions must not be mixed. -/
theorem kerr_coefficient_full_cc (ε c n₀ n₂ ω E2 : K) (hc : c ≠ 0) (hn : n₀ ≠ 0) (hω : ω ≠ 0)
    :
    3 * ω ^ 2 * (4 / 3 * ε * c * n₀ ^ 2 * n₂) / (2 * (n₀ * ω / c) * c ^ 2) * E2
      = ω / c * n₂ * (2 * n₀ * c * ε * E2) := by
  grind

/-- Drude cross-section of [C05] Eq. (5) against the critical density `ρ_c = ε₀mω²/e²`:
both forms carry the same factor `F = ωτ/(1+ω²τ²)`, so `σ = k₀F/(n₀ρ_c)`, [CM07] Eq. (46). -/
theorem drude_cross_section (q ε m c n₀ ω F : K) (hq : q ≠ 0) (hε : ε ≠ 0) (hm : m ≠ 0)
    (hc : c ≠ 0) (hn : n₀ ≠ 0) (hω : ω ≠ 0) :
    (n₀ * ω / c) * q ^ 2 / (n₀ ^ 2 * ω ^ 2 * ε * m) * F
      = ω / c / (n₀ * (ε * m * ω ^ 2 / q ^ 2)) * F := by
  grind

/-- Photo-ionisation loss: `𝓔 → -(WU/2I)𝓔` removes exactly `W U` from the intensity. -/
theorem ionisation_loss (W U I : K) (hI : I ≠ 0) :
    2 * (-(W * U / (2 * I))) * I = -(W * U) := by
  grind

omit [IsCharP K 0] in
/-- `T²` of a product with `T = 1 + x`. -/
theorem shock_square (x : K) : (1 + x) ^ 2 = 1 + 2 * x + x ^ 2 := by grind

end Coefficients

section Shock

/-- A commutative ring with a derivation: enough for the shock velocity. -/
class Derivation (R : Type) [CommRing R] (D : R → R) : Prop where
  add : ∀ a b, D (a + b) = D a + D b
  mul : ∀ a b, D (a * b) = a * D b + b * D a

/-- For `∂z𝓔 = -(n₂/c) ∂t(I𝓔)` with `I = 𝓔 𝓔̄`:
`∂z I = -(n₂/c)[𝓔̄ ∂t(I𝓔) + 𝓔 ∂t(I𝓔̄)] = -(3 n₂ I/c) ∂t I`.
The crest is delayed at speed `3n₂I/c`: the shock is on the trailing edge. -/
theorem shock_velocity {R : Type} [CommRing R] (D : R → R) [Derivation R D] (e e' : R) :
    e' * D (e * e' * e) + e * D (e * e' * e') = 3 * (e * e') * D (e * e') := by
  have h := Derivation.mul (D := D)
  rw [h (e * e') e, h (e * e') e', h e e']
  grind

/-- Energy is conserved by the shock term: its time integrand is an exact derivative,
`3 I ∂t I = (3/2) ∂t(I²)`. -/
theorem shock_conserves_energy {R : Type} [CommRing R] (D : R → R) [Derivation R D] (I : R) :
    2 * (3 * I * D I) = 3 * D (I * I) := by
  rw [Derivation.mul (D := D) I I]; grind

end Shock

end Filament
