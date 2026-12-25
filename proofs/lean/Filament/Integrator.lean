/-!
# Time and space integrators
-/

namespace Filament

open Lean.Grind

section Strang
variable {R : Type} [Ring R]

/-- Strang splitting `e^{hA/2} e^{hB} e^{hA/2}` for operators that do not commute: the
`h` and `h²` coefficients are those of `e^{h(A+B)}`. Everything is multiplied by 8 so that
no division is needed. Order `h`: -/
theorem strang_order_one (A B : R) : (A + 2 * B + A) = 2 * (A + B) := by grind

/-- Order `h²`: `A²/8 + A²/4 + A²/8 + B²/2 + (AB + BA)/2 = (A + B)²/2`. -/
theorem strang_order_two (A B : R) :
    A * A + 2 * (A * A) + A * A + 4 * (B * B) + 4 * (A * B + B * A)
      = 4 * ((A + B) * (A + B)) := by grind

/-- Lie splitting `e^{hA} e^{hB}` leaves the commutator at order `h²`: freezing the plasma
during a step is first order only. -/
theorem lie_defect (A B : R) :
    A * A + B * B + 2 * (A * B) - (A + B) * (A + B) = A * B - B * A := by grind

end Strang

section Embedded
variable {K : Type} [Field K] [IsCharP K 0]

/-- ERK4(3) in the interaction picture (Balac & Mahé): the error estimate used for the step
control is `u₄ - u₃ = (h/10)(k₄ - k₅)`. -/
theorem embedded_error (r h k4 k5 : K) :
    (r + h / 6 * k4) - (r + h / 30 * (2 * k4 + 3 * k5)) = h / 10 * (k4 - k5) := by
  grind

/-- RK4 on `u' = λu` reproduces the exponential up to `(λh)⁴/24`. -/
theorem rk4_stability (x : K) :
    let k1 := x
    let k2 := x * (1 + k1 / 2)
    let k3 := x * (1 + k2 / 2)
    let k4 := x * (1 + k3)
    1 + (k1 + 2 * k2 + 2 * k3 + k4) / 6 = 1 + x + x ^ 2 / 2 + x ^ 3 / 6 + x ^ 4 / 24 := by
  grind

end Embedded

end Filament
