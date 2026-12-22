import Std

/- Fixed-source rational distance envelopes. A row has two outgoing weights.
   Feedback is one quarter of the transpose. Bounds on the two activations
   are assumptions. Nothing below treats floating-point operations as exact. -/
namespace TFCD
namespace Reserve

theorem square (a : Rat) : 0 ≤ a*a := by
  rcases (Rat.le_total (a := 0) (b := a)) with h | h
  · exact Rat.mul_nonneg h h
  · have u : 0 ≤ -a := by grind
    have := Rat.mul_nonneg u u
    grind

variable {α : Type}

def inner (f g : α → Rat) : List α → Rat
  | [] => 0
  | a :: as => f a * g a + inner f g as

theorem nonneg (f : α → Rat) (cells : List α) : 0 ≤ inner f f cells := by
  induction cells with
  | nil => simp [inner]
  | cons i cells ih =>
    rw [inner]
    exact Rat.add_nonneg (square (f i)) ih

theorem nullInner (f g : α → Rat) (cells : List α) (hz : inner g g cells = 0) :
    inner f g cells = 0 := by
  induction cells with
  | nil => simp [inner]
  | cons i cells ih =>
    rw [inner] at hz ⊢
    have u := nonneg g cells
    have v := square (g i)
    have d := ih (by grind)
    have e : g i * g i = 0 := by grind
    have ge : g i = 0 := by
      rcases (Rat.le_total (a := 0) (b := g i)) with h | h
      · by_cases h0 : g i = 0
        · exact h0
        have pos : 0 < g i := by grind
        have := Rat.mul_pos pos pos
        grind
      · by_cases h0 : g i = 0
        · exact h0
        have pos : 0 < -g i := by grind
        have := Rat.mul_pos pos pos
        grind
    rw [ge, d]
    grind

theorem positiveForm (f g : α → Rat) (a b : Rat) (cells : List α) :
    0 ≤ a*a*inner f f cells - 2*a*b*inner f g cells + b*b*inner g g cells := by
  induction cells with
  | nil => simp only [inner]; grind
  | cons i cells ih =>
    have u := square (a*f i-b*g i)
    simp only [inner]
    grind

theorem cauchy (f g : α → Rat) (cells : List α) :
    inner f g cells * inner f g cells ≤ inner f f cells * inner g g cells := by
  have en := nonneg g cells
  by_cases h : inner g g cells = 0
  · rw [nullInner f g cells h, h]
    simp
  · have pos : 0 < inner g g cells := by grind
    apply Rat.le_of_mul_le_mul_right _ pos
    have := positiveForm f g (inner g g cells) (inner f g cells) cells
    grind

def coeff (u v : α → Rat) (cells : List α) := inner u u cells + inner v v cells

theorem sumReturn (u v h : α → Rat) (cells : List α) (bound : Rat)
    (row : ∀ i ∈ cells, 256*h i*h i ≤ (u i*u i + v i*v i)*bound) :
    256*inner h h cells ≤ coeff u v cells * bound := by
  unfold coeff
  induction cells with
  | nil => simp only [inner]; grind
  | cons i cells ih =>
    have one := row i (by simp)
    have more := ih (by intro j hj; exact row j (by simp [hj]))
    simp only [inner]
    grind

end Reserve
open Reserve


/-- A programmed direction with a disconnected second latch contributes nothing,
    regardless of the current hidden response. -/
theorem dormantLatch {α : Type} (a p h : α → Rat) (xs : List α) :
    inner (fun i => a i * 0 * p i) h xs = 0 := by
  induction xs with
  | nil => rfl
  | cons i xs ih => rw [inner, ih]; grind

/-- The hidden row receives a quarter-strength feedback and a half-Lipschitz
    activation. The motor activation has a separate half-Lipschitz bound. -/
theorem dormantContact {u v x y h d : Rat}
    (motor : 4 * (x*x+y*y) ≤ d) (link : 64*h*h ≤ (u*x+v*y)*(u*x+v*y)) :
    256*h*h ≤ (u*u+v*v)*d := by
  have w : 0 ≤ u*u+v*v := Rat.add_nonneg (square u) (square v)
  have prod := Rat.mul_le_mul_of_nonneg_left motor w
  have jac := square (u*y-v*x)
  grind

/-- Two outputs and any finite number of active hidden cells. d is a bound
    on squared input displacement. No relation between the rows is assumed. -/
theorem dormantMotor {α : Type} (u v h : α → Rat) (cells : List α)
    {x y d : Rat} (motor : 4 * (x*x+y*y) ≤ d)
    (link : ∀ i ∈ cells, 64*h i*h i ≤ (u i*x+v i*y)*(u i*x+v i*y)) :
    256*(inner u h cells * inner u h cells + inner v h cells * inner v h cells) ≤
        coeff u v cells * coeff u v cells * d := by
  have step := sumReturn u v h cells d (fun i hi => dormantContact motor (link i hi))
  have w : 0 ≤ coeff u v cells := Rat.add_nonneg (nonneg u cells) (nonneg v cells)
  have a := cauchy u h cells
  have b := cauchy v h cells
  have c := Rat.mul_le_mul_of_nonneg_left step w
  unfold coeff at *
  grind

/-- Every candidate uses the same Frobenius budget, 3 squared.
    The resulting norm rate is at most 9/16, below 0.66. -/
theorem dormantCap {m d w : Rat} (hd : 0 ≤ d) (hw : 0 ≤ w) (limit : w ≤ 9)
    (result : 256*m ≤ w*w*d) : m ≤ (9/16)*(9/16)*d := by
  have hs : w*w ≤ 81 := by
    have := Rat.mul_le_mul_of_nonneg_left limit hw
    grind
  have := Rat.mul_le_mul_of_nonneg_right hs hd
  grind

#print axioms TFCD.dormantLatch
#print axioms TFCD.dormantContact
#print axioms TFCD.dormantMotor
#print axioms TFCD.dormantCap
end TFCD
