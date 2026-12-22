import Std

namespace TFCD

/-- A single integer update. a and b are the weighted contributions of
    the two forecasters for the outcome that has just arrived. -/
def analogGate (a b : Nat) := (16777214 * a) / (a + b) + 1

theorem analogLoan (a b : Nat) (positive : 0 < a + b) :
    16777214 * a ≤ analogGate a b * (a + b) := by
  have strict := (Nat.div_lt_iff_lt_mul positive).mp
    (Nat.lt_succ_self ((16777214 * a) / (a + b)))
  exact Nat.le_of_lt strict

theorem analogRange (a b : Nat) (positive : 0 < a + b) :
    0 < analogGate a b ∧ analogGate a b < 16777216 := by
  have hr := Nat.mul_le_mul_left 16777214 (Nat.le_add_right a b)
  have hs : 16777214 * a < 16777215 * (a + b) := by
    rw [show 16777215 = 16777214 + 1 from rfl, Nat.add_mul, Nat.one_mul]
    omega
  have hb := (Nat.div_lt_iff_lt_mul positive).mpr hs
  exact ⟨Nat.succ_pos _, Nat.succ_lt_succ hb⟩

theorem analogLocal (a b : Nat) :
    16777214 * b ≤ (16777216 - analogGate a b) * (a + b) := by
  have hu := Nat.div_mul_le_self (16777214 * a) (a+b)
  have hw : analogGate a b * (a+b) ≤ 16777214 * a + (a+b) := by
    unfold analogGate
    rw [Nat.add_mul, Nat.one_mul]
    omega
  have hx := Nat.add_le_add_left hw (16777214 * b)
  rw [Nat.sub_mul]
  simp only [Nat.mul_add] at hx ⊢
  omega

/-- For an arbitrary branch, w is its current weight, p its product of
    conditional numerators, q the product of mixture numerators. The
    explicit scale accounts for integer rounding on each transition. -/
inductive AnalogyRun : Nat → Nat → Nat → Prop
  | last {w p q : Nat} (h : w * p ≤ q) : AnalogyRun w p q
  | step {w v p q ps qs : Nat} (h : w * (16777214 * p) ≤ v * q)
      (rest : AnalogyRun v ps qs) : AnalogyRun w ((16777214 * p) * ps) (q * qs)

theorem analogLoanStep {w p b ps qs : Nat} (pos : 0 < w * p + b)
    (r : AnalogyRun (analogGate (w * p) b) ps qs) :
    AnalogyRun w ((16777214 * p) * ps) ((w * p + b) * qs) := by
  apply AnalogyRun.step _ r
  rw [Nat.mul_left_comm]
  exact analogLoan (w * p) b pos

theorem analogLocalStep {w p a ps qs : Nat}
    (r : AnalogyRun (16777216 - analogGate a (w * p)) ps qs) :
    AnalogyRun w ((16777214 * p) * ps) ((a + w * p) * qs) := by
  apply AnalogyRun.step _ r
  rw [Nat.mul_left_comm]
  exact analogLocal a (w * p)

theorem analogRun {w p q : Nat} (run : AnalogyRun w p q) :
    w * p ≤ q := by
  induction run with
  | last h => exact h
  | @step w v a b ps qs h _ ih =>
    calc
      w * (16777214 * a * ps) = w * (16777214 * a) * ps := (Nat.mul_assoc _ _ _).symm
      _ ≤ v * b * ps := Nat.mul_le_mul_right _ h
      _ = b * (v * ps) := by rw [Nat.mul_comm v b, Nat.mul_assoc]
      _ ≤ b * qs := Nat.mul_le_mul_left _ ih

theorem analogBoth {p q : Nat} (r : AnalogyRun 8388608 p q) :
    16777216 * p ≤ 2 * q := by
  have claim := analogRun r
  omega

#print axioms analogLoan
#print axioms analogRange
#print axioms analogLocal
#print axioms analogLoanStep
#print axioms analogLocalStep
#print axioms analogRun
#print axioms analogBoth

end TFCD
