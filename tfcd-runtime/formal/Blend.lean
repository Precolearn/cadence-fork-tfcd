import Std

namespace TFCD

/-- The integer update follows the proportional component, even when rounding down. -/
theorem blendShare (paid mass after : Nat)
    (floor : (8 * 127 * paid + mass) * 16777216 < (after + 1) * (8 * 128 * mass)) :
    127 * paid * 16777216 ≤ 128 * mass * after := by
  rw [Nat.add_mul, Nat.add_mul after 1, Nat.one_mul, Nat.mul_left_comm after (8 * 128) mass] at floor
  rw [Nat.mul_assoc 128 mass after, Nat.mul_comm mass after]
  omega

theorem blendFloor (paid mass after : Nat)
    (floor : (8 * 127 * paid + mass) * 16777216 < (after + 1) * (8 * 128 * mass)) :
    16384 ≤ after := by
  by_cases h : 16384 ≤ after
  · exact h
  · have cap : after + 1 ≤ 16384 := by omega
    have forced := Nat.lt_of_lt_of_le floor (Nat.mul_le_mul_right (8 * 128 * mass) cap)
    rw [Nat.add_mul] at forced
    omega

/-- A nonempty finite run comparing a single expert to a mixture.
Weights sum to 2^24. p denotes the expert numerator scaled by 2^24
and q denotes the corresponding mixture numerator. -/
inductive BlendRun : Nat → Nat → Nat → Prop
  | last {w p q : Nat} (h : w * p ≤ 16777216 * q) : BlendRun w p q
  | extend {w u p q ps qs : Nat} (h : w * (127 * p) ≤ u * (128 * q))
      (next : BlendRun u ps qs) : BlendRun w ((127 * p) * ps) ((128 * q) * qs)

theorem blendExtend {w u p q ps qs : Nat}
    (rounded : (8 * 127 * (w * p) + q) * 16777216 < (u + 1) * (8 * 128 * q))
    (tail : BlendRun u ps qs) :
    BlendRun w ((127 * (16777216 * p)) * ps) ((128 * q) * qs) := by
  apply BlendRun.extend _ tail
  simpa only [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm] using
    blendShare (w * p) q u rounded

theorem blendAggregate {w p q : Nat} (r : BlendRun w p q) : w * p ≤ 16777216 * q := by
  induction r with
  | last h => exact h
  | @extend w u a b s t h _ ih =>
    calc
      w * (127 * a * s) = w * (127 * a) * s := (Nat.mul_assoc _ _ _).symm
      _ ≤ u * (128 * b) * s := Nat.mul_le_mul_right _ h
      _ = u * s * (128 * b) := by rw [Nat.mul_assoc, Nat.mul_comm (128 * b), Nat.mul_assoc]
      _ ≤ 16777216 * t * (128 * b) := Nat.mul_le_mul_right _ ih
      _ = 16777216 * (128 * b * t) := by rw [Nat.mul_assoc, Nat.mul_comm t]

/-- With equal initial weights, at most a factor eight in addition to the
    explicit 127/128 per update. This does not bound top-choice errors. -/
theorem blendEqual {p q : Nat} (r : BlendRun 2097152 p q) : p ≤ 8 * q := by
  have evidence := blendAggregate r
  omega

#print axioms blendShare
#print axioms blendFloor
#print axioms blendExtend
#print axioms blendAggregate
#print axioms blendEqual

end TFCD
