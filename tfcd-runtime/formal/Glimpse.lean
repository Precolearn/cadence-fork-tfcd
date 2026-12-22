import Std

namespace TFCD

/-- Counting trees may stop only at a strict lead over every possible final rival. -/
theorem glimpseLead (lead rival rest a b : Nat)
    (ha : lead ≤ a) (hb : b ≤ rival + rest) (gap : rival + rest < lead) :
    b < a := by omega

/-- Accounting for an omitted test overestimates all possible rivals. -/
theorem glimpsePartial (actual lower upper : Nat → Nat) (word : Nat)
    (low : ∀ i, lower i ≤ actual i) (high : ∀ i, actual i ≤ upper i)
    (gap : ∀ i, i ≠ word → upper i < lower word) :
    ∀ i, i ≠ word → actual i < actual word := by
  intro i different
  exact Nat.lt_of_le_of_lt (high i) (Nat.lt_of_lt_of_le (gap i different) (low word))

/-- Undo the division by the reference. The saturated endpoint is handled separately. -/
theorem glimpseNormalize (v scale t : Nat) (pos : 0 < scale) (small : t < 69172) :
    min 69172 (v*512 / scale) ≤ t ↔ v ≤ ((t+1)*scale - 1)/512 := by
  have h := Nat.div_lt_iff_lt_mul (x := v*512) (y := t+1) pos
  have h₂ := Nat.le_div_iff_mul_le (x := v) (y := (t+1)*scale-1) (by decide : 0 < 512)
  have h₃ : 0 < (t+1)*scale := Nat.mul_pos (by omega) pos
  rw [h₂]
  have eq : min 69172 (v*512/scale) ≤ t ↔ v*512/scale < t+1 := by omega
  rw [eq,h]
  omega

/-- Replacing a rounded root by a strict threshold on its unreduced sum. -/
theorem glimpseSquare (v n d t : Nat)
    (lower : v*v*d ≤ n) (upper : n < (v+1)*(v+1)*d) :
    v ≤ t ↔ n < (t+1)*(t+1)*d := by
  constructor
  · intro h
    have step := Nat.succ_le_succ h
    exact Nat.lt_of_lt_of_le upper (Nat.mul_le_mul_right d (Nat.mul_le_mul step step))
  · intro h
    by_cases bad : t < v
    case neg => omega
    have step : t+1 ≤ v := by omega
    have bound := Nat.mul_le_mul_right d (Nat.mul_le_mul step step)
    omega

private def ss : List Int → Int
  | [] => 0
  | x :: xs => x*x + ss xs

private def vs : List Int → Int
  | [] => 0
  | x :: xs => x + vs xs

private theorem nonnegSquare (a : Int) : 0 ≤ a*a := by
  rcases Int.le_total 0 a with pos|neg
  · exact Int.mul_nonneg pos pos
  · have h : 0 ≤ -a := by omega
    have := Int.mul_nonneg h h
    grind

private theorem spreadLower (xs : List Int) (m : Int) :
    0 ≤ 625*ss xs - 50*m*vs xs + (xs.length:Int)*m*m := by
  induction xs with
  | nil => simp [ss,vs]
  | cons x tail ih =>
    have := nonnegSquare (25*x-m)
    simp only [ss,vs,List.length_cons, Int.natCast_add,Int.natCast_one]
    grind

private theorem spreadUpper (xs : List Int) (r : Int)
    (inside : ∀ x ∈ xs, 0 ≤ x ∧ x ≤ r) :
    ss xs ≤ r*vs xs := by
  induction xs with
  | nil => simp [ss,vs]
  | cons x tail ih =>
    have h := inside x (by simp)
    have other := ih (by intro a b; exact inside a (by simp [b]))
    have piece := Int.mul_le_mul_of_nonneg_right h.2 h.1
    simp only [ss,vs]
    grind

/-- Subtract the minimum length and put the two extremes first, leaving 23 entries.
    The statistic is 25 times the sum of squares minus the square of the sum. -/
theorem glimpseRange (xs : List Int) (r : Int) (count : xs.length = 23)
    (inside : ∀ x ∈ xs, 0 ≤ x ∧ x ≤ r) :
    let s := r + vs xs
    let d := 25*(r*r + ss xs) - s*s
    25*r*r ≤ 2*d ∧ 4*d ≤ 625*r*r := by
  have lower := spreadLower xs (r+vs xs)
  rw [count] at lower
  change 0 ≤ 625*ss xs - 50*(r+vs xs)*vs xs + 23*(r+vs xs)*(r+vs xs) at lower
  have upper := spreadUpper xs r inside
  have aux := nonnegSquare (25*r-2*(r+vs xs))
  dsimp
  grind

/-- The bounds give exact decisions only on the specified sides of the cutoff. -/
theorem glimpseShortcut (r d c : Int) (lo : 25*r*r ≤ 2*d) (hi : 4*d ≤ 625*r*r) :
    (2*c ≤ 25*r*r → ¬d < c) ∧ (625*r*r < 4*c → d < c) := by omega

#print axioms TFCD.glimpseLead
#print axioms TFCD.glimpsePartial
#print axioms TFCD.glimpseNormalize
#print axioms TFCD.glimpseSquare
#print axioms TFCD.glimpseRange
#print axioms TFCD.glimpseShortcut
end TFCD
