import Std

namespace TFCD

def renewal {α : Type} [DecidableEq α] (a b : α) : Nat := if a = b then 0 else 2

-- The minimizing predecessor is either the same world, or a previous minimum.
theorem bestPredecessor {α : Type} [DecidableEq α] (c : α → Nat)
    (x j : α) (least : ∀ y, c j ≤ c y) :
    (∀ y, min (c x) (c j + 2) ≤ c y + renewal y x) ∧
    (∃ y, min (c x) (c j + 2) = c y + renewal y x) := by
  constructor
  · intro y
    have h := least y
    by_cases e : y = x
    · subst y
      simp [renewal]
      exact Nat.min_le_left _ _
    · simp [renewal, e]
      omega
  · by_cases b : c x ≤ c j + 2
    · exact ⟨x, by simp [renewal, Nat.min_eq_left b]⟩
    · have ne : j ≠ x := by
        intro e
        subst j
        omega
      exact ⟨j, by simp [renewal, ne, Nat.min_eq_right (by omega : c j + 2 ≤ c x)]⟩

def capTwo (x floor : Nat) : Nat := min (x - floor) 2

-- minNow is the new minimum relative to the old one, restricted to visible worlds.
theorem normalizedRenewal (x floor loss minNow : Nat) (above : floor ≤ x) :
    capTwo (min x (floor + 2) + loss) (floor + minNow) =
      capTwo (capTwo x floor + loss) minNow := by
  unfold capTwo
  omega

theorem bestLevel (x f : Nat) (minimum : f ≤ x) : capTwo x f = 0 ↔ x = f := by
  unfold capTwo
  omega

theorem nextLevel (x f : Nat) : capTwo x f = 1 ↔ x = f + 1 := by
  unfold capTwo
  omega

theorem omittedLevel (x f : Nat) : capTwo x f = 2 ↔ f + 2 ≤ x := by
  unfold capTwo
  omega

-- One wrong reward cannot break this lead. Both worlds must be admissible.
theorem isolatedFault (better other floor x y : Nat)
    (lead : better = floor) (gap : floor + 2 ≤ other) (one : x ≤ 1) :
    min better (floor + 2) + x < min other (floor + 2) + y := by
  omega

-- If the same bijective recoding really recurs, the hypothesized next value is exact.
theorem repeatSubstitution {A B : Type} (old current : A → B)
    (back : B → A) (step : B → B) (inverse : ∀ b, old (back b) = b)
    (first : ∀ a, current a = step (old a)) (slot : A) :
    current (back (current slot)) = step (current slot) := by
  rw [first (back (current slot)), inverse]

theorem repeatFlip (a delta : Bool) : ((a ^^ delta) ^^ delta) = a := by
  cases a <;> cases delta <;> rfl

end TFCD

#print axioms TFCD.bestPredecessor
#print axioms TFCD.normalizedRenewal
#print axioms TFCD.bestLevel
#print axioms TFCD.nextLevel
#print axioms TFCD.omittedLevel
#print axioms TFCD.isolatedFault
#print axioms TFCD.repeatSubstitution
#print axioms TFCD.repeatFlip
