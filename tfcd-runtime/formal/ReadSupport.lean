import Std
namespace TFCD

-- Scale finite ballot weights to a common denominator. A unanimous vote for
-- zero adds to the zero bin or subtracts from the one bin, and conversely.
theorem rsVoteZero (a b : Int) (pos : 0 < a + b) : -b < a := by omega
theorem rsVoteOne (a b : Int) (pos : 0 < a + b) : -a < b := by omega

theorem rsSubset {n : Nat} (p q y : Fin n → Prop)
    (subset : ∀ i, p i → q i) (unanimous : ∀ i, q i → ¬ y i) :
    ∀ i, p i → ¬ y i := fun i h => unanimous i (subset i h)

-- Keeping any two errors with separation below 20 violates one of the 21
-- required windows, even if both endpoint windows pass.
theorem rsCollision (a b : Nat) (h : 22 ≤ a ∧ a < b ∧ b < 62) (nearby : b < a+20) :
    ∃ s, 22 ≤ s ∧ s ≤ 42 ∧ s ≤ a ∧ b < s+20 := by
  exact ⟨min a 42, by omega⟩

theorem rsGap (s a b : Nat) (h : s ≤ a ∧ a+20 ≤ b) : s+20 ≤ b := by omega

theorem rsAtMostTwo (a b c : Nat)
    (h : 22 ≤ a ∧ a+20 ≤ b ∧ b+20 ≤ c) : 62 ≤ c := by omega

theorem rsExtremes (lo a b hi : Nat)
    (h : lo ≤ a ∧ a+20 ≤ b ∧ b ≤ hi) : lo+20 ≤ hi := by omega

theorem rsMinimum (n removed : Nat) (h : n-removed ≤ 2) : n-2 ≤ removed := by omega

-- This implication needs the measured hypothesis that eligible correct
-- sources coincide with the current segment. It is not a drift classifier.
theorem rsNewest (s j recent : Nat) (ok : Nat → Prop)
    (old : ok j ↔ s ≤ j) (cur : ok recent ↔ s ≤ recent)
    (one : ok j) (dated : j ≤ recent) : ok recent :=
  cur.mpr (Nat.le_trans (old.mp one) dated)

theorem rsOneChange (prev cut t j : Nat)
    (h : prev+120 ≤ cut ∧ cut ≤ t ∧ t ≤ j+100) : prev < j := by omega

end TFCD

#print axioms TFCD.rsVoteZero
#print axioms TFCD.rsVoteOne
#print axioms TFCD.rsSubset
#print axioms TFCD.rsCollision
#print axioms TFCD.rsGap
#print axioms TFCD.rsAtMostTwo
#print axioms TFCD.rsExtremes
#print axioms TFCD.rsMinimum
#print axioms TFCD.rsNewest
#print axioms TFCD.rsOneChange
