import Std

namespace TFCD

-- a and h count reports in favor of either side at disagreements only.
-- x erroneous reports favor the first side, y favor the second. Of the
-- u unresolved disagreements, z are actually won by the first side.
def attainableWins (a h u b k : Nat) : Prop :=
  ∃ x y z : Nat, x ≤ a ∧ y ≤ h ∧ z ≤ u ∧ x + y ≤ b ∧ k + x = a + y + z

theorem exactWinRange (a h u b k : Nat) :
    attainableWins a h u b k ↔ a - b ≤ k ∧ k ≤ a + min b h + u := by
  constructor
  · rintro ⟨x, y, z, hx, hy, hz, hb, eq⟩
    omega
  · intro hk
    by_cases below : k ≤ a
    · refine ⟨a - k, 0, 0, ?_⟩
      omega
    · refine ⟨0, min (k - a) (min b h), k - a - min b h, ?_⟩
      omega

theorem certainLead (a h u b : Nat) :
    (∀ k, attainableWins a h u b k → a + h + u < 2 * k) ↔ h + u + 2 * b < a := by
  constructor
  · intro win
    have extremal := win (a - b) ((exactWinRange a h u b (a - b)).mpr (by omega))
    omega
  · intro lead k hk
    have bound := (exactWinRange a h u b k).mp hk
    omega

theorem certainLoss (a h u b : Nat) :
    (∀ k, attainableWins a h u b k → 2 * k < a + h + u) ↔ a + u + 2 * b < h := by
  constructor
  · intro loss
    have extremal := loss (a + min b h + u)
      ((exactWinRange a h u b (a + min b h + u)).mpr (by omega))
    omega
  · intro lead k hk
    have bound := (exactWinRange a h u b k).mp hk
    omega

def pastWinner (a h u b : Nat) : Nat :=
  if h + u + 2 * b < a then 1 else if a + u + 2 * b < h then 2 else 0

-- At the boundary, even a possible tie prevents a strict conclusion.
theorem unresolvedWitnesses (a h u b : Nat) :
    pastWinner a h u b = 0 ↔
    (∃ i, attainableWins a h u b i ∧ 2 * i ≤ a + h + u) ∧
    (∃ j, attainableWins a h u b j ∧ a + h + u ≤ 2 * j) := by
  constructor
  · intro unknown
    unfold pastWinner at unknown
    split at unknown
    · contradiction
    · split at unknown
      · contradiction
      · refine ⟨⟨a - b, ?_, ?_⟩, ⟨a + min b h + u, ?_, ?_⟩⟩
        · rw [exactWinRange]
          omega
        · omega
        · rw [exactWinRange]
          omega
        · omega
  · rintro ⟨⟨i, hi, ni⟩, ⟨j, hj, nj⟩⟩
    have lo := (exactWinRange a h u b i).mp hi
    have up := (exactWinRange a h u b j).mp hj
    unfold pastWinner
    split
    · omega
    · split <;> omega

theorem moreUnknownCannotPromote (a h u b u' b' : Nat) (hu : u ≤ u') (hb : b ≤ b') :
    pastWinner a h u b = 0 → pastWinner a h u' b' = 0 := by
  intro h0
  unfold pastWinner at h0 ⊢
  split at h0
  · contradiction
  · split at h0
    · contradiction
    · split
      · omega
      · split <;> omega

-- This is about disputes, not an assumption that every tick is a dispute.
-- If every tick differs and d recent outcomes are pending, received + d
-- is the filled window length, so even unanimity requires 2*(d+b)+1.
theorem minimumWindow (received d b : Nat) :
    (∃ a h : Nat, a + h = received ∧ pastWinner a h d b ≠ 0) ↔
      2 * (d + b) + 1 ≤ received + d := by
  constructor
  · rintro ⟨a, h, count, decided⟩
    unfold pastWinner at decided
    split at decided
    · omega
    · split at decided <;> omega
  · intro enough
    refine ⟨received, 0, by omega, ?_⟩
    unfold pastWinner
    split <;> omega

theorem ticketLimit (m : Nat) :
    (∀ bad : Nat, bad ≤ m → bad ≤ 5 → bad < 5 - bad) ↔ m ≤ 2 := by
  constructor
  · intro ok
    by_cases small : m ≤ 2
    · exact small
    · have h := ok 3 (by omega) (by omega)
      omega
  · intro small bad hb hn
    omega

theorem reportedBit (action target : Bool) :
    (if action == target then action else !action) = target := by
  cases action <;> cases target <;> decide

theorem agreementCannotRepair (c h target : Bool) (same : c = h) (miss : h ≠ target)
    (select : Bool) : (if select then c else h) ≠ target := by
  simp [same, miss]

theorem nextTruthIsSeparate {Observed : Type} (pick : Observed → Bool)
    (seen : Observed) (next : Bool) : ¬(pick seen = next ∧ pick seen = !next) := by
  rintro ⟨a, b⟩
  rw [a] at b
  cases next <;> contradiction

end TFCD

#print axioms TFCD.exactWinRange
#print axioms TFCD.certainLead
#print axioms TFCD.certainLoss
#print axioms TFCD.unresolvedWitnesses
#print axioms TFCD.moreUnknownCannotPromote
#print axioms TFCD.minimumWindow
#print axioms TFCD.ticketLimit
#print axioms TFCD.reportedBit
#print axioms TFCD.agreementCannotRepair
#print axioms TFCD.nextTruthIsSeparate
