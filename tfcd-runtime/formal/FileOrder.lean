import Std

namespace TFCD

-- a,b are wins on 0 and 1. u,v are losses on 0 and 1.
-- A loss on 1 is an extra 0 prediction, regardless of the observation.
theorem foBias (a b u v : Int) :
    (a-u) - (b-v) = (a+v)-(b+u) := by omega

-- A corrected win on 0 becomes a loss on 1, and conversely.
theorem foFlip (a b u v : Int) :
    ((a-1)-u = (a-u)-1 ∧ b-(v+1) = (b-v)-1) ∧
    (a-(u+1) = (a-u)-1 ∧ (b-1)-v = (b-v)-1) := by omega

def foGate (gain bias : Int) : Prop :=
  3 ≤ gain ∧ bias+2 ≤ gain ∧ 2-bias ≤ gain

instance (gain bias : Int) : Decidable (foGate gain bias) := by
  unfold foGate
  infer_instance

theorem foMinimum (x y : Int) :
    foGate (x+y) (x-y) ↔ 3 ≤ x+y ∧ 1 ≤ x ∧ 1 ≤ y := by
  unfold foGate
  omega

def foNonLoss (x y d : Int) : Prop :=
  0 ≤ x+d ∧ 0 ≤ y+d ∧ 0 < x+d+(y+d)

theorem foEvery (x y : Int) :
    foGate (x+y) (x-y) ↔ ∀ d : Int, -1 ≤ d → d ≤ 1 → foNonLoss x y d := by
  rw [foMinimum]
  constructor
  · intro h d h₁ h₂
    unfold foNonLoss
    omega
  · intro h
    have worst := h (-1) (by decide) (by decide)
    unfold foNonLoss at worst
    omega

-- For necessity of the worst case at least one observed win is required.
theorem foWitness (a b u v : Nat) (h : u+v < a+b) :
    0 < a ∨ 0 < b := by omega

theorem foCoverage (a b : Int) :
    (2 ≤ a ∧ 2 ≤ b) ↔ ∀ d : Int, -1 ≤ d → d ≤ 1 → 0 < a+d ∧ 0 < b-d := by
  constructor
  · intro h d l u
    omega
  · intro h
    have down := h (-1) (by decide) (by decide)
    have up := h 1 (by decide) (by decide)
    omega

-- Preserving the class mix does not preserve accuracy within each class.
theorem foCounterexample :
    (7:Nat)+13 = 20 ∧ foGate ((7-5)+(13-12)) ((7-5)-(13-12)) ∧
    (3:Nat)+13+3 = 6+13 ∧ (6:Nat) ≤ 7 := by decide

-- Sufficient condition on future raw count differences, not on proportions.
theorem foTransfer (x y s t : Int) (safe : foGate (x+y) (x-y))
    (h₁ : x - 1 ≤ s) (h₂ : y - 1 ≤ t) : 0 < s+t := by
  rw [foMinimum] at safe
  omega

end TFCD
#print axioms TFCD.foBias
#print axioms TFCD.foFlip
#print axioms TFCD.foMinimum
#print axioms TFCD.foEvery
#print axioms TFCD.foWitness
#print axioms TFCD.foCoverage
#print axioms TFCD.foCounterexample
#print axioms TFCD.foTransfer
