import Std

namespace TFCD

-- The two counts are how many reports say failure and how many say success.
def srPrice (f w : Nat) (y : Bool) : Nat := if y then f else w

def srCharge (fh wh fc wc other : Nat) : Nat :=
  min fh wh + min fc wc + other

theorem srMin (f w : Nat) (y : Bool) : min f w ≤ srPrice f w y := by
  cases y <;> simp [srPrice] <;> omega

theorem srWitness (f w : Nat) : ∃ y : Bool, srPrice f w y = min f w := by
  by_cases h : f ≤ w
  · exact ⟨true, by simp only [srPrice, if_true]; omega⟩
  · exact ⟨false, by simp [srPrice]; omega⟩

theorem srCost (fh wh fc wc other : Nat) (h c : Bool) :
    srCharge fh wh fc wc other ≤ srPrice fh wh h + srPrice fc wc c + other := by
  have first := srMin fh wh h
  have second := srMin fc wc c
  unfold srCharge
  omega

theorem srForced (fh wh fc wc other : Nat) (h c : Bool)
    (budget : srPrice fh wh h + srPrice fc wc c + other ≤ 1)
    (known : 1 < fh + min fc wc + other) : h = false := by
  have := srMin fc wc c
  cases h with
  | false => rfl
  | true => simp [srPrice] at budget; cases c <;> simp [srPrice] at * <;> omega

theorem srSpent (fh wh fc wc other : Nat) (h c lie : Bool)
    (budget : srPrice fh wh h + srPrice fc wc c + other + lie.toNat ≤ 1)
    (used : srCharge fh wh fc wc other = 1) :
    lie = false := by
  have := srCost fh wh fc wc other h c
  cases lie <;> simp_all [Bool.toNat] <;> omega

theorem srFill (h lie : Bool) (loss : h = false) (spent : lie = false) :
    (h ^^ lie) = false := by simp [loss,spent]

theorem srInvert (h c lie : Bool) (opposed : h ≠ c) :
    (!(c ^^ lie)) = (h ^^ lie) := by
  cases h <;> cases c <;> cases lie <;> simp_all

theorem srOneSided (h c : Bool) (opposed : h ≠ c) :
    (!(c ^^ false)) ≠ (h ^^ true) := by
  cases h <;> cases c <;> simp_all

theorem srAddress (before independent : List (Nat × Bool)) (i : Nat)
    (reported simulated : Bool) (same : before = independent) (reply : simulated = reported) :
    ((i, simulated) :: before) = ((i, reported) :: independent) := by simp [same,reply]

theorem srPaid (a b : Nat) (h c : Bool) (earlier : b ≤ a) (loss : h = false) :
    b + h.toNat ≤ a + c.toNat := by
  subst h
  simp [Bool.toNat]
  omega

theorem srNoStart (fh wh fc wc other : Nat)
    (h c : Bool) (sound : srPrice fh wh h + srPrice fc wc c + other = 0) :
    srCharge fh wh fc wc other ≠ 1 := by
  have := srCost fh wh fc wc other h c
  omega

end TFCD

#print axioms TFCD.srMin
#print axioms TFCD.srWitness
#print axioms TFCD.srCost
#print axioms TFCD.srForced
#print axioms TFCD.srSpent
#print axioms TFCD.srFill
#print axioms TFCD.srInvert
#print axioms TFCD.srOneSided
#print axioms TFCD.srAddress
#print axioms TFCD.srPaid
#print axioms TFCD.srNoStart
