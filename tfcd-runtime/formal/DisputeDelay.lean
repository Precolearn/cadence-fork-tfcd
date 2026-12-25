import Std
namespace TFCD

def ddVote (a b c : Bool) : Bool := if a = b then a else c

def ddBudget (r a b c : Bool) : Nat :=
   (if r = a then 0 else 1) + (if r = b then 0 else 1) + (if r = c then 0 else 1)

theorem ddAgreement (r a b c : Bool) (h : ddBudget r a b c ≤ 1) :
    ddVote a b c = r := by
  revert h
  cases r <;> cases a <;> cases b <;> cases c <;> decide

theorem ddAmbiguity (a b : Bool) (conflict : a ≠ b) :
    ddBudget true a b true = 1 ∧ ddBudget false a b false = 1 := by
  revert conflict
  cases a <;> cases b <;> decide

theorem ddConflict (r a b c : Bool) (h : ddBudget r a b c ≤ 1) (d : a ≠ b) :
    r = c ∧ ddBudget r a b c = 1 := by
  revert d h
  cases r <;> cases a <;> cases b <;> cases c <;> decide

-- Both reports refer to the actual choice j and arrive after the action j+4.
def ddReady (j i : Nat) : Nat := if i < j then i+4 else max (j+8) (i+4)
theorem ddOrigin (j : Nat) : ddReady j j = j+8 := by
  unfold ddReady
  split <;> omega

theorem ddBound (j i : Nat) : i+4 ≤ ddReady j i ∧ ddReady j i ≤ i+8 := by
  unfold ddReady
  split <;> omega

theorem ddOrder (j i k : Nat) (h : i ≤ k) : ddReady j i ≤ ddReady j k := by
  unfold ddReady
  split <;> split <;> omega

theorem ddBacklog (j i : Nat) : ddReady j i = j+8 ↔ j ≤ i ∧ i ≤ j+4 := by
  unfold ddReady
  split <;> omega

theorem ddTail (j i : Nat) (early : j+8 < 680) :
    ddReady j i < 680 ↔ i < 676 := by
  unfold ddReady
  split <;> omega

theorem ddUnsent (j i : Nat) (late : 676 ≤ j) (sent : i < 676) :
    ddReady j i = i+4 := by
  unfold ddReady
  split <;> omega

theorem ddPrice (k base : Nat) (extra : Nat) :
    2*k + extra ≤ 3*base ↔ extra ≤ 3*base ∧ k ≤ (3*base-extra)/2 := by omega

end TFCD
#print axioms TFCD.ddAgreement
#print axioms TFCD.ddAmbiguity
#print axioms TFCD.ddConflict
#print axioms TFCD.ddOrigin
#print axioms TFCD.ddBound
#print axioms TFCD.ddOrder
#print axioms TFCD.ddBacklog
#print axioms TFCD.ddTail
#print axioms TFCD.ddUnsent
#print axioms TFCD.ddPrice
