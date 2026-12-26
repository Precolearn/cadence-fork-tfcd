import Std
namespace TFCD

def trHome (k r pick : Bool) : Bool := if pick then r else k
def trPost (a reward : Bool) : Bool := if reward then a else !a
def trOff (k r pick a : Bool) : Bool := a != trHome k r pick
def trHit (a y : Bool) : Int := if a = y then 1 else 0
def trNet (k r pick a y : Bool) := trHit a y - trHit (trHome k r pick) y

theorem trReconstruct (a y : Bool) : trPost a (a == y) = y := by
  cases a <;> cases y <;> decide

theorem trOneOf (k r pick : Bool) :
    trHome k r pick = k ∨ trHome k r pick = r := by
  cases pick <;> simp [trHome]

theorem trAbsent (k r a : Bool) : (a ≠ k ∧ a ≠ r) ↔ (k = r ∧ a ≠ k) := by
  cases k <;> cases r <;> cases a <;> decide

theorem trArbitrate (k r pick a : Bool) (h : k ≠ r) (c : trOff k r pick a) :
    a = trHome k r (!pick) := by
  revert h c
  cases k <;> cases r <;> cases pick <;> cases a <;> decide

theorem trUnique (b a d : Bool) (ha : a ≠ b) (hd : d ≠ b) : a = d := by
  revert ha hd
  cases b <;> cases a <;> cases d <;> decide

theorem trStays (k r pick a y : Bool) (h : trOff k r pick a = false) :
    trNet k r pick a y = 0 := by
  simp [trOff] at h
  simp [trNet,h]

theorem trNovel (k pick a y : Bool) :
    trNet k k pick a y = 1 ↔ (a = y ∧ a ≠ k) := by
  cases k <;> cases pick <;> cases a <;> cases y <;> decide

theorem trPaid (k r pick a y : Bool) :
    trNet k r pick a y =
      if trOff k r pick a then (if a = y then 1 else -1) else 0 := by
  cases k <;> cases r <;> cases pick <;> cases a <;> cases y <;> decide

theorem trPartition (k r pick a y : Bool) :
    trNet k r pick a y =
      (if k = r then trNet k r pick a y else 0) +
      (if k ≠ r ∧ k = trHome k r pick then trNet k r pick a y else 0) +
      (if k ≠ r ∧ r = trHome k r pick then trNet k r pick a y else 0) := by
  cases k <;> cases r <;> cases pick <;> simp [trHome]

theorem trNoCredit (both arb : Int) (p : both ≤ 0) (w : both + arb > 0) :
    arb > 0 ∧ arb ≥ both + arb := by omega

end TFCD

#print axioms TFCD.trReconstruct
#print axioms TFCD.trOneOf
#print axioms TFCD.trAbsent
#print axioms TFCD.trArbitrate
#print axioms TFCD.trUnique
#print axioms TFCD.trStays
#print axioms TFCD.trNovel
#print axioms TFCD.trPaid
#print axioms TFCD.trPartition
#print axioms TFCD.trNoCredit
