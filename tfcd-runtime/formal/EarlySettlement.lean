import Std

namespace TFCD

-- After at least one contest a fast borrower needs positive net wins.
theorem esFloor (wins issued unknown : Nat) :
    (2*(wins+unknown) : Int)-issued ≥ 2*(wins : Int)-issued := by omega

theorem esAllLoss (L : Int) (s : -1 ≤ L) (u : L ≤ 0) (wins : Nat) :
    0 < L+2*wins ↔ 0 < wins := by omega

theorem esBefore (wins total unseen : Nat)
    (ok : 2*wins > total) : 2*(wins+unseen) > total := by omega

theorem esAfter (wins total : Nat) (ok : 2*wins > total) :
    2*wins ≥ total+1 := by omega

theorem esAge (j t : Nat) (past : j < t) (waiting : t < j+5) :
    1 ≤ t-j ∧ t-j ≤ 4 := by omega

theorem esPatient (i t L : Nat) (past : i < t) (ready : i+5 > t+L) :
    t-i+L ≤ 4 := by omega

-- b = a+1. Even granting a new contested action on every tick,
-- at most (a+1)*L queries will be needed when the lower margin hits zero.
theorem esBudget (a L k : Nat) : k ≤ a*L ↔ k+L ≤ (a+1)*L := by
  rw [Nat.add_mul,Nat.one_mul]
  omega

theorem esNext (a L k : Nat) (ok : k ≤ a*(L+1)) :
    (k+1) - a*L ≤ a+1 := by
  rw [Nat.mul_add,Nat.mul_one] at ok
  omega

theorem esPay (a L k paid : Nat) (h : k-a*L ≤ paid) :
    k-paid ≤ a*L := by omega

theorem esGain (a L k : Nat) (ok : k ≤ a*L) : k ≤ a*(L+2) := by
  rw [Nat.mul_add]
  omega

theorem esSpend (t u L : Nat) (credit : 1 ≤ L) (later : t+1 ≤ u) :
    t+L ≤ u+(L-1) := by omega

theorem esOne (k : Nat) (h : k ≤ 0*4) : k+1 ≤ 1 := by omega

theorem esEnd (n t L s : Nat) (closed : n ≤ t+L)
    (clock : t+s < n) : s < L := by omega

-- No first question is the one winning vote for both histories.
theorem esTwo (first : Bool) : ¬ ((if first then 1 else 0 : Nat) = 1 ∧
    (if first then 0 else 1 : Nat) = 1) := by cases first <;> decide

end TFCD
#print axioms TFCD.esFloor
#print axioms TFCD.esAllLoss
#print axioms TFCD.esBefore
#print axioms TFCD.esAfter
#print axioms TFCD.esAge
#print axioms TFCD.esPatient
#print axioms TFCD.esBudget
#print axioms TFCD.esNext
#print axioms TFCD.esPay
#print axioms TFCD.esGain
#print axioms TFCD.esSpend
#print axioms TFCD.esOne
#print axioms TFCD.esEnd
#print axioms TFCD.esTwo
