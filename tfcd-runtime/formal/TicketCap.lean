import Std
namespace TFCD

def tcPrice (n : Nat) (again : Bool) := 3*n + if again then 2 else 0

theorem tcCharge (n : Nat) (r : Bool) (h : n ≤ 232) :
    tcPrice n r ≤ 698 := by cases r <;> simp [tcPrice] <;> omega

theorem tcRoom (n m : Nat) (r : Bool) (h : n ≤ 232) (p : 233 ≤ m) :
    tcPrice n r < 3*m := by have := tcCharge n r h; omega

theorem tcSharp : 3*233 < tcPrice 233 true := by decide
theorem tcDifference (n : Nat) : tcPrice n true = tcPrice n false + 2 := by simp [tcPrice]

def tcAt (slot : Nat) (again : Bool) : Nat := 3*slot + if again then 2 else 0
theorem tcPeak (k : Nat) (h : k ≤ 1) (r : Bool) : tcAt k r ≤ 5 := by
  cases r <;> simp [tcAt] <;> omega

theorem tcQueued (j t : Nat) (a : j ≤ t) (b : t+4 ≤ j+8) :
    t = j ∨ t = j+1 ∨ t = j+2 ∨ t = j+3 ∨ t = j+4 := by omega

def tcRetry (j : Nat) := decide (j+8 < 680)
theorem tcBoundary (j : Nat) : tcRetry j ↔ j ≤ 671 := by simp [tcRetry]; omega

theorem tcLate (j : Nat) (h : j+4 < 680) (l : tcRetry j = false) :
    672 ≤ j ∧ j ≤ 675 := by simp [tcRetry] at l; omega

theorem tcLast : tcRetry 671 = true ∧ tcRetry 672 = false ∧ 675+4 < 680 :=
  by decide

def tcUsed (n : Nat) := min n 232
theorem tcCeiling (k : Nat) : tcUsed k ≤ 232 := by unfold tcUsed; omega
theorem tcTake (k : Nat) (h : k < 232) : tcUsed (k+1) = tcUsed k + 1 := by
  unfold tcUsed; omega
theorem tcSkip (k : Nat) (h : k ≥ 232) : tcUsed (k+1) = tcUsed k := by
  unfold tcUsed; omega
theorem tcForever (k z : Nat) (h : k ≥ 232) : tcUsed (k+z) = tcUsed k := by
  unfold tcUsed; omega

theorem tcTwoWorlds (n hits : Nat) (a : hits ≤ n) : hits ≤ n/2 ∨ n - hits ≤ n/2 := by
  omega

theorem tcNoSimultaneous (k : Nat) (h : 19 ≤ k) : 20 - k < 19 := by omega
end TFCD

#print axioms TFCD.tcCharge
#print axioms TFCD.tcRoom
#print axioms TFCD.tcSharp
#print axioms TFCD.tcDifference
#print axioms TFCD.tcPeak
#print axioms TFCD.tcQueued
#print axioms TFCD.tcBoundary
#print axioms TFCD.tcLate
#print axioms TFCD.tcLast
#print axioms TFCD.tcCeiling
#print axioms TFCD.tcTake
#print axioms TFCD.tcSkip
#print axioms TFCD.tcForever
#print axioms TFCD.tcTwoWorlds
#print axioms TFCD.tcNoSimultaneous
