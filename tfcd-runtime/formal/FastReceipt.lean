import Std

namespace TFCD

-- One reflected bit can erase one single win or create one single win.
theorem frOneSide (p n u realP realN realU : Nat)
    (hit : realP ≤ p) (miss : realN ≤ n) (fresh : realU ≤ u)
    (lie : p-realP+realN ≤ 1) :
    p-1 ≤ realP+realN+realU ∧ realP+realN+realU ≤ p+u+min 1 n := by omega

theorem frMargin (c : Int) (x low high : Nat)
    (a : low ≤ x) (b : x ≤ high) :
    c+2*low ≤ c+2*x ∧ c+2*x ≤ c+2*high := by omega

theorem frYes (lo real : Int) (bound : lo ≤ real) (allow : 0 < lo) :
    0 ≤ real-1 := by omega

theorem frHalt (hi real : Int) (bound : real ≤ hi) (veto : hi ≤ 0) :
    ¬ 0 < real := by omega

theorem frTwo (x y real : Bool) (same : x = y)
    (budget : (if x = real then 0 else 1 : Nat)+(if y = real then 0 else 1) ≤ 1) :
    x = real := by
  subst y
  by_cases h : x = real
  · exact h
  · simp [h] at budget

theorem frSplit (x y real : Bool) (split : x ≠ y) :
    (if x = real then 0 else 1 : Nat)+(if y = real then 0 else 1) = 1 := by
  cases x <;> cases y <;> cases real <;> simp_all

theorem frStillUnknown (act : Bool) : ¬ (act = true ∧ act = false) := by
  cases act <;> decide

theorem frCharge (l c r : Nat) (ok : c ≤ r*l) :
    c+2*l ≤ (r+2)*l := by rw [Nat.add_mul];omega

theorem frSingle (l c r : Nat) (ok : c ≤ r*l) :
    c+l ≤ (r+1)*l := by rw [Nat.add_mul,Nat.one_mul];omega

theorem frTomorrow (l c r : Nat) (ok : c ≤ r*(l+1)) :
    c+2-r*l ≤ r+2 := by
  rw [Nat.mul_add,Nat.mul_one] at ok
  omega

theorem frWait (t j l : Nat) (past : j < t) (openSlot : t+l < j+5) :
    l < 4 ∧ t-j ≤ 4-l := by omega

theorem frEnd (t l n j : Nat) (endgame : n ≤ t+l) (valid : t+j < n) :
    j < l := by omega

theorem frCoarsen (q z : Int) (over : 5 ≤ q) (move : q-1 ≤ z) :
    z = 4 ∨ 5 ≤ z := by omega

theorem frReceipt (n m : Nat) (position : n < m) :
    2*n+3+(m-1-n) ≤ 2*m+1 := by omega

-- With one last split, the OR of k unknown results needs 2k+1 votes.
theorem frLast (k : Nat) (pos : 1 ≤ k) :
    2*(k-1)+3 = 2*k+1 := by omega

end TFCD
#print axioms TFCD.frOneSide
#print axioms TFCD.frMargin
#print axioms TFCD.frYes
#print axioms TFCD.frHalt
#print axioms TFCD.frTwo
#print axioms TFCD.frSplit
#print axioms TFCD.frStillUnknown
#print axioms TFCD.frCharge
#print axioms TFCD.frSingle
#print axioms TFCD.frTomorrow
#print axioms TFCD.frWait
#print axioms TFCD.frEnd
#print axioms TFCD.frCoarsen
#print axioms TFCD.frReceipt
#print axioms TFCD.frLast
