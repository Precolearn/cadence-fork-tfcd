import Std
namespace TFCD

def psWealth (k : Nat) (win : Bool) : Nat := if win then 3*k else k

theorem psFair (k : Nat) : psWealth k true + psWealth k false = 4*k := by
  simp [psWealth]; omega

theorem psFloor (k d : Nat) : psWealth (max k d) true + psWealth (max k d) false =
    4 * max k d := psFair _

theorem psInject (k d : Nat) (h : k < d) :
    4*k < psWealth (max k d) true + psWealth (max k d) false := by
  rw [psFloor]; omega

theorem psMixFair (k d q : Nat) :
    psWealth (k+d) true + psWealth (k+d) false + 4*q = 4*(k+(q+d)) := by
  rw [psFair]; omega

theorem psThreshold (k n d L : Nat) (h : n ≤ L) :
    k+(L-n)*d ≥ 100*(L*d) ↔ k ≥ (99*L+n)*d := by
  rw [Nat.sub_mul, Nat.add_mul, Nat.mul_assoc]
  have h1 := Nat.mul_le_mul_right d h
  omega

theorem psReset (x k d : Nat) : max (x*k) (x*d) = x*max k d := by
  rcases Nat.le_total k d with h|h
  · rw [Nat.max_eq_right h, Nat.max_eq_right (Nat.mul_le_mul_left x h)]
  · rw [Nat.max_eq_left h, Nat.max_eq_left (Nat.mul_le_mul_left x h)]

theorem psNoTie (u v : Nat) (hu : 0 < u) (hv : 100*u ≤ v) : u < v := by omega

theorem psMinWait : (3:Nat)^11 < 100*2^11 ∧ (3:Nat)^12 ≥ 100*2^12 := by decide

theorem psLate (v : Nat) (h : v ≤ 11) : (3:Nat)^v < 100*2^v := by
  have h' : v ∈ List.range 12 := by simp; omega
  exact (show ∀ i ∈ List.range 12, (3:Nat)^i < 100*2^i by decide) v h'

theorem psDisagreement (a b y : Bool) (h : a ≠ b) : a = y ↔ b ≠ y := by
  cases a <;> cases b <;> cases y <;> simp_all

theorem psStop (x : Int) (h : x ≥ 0) : x-1 ≥ -1 := by omega

theorem psHidden (x : Int) (h : x ≥ 2) : x ≥ 0 ∧ -x < -1 := by omega

theorem psNoCredit (x : Int) : x + (0:Int) = x := Int.add_zero x

theorem psSelected (right wrong : Nat) :
    4*right ≥ 3*(right+wrong) ↔ right ≥ 3*wrong := by omega

end TFCD

#print axioms TFCD.psFair
#print axioms TFCD.psFloor
#print axioms TFCD.psInject
#print axioms TFCD.psMixFair
#print axioms TFCD.psThreshold
#print axioms TFCD.psReset
#print axioms TFCD.psNoTie
#print axioms TFCD.psMinWait
#print axioms TFCD.psLate
#print axioms TFCD.psDisagreement
#print axioms TFCD.psStop
#print axioms TFCD.psHidden
#print axioms TFCD.psNoCredit
#print axioms TFCD.psSelected
