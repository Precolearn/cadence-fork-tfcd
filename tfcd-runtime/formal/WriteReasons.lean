import Std
namespace TFCD

def reason (mask k : Nat) : Bool :=
  decide (mask%2 = 1 ∧ k%2 = 1 ∨ mask/2%2 = 1 ∧ k/2%2 = 1 ∨ mask/4%2 = 1 ∧ k/4%2 = 1)

def reasonGate (negativeOnly reward : Bool) (mask k : Nat) :=
  if negativeOnly && reward then reason 7 k else reason mask k

theorem reasonIndex (a b c : Nat) (p : a ≤ 1) (q : b ≤ 1) (r : c ≤ 1) :
    a + 2*b + 4*c ≤ 7 := by omega

theorem reasonSingle (m : Nat) : reason m 1 = true ↔ m%2 = 1 := by
  simp [reason]

theorem reasonZero (m : Nat) : reason m 0 = false := by simp [reason]

theorem reasonAll (k : Nat) (h : k < 8) : reason 7 k = true ↔ k ≠ 0 := by
  simp [reason]
  omega

theorem reasonKeep (m k : Nat) : reasonGate true true m k = reason 7 k := by rfl

theorem reasonBad (x : Bool) (m k : Nat) : reasonGate x false m k = reason m k := by
  cases x <;> rfl

theorem reasonFour (k : Nat) (h : k < 8) : reason 4 k = true ↔ k ≥ 4 := by
  simp [reason]
  omega

theorem reasonFive (k : Nat) (h : k < 8) :
    reason 5 k ≠ reason 7 k ↔ k = 2 := by
  have cases : k=0 ∨ k=1 ∨ k=2 ∨ k=3 ∨ k=4 ∨ k=5 ∨ k=6 ∨ k=7 := by omega
  rcases cases with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl <;> decide

theorem reasonHide (k : Nat) (h : k < 8) (q : k ≠ 2) :
    reasonGate true false 5 k = reasonGate true false 7 k := by
  rw [reasonBad, reasonBad]
  by_cases r : reason 5 k = reason 7 k
  · exact r
  · exact False.elim (q ((reasonFive k h).mp r))

theorem reasonMix (k : Nat) : reasonGate false true 7 k = reasonGate true true 7 k := by rfl

theorem reasonDrop (x y : Nat) (p : x = 680) (q : y = 679) : ¬ y ≥ x := by omega

theorem reasonMiss (p q : Int) (a b : Nat)
    (h : p < 0 ∨ q < 0 ∨ a > 0 ∨ b > 0) :
    ¬ (p ≥ 0 ∧ q ≥ 0 ∧ a = 0 ∧ b = 0) := by omega

theorem reasonSame (step : Nat → Bool → Nat) (k : Nat → Nat)
    (x y : Nat) (eq : x = y) (r : k x < 8) (none : k x ≠ 2) :
    step x (reason 5 (k x)) = step y (reason 7 (k y)) := by
  subst y
  have h : reason 5 (k x) = reason 7 (k x) := reasonHide _ r none
  rw [h]

end TFCD

#print axioms TFCD.reasonIndex
#print axioms TFCD.reasonSingle
#print axioms TFCD.reasonZero
#print axioms TFCD.reasonAll
#print axioms TFCD.reasonKeep
#print axioms TFCD.reasonBad
#print axioms TFCD.reasonFour
#print axioms TFCD.reasonFive
#print axioms TFCD.reasonHide
#print axioms TFCD.reasonMix
#print axioms TFCD.reasonDrop
#print axioms TFCD.reasonMiss
#print axioms TFCD.reasonSame
