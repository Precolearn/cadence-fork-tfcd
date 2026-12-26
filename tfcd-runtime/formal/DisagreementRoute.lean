import Std
namespace TFCD

def drPayment (x : Int) (intend : Bool) (win : Bool) : Int :=
  if intend && decide (x ≥ 0) then x + (if win then 1 else -1) else x

def drBook (x : Int) : List (Bool × Bool) → Int
  | [] => x
  | (i,w) :: xs => drBook (drPayment x i w) xs

def drIssued (a k sent reward : Bool) : Bool :=
  let u := if sent then a else k
  if reward then u else !u

theorem drFeedback (a k y s : Bool) :
    drIssued a k s ((if s then a else k) == y) = y := by
  cases a <;> cases k <;> cases y <;> cases s <;> decide

theorem drUnique (a k y : Bool) (d : a ≠ k) :
    (a = y ↔ k ≠ y) := by
  cases a <;> cases k <;> cases y <;> simp_all

theorem drCommon (a k y : Bool) (e : a = k) :
    (a = y ↔ k = y) := by rw [e]

theorem drStep (x : Int) (i w : Bool) (p : -1 ≤ x) :
    -1 ≤ drPayment x i w := by
  by_cases h : x ≥ 0
  · cases i <;> cases w <;> simp [drPayment, h] <;> omega
  · simpa [drPayment, h] using p

theorem drFloor (xs : List (Bool × Bool)) (x : Int) (h : x ≥ -1) :
    drBook x xs ≥ -1 := by
  induction xs generalizing x with
  | nil => exact h
  | cons a rest ih =>
    rcases a with ⟨i,w⟩
    exact ih _ (drStep x i w h)

theorem drStuck (xs : List (Bool × Bool)) : drBook (-1) xs = -1 := by
  induction xs with
  | nil => rfl
  | cons a rest ih =>
    rcases a with ⟨i,w⟩
    simp [drBook, drPayment, ih]

theorem drLocal (x : Int) (w : Bool) : drPayment x false w = x := by simp [drPayment]

theorem drSpend (x : Int) (w : Bool) (h : 0 ≤ x) :
    drPayment x true w - x = (if w then 1 else -1) := by
  cases w <;> simp [drPayment, h] <;> omega

theorem drNoFreeAttempt (x floor : Int) (p : x = floor) : x - 1 < floor := by omega

theorem drOptimism (n : Int) (p : n ≥ 2) :
    -1 + n > 0 ∧ drPayment (-1) true true = -1 := by
  constructor
  · omega
  · decide

theorem drShift (x den scale : Nat) (h : den > 0) (p : scale > 0) :
    (x + den) * scale > 0 ∧ den * 4 > 0 := by
  exact ⟨Nat.mul_pos (by omega) p, by omega⟩

theorem drCompare (a b c d : Nat) :
    (3*d ≤ a + b + c) ↔ (3*d*4 ≤ a*4 + b*4 + c*4) := by omega

end TFCD
#print axioms TFCD.drFeedback
#print axioms TFCD.drUnique
#print axioms TFCD.drCommon
#print axioms TFCD.drStep
#print axioms TFCD.drFloor
#print axioms TFCD.drStuck
#print axioms TFCD.drLocal
#print axioms TFCD.drSpend
#print axioms TFCD.drNoFreeAttempt
#print axioms TFCD.drOptimism
#print axioms TFCD.drShift
#print axioms TFCD.drCompare
