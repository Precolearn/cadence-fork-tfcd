import Std
namespace TFCD

def itFree : List Int → Int
  | [] => 0
  | x :: xs => x + itFree xs

def itPaid (start : Int) : List Int → Int
  | [] => start
  | x :: xs => if start < 0 then start else itPaid (start+x) xs

def itNear (x : Int) : Prop := -1 ≤ x ∧ x ≤ 1

theorem itBlocked (xs : List Int) (s : Int) (h : s < 0) : itPaid s xs = s := by
  cases xs <;> simp [itPaid,h]

theorem itLoss (xs : List Int) : itPaid 0 (-1 :: xs) = -1 := by
  simp [itPaid, itBlocked]

theorem itFloor (xs : List Int) (s : Int) (h : s ≥ -1) (bounded : ∀ x ∈ xs, itNear x) :
    itPaid s xs ≥ -1 := by
  induction xs generalizing s with
  | nil => exact h
  | cons x xs ih =>
    have bound := bounded x (by simp)
    unfold itNear at bound
    rw [itPaid]
    split
    · exact h
    · apply ih
      · omega
      · intro y hy; exact bounded y (by simp [hy])

theorem itSurvive (xs : List Int) (s : Int) (p : itPaid s xs ≥ 0) :
    itPaid s xs = s + itFree xs := by
  induction xs generalizing s with
  | nil => simp [itPaid, itFree]
  | cons x xs ih =>
    rw [itPaid] at p ⊢
    split at p
    · omega
    · rw [if_neg (by omega), itFree, ih _ p]; omega

theorem itPartition (xs : List Int) (bounded : ∀ x ∈ xs, itNear x) :
    itPaid 0 xs = -1 ∨ itPaid 0 xs = itFree xs := by
  have h := itFloor xs 0 (by decide) bounded
  by_cases e : itPaid 0 xs ≥ 0
  · right; simpa using itSurvive xs 0 e
  · left; omega

theorem itOrder : itPaid 0 [-1,1] = -1 ∧ itPaid 0 [1,-1] = 0 ∧
    itFree [-1,1] = itFree [1,-1] := by decide

theorem itAfterStop : itPaid 0 [-1,1,1] < itFree [-1,1,1] ∧
    itPaid 0 [-1,-1] > itFree [-1,-1] := by decide

theorem itFirstLength (wins losses : Nat) (h : losses = wins + 1) :
    wins + losses = 2*wins + 1 := by omega

theorem itResidual (w n j : Int) :
    2 * (w-j) - (n-2*j-1) = 2*w-n+1 := by omega

theorem itUnconditional (alive total balance : Int) :
    balance - (total - alive) = balance + alive - total := by omega

end TFCD
#print axioms TFCD.itBlocked
#print axioms TFCD.itLoss
#print axioms TFCD.itFloor
#print axioms TFCD.itSurvive
#print axioms TFCD.itPartition
#print axioms TFCD.itOrder
#print axioms TFCD.itAfterStop
#print axioms TFCD.itFirstLength
#print axioms TFCD.itResidual
#print axioms TFCD.itUnconditional
