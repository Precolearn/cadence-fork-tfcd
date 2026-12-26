import Std
namespace TFCD

-- These traces are for one owner, in issue order, with the previous
-- result visible before a new choice. A zero means agreement with H.
def pmRun (b : Int) : List Int → Int
  | [] => b
  | d::ds => if b < 0 then b else pmRun (b+d) ds

theorem pmEmpty (b : Int) : pmRun b [] = b := by rfl

theorem pmStopped (b : Int) (xs : List Int) (h : b < 0) :
    pmRun b xs = b := by
  cases xs <;> simp [pmRun,h]

theorem pmLower (b : Int) (xs : List Int) (h : -1 ≤ b)
    (bounded : ∀ x ∈ xs, -1 ≤ x) : -1 ≤ pmRun b xs := by
  induction xs generalizing b with
  | nil => exact h
  | cons d ds ih =>
    rw [pmRun]
    split
    · exact h
    · have hd := bounded d (by simp)
      exact ih (b+d) (by omega) (fun x hx => bounded x (by simp [hx]))

theorem pmConcat (xs ys : List Int) (b : Int) :
    pmRun b (xs ++ ys) = pmRun (pmRun b xs) ys := by
  induction xs generalizing b with
  | nil => rfl
  | cons d ds ih =>
    by_cases h : b < 0
    · simp [pmRun,h,pmStopped b ys h]
    · simp [pmRun,h,ih]

theorem pmFirstLoss (xs : List Int) : pmRun 0 (-1::xs) = -1 := by
  simp [pmRun,pmStopped (-1) xs (by decide)]

theorem pmGuardedVsOracle : pmRun 0 [-1,1,1] = -1 ∧
    (-1:Int)+1+1 = 1 := by decide

theorem pmNoLeak (train endAt t lag : Nat) (doneBy : train+lag ≤ endAt)
    (hold : endAt ≤ t) (lagged : 0 < lag) : train < t := by omega

def pmOther (i offset : Nat) : Nat :=
  if i+offset < 21 then i+offset else i+offset-21

theorem pmDistinct (i offset : Nat) (who : i < 21)
    (first : 0 < offset) (last : offset < 21) :
    pmOther i offset ≠ i ∧ pmOther i offset < 21 := by
  unfold pmOther
  split <;> omega

theorem pmCover (i j : Nat) (hi : i < 21) (hj : j < 21) (h : i ≠ j) :
    ∃ k, 0 < k ∧ k < 21 ∧ pmOther i k = j := by
  by_cases lt : i < j
  · refine ⟨j-i, by omega, by omega, ?_⟩
    unfold pmOther
    split <;> omega
  · refine ⟨21+j-i, by omega, by omega, ?_⟩
    unfold pmOther
    split <;> omega

theorem pmOnce (i a b : Nat) (hi : i < 21) (ha : a < 21) (hb : b < 21)
    (h : pmOther i a = pmOther i b) : a = b := by
  unfold pmOther at h
  split at h <;> split at h <;> omega

theorem pmBlock (start j : Nat) (r : j < 10) (before : start+10 ≤ 310) :
    start+j < 310 := by omega

end TFCD
#print axioms TFCD.pmEmpty
#print axioms TFCD.pmStopped
#print axioms TFCD.pmLower
#print axioms TFCD.pmConcat
#print axioms TFCD.pmFirstLoss
#print axioms TFCD.pmGuardedVsOracle
#print axioms TFCD.pmNoLeak
#print axioms TFCD.pmDistinct
#print axioms TFCD.pmCover
#print axioms TFCD.pmOnce
#print axioms TFCD.pmBlock
