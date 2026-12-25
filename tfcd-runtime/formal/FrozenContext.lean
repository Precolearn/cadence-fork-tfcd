import Std

namespace TFCD

-- Nonnegative numbers of correct answers for each available context.
def fcBest : List Nat → Nat
  | [] => 0
  | a :: xs => max a (fcBest xs)

theorem fcUpper (a : Nat) (xs : List Nat) (ok : a ∈ xs) : a ≤ fcBest xs := by
  induction xs with
  | nil => simp at ok
  | cons y ys ih =>
    simp only [List.mem_cons] at ok
    cases ok with
    | inl e => subst a; exact Nat.le_max_left _ _
    | inr e => exact Nat.le_trans (ih e) (Nat.le_max_right _ _)

theorem fcAttain (x : Nat) (xs : List Nat) : fcBest (x::xs) ∈ x::xs := by
  induction xs generalizing x with
  | nil => simp [fcBest]
  | cons y ys ih =>
    by_cases h : fcBest (y::ys) ≤ x
    · rw [fcBest, Nat.max_eq_left h]
      exact List.mem_cons_self
    · rw [fcBest, Nat.max_eq_right (Nat.le_of_not_ge h)]
      exact List.mem_cons_of_mem x (ih y)

theorem fcSplit (a b : List Nat) :
    fcBest (List.zipWith (· + ·) a b) ≤ fcBest a + fcBest b := by
  induction a generalizing b with
  | nil => simp [fcBest]
  | cons x xs ih =>
    cases b with
    | nil => simp [fcBest]
    | cons y ys =>
      have e := ih ys
      simp only [List.zipWith, fcBest]
      omega

theorem fcLocal (h : Nat) (xs : List Nat) :
    fcBest (h::xs) - fcBest xs = h - fcBest xs := by
  rw [fcBest]
  omega

-- The default is always eligible. To select a different context,
-- the reported advantage must still be positive after one correction.
theorem fcCover (a b u v : Int)
    (lead : a > b + 2) (candidate : a - 1 ≤ u) (base : v ≤ b + 1) : v < u := by omega

theorem fcNotEnough : (11 : Int) > 9 + 1 ∧ 11 - 1 = 9 + 1 := by decide +kernel

def fcObserved (wins base later keep : Nat) : Nat :=
  if wins > base + 2 then later else keep

theorem fcNoOrder (future missed : Nat) (long : 0 < future) (one : missed ≤ 1) :
    fcObserved (20-missed) missed 0 future = 0 ∧
    fcObserved (20-missed) missed future 0 = future ∧
    fcObserved (20-missed) missed 0 future < future := by
  unfold fcObserved
  split <;> omega

theorem fcCosts (l b m x : Int) :
    (b - l + x - m) + (m - l + x - b) = 2 * (x-l) := by omega

end TFCD
#print axioms TFCD.fcUpper
#print axioms TFCD.fcAttain
#print axioms TFCD.fcSplit
#print axioms TFCD.fcLocal
#print axioms TFCD.fcCover
#print axioms TFCD.fcNotEnough
#print axioms TFCD.fcNoOrder
#print axioms TFCD.fcCosts
