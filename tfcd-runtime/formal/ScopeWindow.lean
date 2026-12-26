import Std
namespace TFCD

-- True marks a place where the two predicted bits differ.
def swDistance : List Bool → Nat
  | [] => 0
  | true :: xs => swDistance xs + 1
  | false :: xs => swDistance xs

-- An observation at a matching bit costs zero or one to both paths.
-- When the predictions differ, a binary observation must match one.
inductive swLosses : List Bool → Nat → Nat → Prop where
  | nil : swLosses [] 0 0
  | hit : swLosses xs a b → swLosses (false :: xs) a b
  | miss : swLosses xs a b → swLosses (false :: xs) (a+1) (b+1)
  | first : swLosses xs a b → swLosses (true :: xs) (a+1) b
  | second : swLosses xs a b → swLosses (true :: xs) a (b+1)

theorem swTriangle (h : swLosses xs a b) : swDistance xs ≤ a+b := by
  induction h <;> simp only [swDistance] <;> omega

theorem swWitness (xs : List Bool) (a b : Nat) (h : swDistance xs = a+b) :
    swLosses xs a b := by
  induction xs generalizing a b with
  | nil =>
    simp only [swDistance] at h
    have u : a = 0 := by omega
    have v : b = 0 := by omega
    subst a
    subst b
    exact .nil
  | cons x xs ih =>
    cases x with
    | false => exact .hit (ih a b h)
    | true =>
      simp only [swDistance] at h
      cases a with
      | succ c => exact .first (ih c b (by omega))
      | zero =>
        cases b with
        | zero => omega
        | succ c => exact .second (ih 0 c (by omega))

theorem swExact (xs : List Bool) (u v : Nat) :
    (∃ a b, swLosses xs a b ∧ a ≤ u ∧ b ≤ v) ↔ swDistance xs ≤ u+v := by
  constructor
  · rintro ⟨a,b,h,i,j⟩
    have := swTriangle h
    omega
  · intro h
    refine ⟨min (swDistance xs) u,swDistance xs-u,swWitness _ _ _ ?_,?_,?_⟩ <;> omega

theorem swBoundary (n b : Nat) : n ≤ b+b ↔ n/2 ≤ b ∧ n-n/2 ≤ b := by omega

theorem swGain (n e : Int) : e - max 0 (2*e-n) = min e (n-e) := by omega

theorem swExchange (x y keep : Int) (h : x ≤ y) :
    keep-y ≤ keep-x := by omega

theorem swLate (old change : Nat) (h : old ≤ 2*change) :
    ¬ (old > change + change) := by omega

theorem swUnique (g p : Nat) :
    (∃ b, g ≤ b ∧ b < p) ↔ g < p := by
  constructor
  · rintro ⟨b,h,i⟩
    omega
  · intro h
    exact ⟨g,Nat.le_refl g,h⟩

theorem swMonotone (d p e : Nat) (h : d ≤ p+1) (h' : p ≤ d)
    (can : 2*e < d) : 2*e < p ∨ (d = 2*e+1 ∧ p = 2*e) := by omega

theorem swInvisible (xs : List Bool) (h : swDistance xs = 0) :
    swLosses xs 0 0 := swWitness _ _ _ h

end TFCD
#print axioms TFCD.swTriangle
#print axioms TFCD.swWitness
#print axioms TFCD.swExact
#print axioms TFCD.swBoundary
#print axioms TFCD.swGain
#print axioms TFCD.swExchange
#print axioms TFCD.swLate
#print axioms TFCD.swUnique
#print axioms TFCD.swMonotone
#print axioms TFCD.swInvisible
