import Std

namespace TFCD

-- A clean transcript records the number of positive votes on each accepted loan.
-- Unqueried loans and those with only negative votes have count zero.
def ownerPositive : List Nat → Nat
  | [] => 0
  | p :: xs => (if p > 0 then 1 else 0) + ownerPositive xs

def ownerDouble : List Nat → Nat
  | [] => 0
  | p :: xs => (if p > 1 then 1 else 0) + ownerDouble xs

-- A world with a fixed total number of wins and a cost in false positive votes.
inductive OwnerWorld : List Nat → Nat → Nat → Prop
  | start : OwnerWorld [] 0 0
  | lost {xs w f} (p : Nat) : OwnerWorld xs w f → OwnerWorld (p :: xs) w (f + p)
  | won {xs w f p} : 0 < p → OwnerWorld xs w f → OwnerWorld (p :: xs) (1 + w) f

def ownerSafe (xs : List Nat) : Prop :=
  ∀ w f, OwnerWorld xs w f → f ≤ 1 → xs.length ≤ 2 * w

def ownerFee (n : Nat) : Nat :=
  min (2 * ((n + 1) / 2)) ((n + 1) / 2 + 2)

theorem ownerCounts (xs : List Nat) :
    ownerDouble xs ≤ ownerPositive xs ∧
    ownerPositive xs + ownerDouble xs ≤ xs.sum := by
  induction xs with
  | nil => simp [ownerDouble, ownerPositive]
  | cons p xs ih =>
    simp only [ownerPositive, ownerDouble, List.sum_cons]
    split <;> split <;> omega

theorem ownerClean (xs : List Nat) :
    OwnerWorld xs (ownerPositive xs) 0 := by
  induction xs with
  | nil => exact .start
  | cons p xs ih =>
    by_cases h : 0 < p
    · simp only [ownerPositive, if_pos h]
      exact .won h ih
    · have e : p = 0 := by omega
      subst p
      simpa [ownerPositive] using OwnerWorld.lost 0 ih

theorem ownerMiss (xs : List Nat) (h : ownerDouble xs < ownerPositive xs) :
    ∃ w, OwnerWorld xs w 1 ∧ w + 1 = ownerPositive xs := by
  induction xs with
  | nil => simp [ownerDouble, ownerPositive] at h
  | cons p xs ih =>
    by_cases single : p = 1
    · subst p
      exact ⟨ownerPositive xs, OwnerWorld.lost 1 (ownerClean xs), by simp [ownerPositive, Nat.add_comm]⟩
    · have smaller : ownerDouble xs < ownerPositive xs := by
        simp only [ownerDouble, ownerPositive] at h
        split at h <;> split at h <;> omega
      obtain ⟨w,world,hw⟩ := ih smaller
      by_cases pos : 0 < p
      · refine ⟨1+w, .won pos world, ?_⟩
        simp only [ownerPositive, if_pos pos]
        omega
      · have e : p = 0 := by omega
        subst p
        exact ⟨w, OwnerWorld.lost 0 world, by simpa [ownerPositive] using hw⟩

theorem ownerStart (p : Nat) (h : ownerSafe [p]) : 2 ≤ p := by
  by_cases small : p ≤ 1
  · have h0 := h 0 (0 + p) (OwnerWorld.lost p .start) (by omega)
    simp at h0
  · omega

theorem ownerNecessary (xs : List Nat) (safe : ownerSafe xs)
    (first : xs.length = 0 ∨ 1 ≤ ownerDouble xs) :
    ownerFee xs.length ≤ xs.sum := by
  have bounds := ownerCounts xs
  have h := safe _ 0 (ownerClean xs) (by omega)
  unfold ownerFee
  by_cases eq : ownerDouble xs = ownerPositive xs
  · omega
  · obtain ⟨w,world,miss⟩ := ownerMiss xs (by omega)
    have drop := safe w 1 world (by omega)
    omega

theorem ownerMonotone {a b : Nat} (h : a ≤ b) : ownerFee a ≤ ownerFee b := by
  unfold ownerFee
  omega

theorem ownerPairedFloor (k late : Nat) (whole early : List Nat)
    (w : ownerSafe whole) (e : ownerSafe early)
    (fw : whole.length = 0 ∨ 1 ≤ ownerDouble whole)
    (fe : early.length = 0 ∨ 1 ≤ ownerDouble early)
    (n : k ≤ whole.length) (m : k ≤ late + early.length) :
    ownerFee k + ownerFee (k - late) ≤ whole.sum + early.sum := by
  exact Nat.add_le_add (Nat.le_trans (ownerMonotone n) (ownerNecessary whole w fw))
    (Nat.le_trans (ownerMonotone (by omega)) (ownerNecessary early e fe))

theorem ownerFirstFee (p final : Nat) (tail : List Nat)
    (atFirst : ownerSafe [p]) (kept : p ≤ final)
    (later : ownerSafe (final :: tail)) :
    ownerFee (1 + tail.length) ≤ (final :: tail).sum := by
  have h : final > 1 := Nat.le_trans (ownerStart p atFirst) kept
  have count : 1 ≤ ownerDouble (final :: tail) := by
    simp [ownerDouble, h]
  simpa [Nat.add_comm] using ownerNecessary (final :: tail) later (Or.inr count)

end TFCD
#print axioms TFCD.ownerCounts
#print axioms TFCD.ownerClean
#print axioms TFCD.ownerMiss
#print axioms TFCD.ownerStart
#print axioms TFCD.ownerNecessary
#print axioms TFCD.ownerMonotone
#print axioms TFCD.ownerPairedFloor
#print axioms TFCD.ownerFirstFee
