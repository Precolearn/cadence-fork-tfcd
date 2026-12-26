import Std

namespace TFCD

-- A query can be repaired individually, or one stale answer can repair a whole block.
def csPrice (bad good : Nat) (old : Bool) : Nat :=
  if old then 1 + good else bad

def csCost (bad good : Nat) : Nat := min bad (1 + good)

theorem csLower (bad good : Nat) (old : Bool) :
    csCost bad good ≤ csPrice bad good old := by
  cases old <;> simp [csCost, csPrice] <;> omega

theorem csOpt (bad good : Nat) :
    ∃ old, csPrice bad good old = csCost bad good := by
  by_cases h : bad ≤ 1 + good
  · exact ⟨false, by simp [csPrice, csCost]; omega⟩
  · exact ⟨true, by simp [csPrice, csCost]; omega⟩

def csSum (blocks : List (Nat × Nat)) : Nat :=
  (blocks.map fun p => csCost p.1 p.2).sum

theorem csHamming (blocks : List (Nat × Nat)) :
    csSum blocks ≤ (blocks.map Prod.fst).sum := by
  induction blocks with
  | nil => simp [csSum]
  | cons p tail ih =>
    simp only [csSum, List.map_cons, List.sum_cons, csCost] at *
    omega

theorem csOne (bad good : Nat) : csCost bad good ≤ 1 ↔ bad ≤ 1 ∨ good = 0 := by
  unfold csCost
  omega

theorem csXor (m n e f : Bool) :
    (m ^^ e) = (n ^^ f) ↔ (m ^^ n) = (e ^^ f) := by
  cases m <;> cases n <;> cases e <;> cases f <;> decide

-- Errors may include whole old-answer blocks and need not be the same in each world.
theorem csCollision {ι : Type} (m n : ι → Bool) (ok : (ι → Bool) → Prop) :
    (∃ e f, ok e ∧ ok f ∧ ∀ i, (m i ^^ e i) = (n i ^^ f i)) ↔
    (∃ e f, ok e ∧ ok f ∧ ∀ i, (m i ^^ n i) = (e i ^^ f i)) := by
  constructor
  · rintro ⟨e, f, he, hf, h⟩
    exact ⟨e, f, he, hf, fun i => (csXor _ _ _ _).mp (h i)⟩
  · rintro ⟨e, f, he, hf, h⟩
    exact ⟨e, f, he, hf, fun i => (csXor _ _ _ _).mpr (h i)⟩

-- Against a global flip starting later, only the affected prefix and unaffected suffix differ.
def csDiff (prefixAffected prefixOther totalOther : Nat) : Nat :=
  prefixAffected + (totalOther - prefixOther)

theorem csThree (a b : Nat) : 3 ≤ csDiff a b 3 ↔ b ≤ a ∨ 3 ≤ a := by
  unfold csDiff
  omega

theorem csSix (a b fixed global : Nat)
    (hf : fixed ≤ a) (hg : global ≤ b) (df : 3 ≤ fixed) (dg : 3 ≤ global) :
    6 ≤ a + b := by omega

theorem csOrder (a b preA preB : Nat)
    (size : a+b = 6) (hf : 3 ≤ a) (hg : 3 ≤ b) (valid : preB ≤ b) :
    3 ≤ csDiff preA preB b ↔ preB ≤ preA := by
  unfold csDiff
  omega

-- One post-onset receipt per tick, j arrives just before decision j+d.
theorem csDelay (a b k d t : Nat) (n : 6 ≤ a+b)
    (visible : k + d + a + b ≤ t + 1) : k + d + 5 ≤ t := by omega

theorem csNoEight (k t : Nat) (observed : k + 4 + 5 ≤ t) : k + 8 < t := by omega

theorem csBoth (a b : Nat) (first : Bool) (hf : 3 ≤ a) (hg : 3 ≤ b)
    (localA : 3 ≤ csDiff first.toNat (!first).toNat b)
    (localB : 3 ≤ csDiff (!first).toNat first.toNat a) : 7 ≤ a+b := by
  cases first <;> simp [csDiff, Bool.toNat] at * <;> omega

end TFCD

#print axioms TFCD.csLower
#print axioms TFCD.csOpt
#print axioms TFCD.csHamming
#print axioms TFCD.csOne
#print axioms TFCD.csXor
#print axioms TFCD.csCollision
#print axioms TFCD.csThree
#print axioms TFCD.csSix
#print axioms TFCD.csOrder
#print axioms TFCD.csDelay
#print axioms TFCD.csNoEight
#print axioms TFCD.csBoth
