import Std

namespace TFCD

/-- Distances from one prototype to foreign prototypes. The empty minimum is the cap. -/
def separation (cap : Nat) : List Nat → Nat
  | [] => cap
  | d :: ds => min d (separation cap ds)

private theorem sepBase (cap : Nat) (ds : List Nat) :
    separation cap ds ≤ cap := by
  induction ds with
  | nil => exact Nat.le_refl cap
  | cons d ds ih => simp only [separation]; omega

private theorem sepEntry (cap x : Nat) (ds : List Nat) (h : x ∈ ds) :
    separation cap ds ≤ x := by
  induction ds with
  | nil => simp at h
  | cons d ds ih =>
    simp only [List.mem_cons] at h
    simp only [separation]
    rcases h with eq | old
    · omega
    · have := ih old
      omega

private theorem sepFloor (cap x : Nat) (ds : List Nat)
    (hc : x ≤ cap) (h : ∀ y ∈ ds, x ≤ y) : x ≤ separation cap ds := by
  induction ds with
  | nil => exact hc
  | cons d ds ih =>
    have h₁ := h d (by simp)
    have h₂ := ih (fun y hy => h y (List.mem_cons_of_mem d hy))
    simp only [separation]
    omega

/-- An inherited lower bound is exact if a minimizing witness survives eviction. -/
theorem deltaRetain (cap : Nat) (old kept : List Nat)
    (subset : ∀ y ∈ kept, y ∈ old)
    (witness : separation cap old ∈ kept ∨ separation cap old = cap) :
    separation cap kept = separation cap old := by
  have lower := sepFloor cap (separation cap old) kept (sepBase cap old)
    (fun y h => sepEntry cap y old (subset y h))
  rcases witness with member | top
  · have := sepEntry cap (separation cap old) kept member
    omega
  · have := sepBase cap kept
    omega

/-- Start with a retained minimum, then account for every new foreign vector. -/
theorem deltaMerge (cap : Nat) (old kept fresh : List Nat)
    (subset : ∀ y ∈ kept, y ∈ old)
    (witness : separation cap old ∈ kept ∨ separation cap old = cap) :
    separation (separation cap old) fresh = separation cap (fresh ++ kept) := by
  induction fresh with
  | nil => simpa [separation] using (deltaRetain cap old kept subset witness).symm
  | cons d ds ih => simp only [List.cons_append, separation, ih]

def examine (dirty : Nat → Prop) (i j : Nat) : Prop :=
  dirty i ∧ (¬dirty j ∨ j < i)

/-- A cross-class pair with a changed endpoint is evaluated in exactly one direction. -/
theorem deltaPair (dirty : Nat → Prop) (i j : Nat) (different : i ≠ j) :
    ((examine dirty i j ∨ examine dirty j i) ↔ (dirty i ∨ dirty j)) ∧
      ¬(examine dirty i j ∧ examine dirty j i) := by
  unfold examine
  by_cases a : dirty i <;> by_cases b : dirty j <;> simp [a,b] <;> omega

#print axioms TFCD.deltaRetain
#print axioms TFCD.deltaMerge
#print axioms TFCD.deltaPair
end TFCD
