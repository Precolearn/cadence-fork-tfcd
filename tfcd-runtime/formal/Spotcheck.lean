import Std

namespace TFCD

def draws : Nat → List Nat → List (List Nat)
| 0, _ => [[]]
| k + 1, xs => xs.flatMap fun a => (draws k (xs.erase a)).map (a :: ·)

def falling : Nat → Nat → Nat
| _, 0 => 1
| m, k + 1 => m * falling (m-1) k

theorem spotCount (k : Nat) (xs : List Nat) :
    (draws k xs).length = falling xs.length k := by
  induction k generalizing xs with
  | zero => rfl
  | succ n ih =>
    rw [draws, List.length_flatMap, falling]
    have aux : xs.map (fun a => ((draws n (xs.erase a)).map (a :: ·)).length) =
        xs.map (Function.const Nat (falling (xs.length - 1) n)) := by
      apply List.map_congr_left
      intro a ha
      rw [List.length_map, ih, List.length_erase_of_mem ha]
      rfl
    rw [aux, List.map_const, List.sum_replicate_nat]

private theorem filterBranches (xs : List Nat) (g : Nat → Bool)
    (f : Nat → List (List Nat)) :
    xs.flatMap (fun a => if g a then f a else []) = (xs.filter g).flatMap f := by
  induction xs with
  | nil => rfl
  | cons x xs ih => cases hx : g x <;> simp [List.filter, hx, ih]

theorem spotAvoid (k : Nat) (xs : List Nat) (ok : Nat → Bool) :
    (draws k xs).filter (fun t => t.all ok) = draws k (xs.filter ok) := by
  induction k generalizing xs with
  | zero => simp [draws]
  | succ n ih =>
    rw [draws, List.filter_flatMap, draws, ← filterBranches]
    congr 1
    funext a
    cases ha : ok a <;> simp [List.filter_map, Function.comp_def, ha, List.erase_filter, ih]

theorem spotBound (k : Nat) (xs : List Nat) (ok : Nat → Bool)
    (accept : List Nat → Bool)
    (covered : ∀ t, accept t = true → ∀ a ∈ t, ok a = true) :
    ((draws k xs).filter accept).length ≤ falling (xs.filter ok).length k := by
  rw [← spotCount, ← spotAvoid]
  have sub : ((draws k xs).filter (fun t => t.all ok)).filter accept =
      (draws k xs).filter accept := by
    rw [List.filter_filter]
    congr 1
    funext t
    cases h : accept t with
    | false => simp
    | true => simp [List.all_eq_true.mpr (covered t h)]
  rw [← sub]
  apply List.length_filter_le

end TFCD

#print axioms TFCD.spotCount
#print axioms TFCD.spotAvoid
#print axioms TFCD.spotBound
