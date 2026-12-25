import Std

namespace TFCD

-- One nonnegative entry per trajectory, in nonincreasing order.
-- A true bit spends that trajectory's one permitted raw fault.
def damage : List Nat → List Bool → Nat
  | [], _ => 0
  | _, [] => 0
  | l :: ls, b :: bs => (if b then l else 0) + damage ls bs

theorem oneMore (cap : Nat) (xs : List Nat) (k : Nat) (all : ∀ v ∈ xs, v ≤ cap) :
    (xs.take (k+1)).sum ≤ cap + (xs.take k).sum := by
  induction xs generalizing k with
  | nil => simp
  | cons x rest ih =>
    have a := all x (by simp)
    cases k with
    | zero => simpa
    | succ k =>
      have t := ih k (fun v hv => all v (by simp [hv]))
      simp only [List.take_succ_cons, List.sum_cons]
      omega

theorem sortedWorst (xs : List Nat) (bits : List Bool)
    (sorted : xs.Pairwise (· ≥ ·)) :
    damage xs bits ≤ (xs.take (bits.count true)).sum := by
  induction xs generalizing bits with
  | nil => simp [damage]
  | cons x rest ih =>
    obtain ⟨bound, order⟩ := List.pairwise_cons.mp sorted
    cases bits with
    | nil => simp [damage]
    | cons b bs =>
      have step := ih bs order
      cases b with
      | true =>
        simp [damage]
        exact step
      | false =>
        simp [damage]
        apply Nat.le_trans step
        generalize bs.count true = k
        cases k with
        | zero => simp
        | succ k =>
          rw [List.take_succ_cons, List.sum_cons]
          exact oneMore x rest k bound

theorem spendPrefix (xs : List Nat) (k : Nat) :
    damage xs (List.replicate k true) = (xs.take k).sum := by
  induction xs generalizing k with
  | nil => simp [damage]
  | cons x rest ih =>
    cases k <;> simp [damage, List.replicate_succ, ih]

theorem prefixIncreasing (xs : List Nat) (i j : Nat) (h : i ≤ j) :
    (xs.take i).sum ≤ (xs.take j).sum := by
  induction xs generalizing i j with
  | nil => simp
  | cons x rest ih =>
    cases i with
    | zero => simp
    | succ i =>
      cases j with
      | zero => omega
      | succ j =>
        simp only [List.take_succ_cons, List.sum_cons]
        exact Nat.add_le_add_left (ih i j (by omega)) x

theorem firstBreach (xs : List Nat) (k slack : Nat) (sorted : xs.Pairwise (· ≥ ·))
    (affordable : (xs.take k).sum ≤ slack)
    (breach : slack < (xs.take (k+1)).sum) :
    (∀ bits : List Bool, bits.count true ≤ k → damage xs bits ≤ slack) ∧
    (∃ bits : List Bool, bits.count true = k+1 ∧ slack < damage xs bits) := by
  constructor
  · intro bits few
    exact Nat.le_trans (sortedWorst xs bits sorted)
      (Nat.le_trans (prefixIncreasing xs _ k few) affordable)
  · exact ⟨List.replicate (k+1) true, by simp, by rwa [spendPrefix]⟩

end TFCD

#print axioms TFCD.oneMore
#print axioms TFCD.sortedWorst
#print axioms TFCD.spendPrefix
#print axioms TFCD.prefixIncreasing
#print axioms TFCD.firstBreach
