import Std

namespace TFCD

def mixture : List (Int × Nat) → Int
  | [] => 0
  | (score, times) :: rest => score * times + mixture rest

theorem safeMixture (rows : List (Int × Nat))
    (safe : ∀ item ∈ rows, 0 ≤ item.1) : 0 ≤ mixture rows := by
  induction rows with
  | nil => simp [mixture]
  | cons head tail ih =>
    obtain ⟨s,n⟩ := head
    have a : 0 ≤ s := safe (s,n) (by simp)
    have b := ih (by
      intro t ht
      exact safe t (List.mem_cons_of_mem _ ht))
    exact Int.add_nonneg (Int.mul_nonneg a (by omega)) b

theorem nonposMixture (rows : List (Int × Nat))
    (nonpos : ∀ item ∈ rows, item.1 ≤ 0) : mixture rows ≤ 0 := by
  induction rows with
  | nil => simp [mixture]
  | cons head tail ih =>
    obtain ⟨s,n⟩ := head
    have a : s ≤ 0 := nonpos (s,n) (by simp)
    have b := ih (by
      intro t ht
      exact nonpos t (List.mem_cons_of_mem _ ht))
    have c : 0 ≤ (-s) * (n : Int) := Int.mul_nonneg (by omega) (by omega)
    rw [Int.neg_mul] at c
    simp only [mixture]
    omega

theorem negativeVeto (rows : List (Int × Nat))
    (nonpos : ∀ item ∈ rows, item.1 ≤ 0) (safe : 0 ≤ mixture rows) :
    ∀ item ∈ rows, item.1 < 0 → item.2 = 0 := by
  induction rows with
  | nil => simp
  | cons head tail ih =>
    obtain ⟨s,n⟩ := head
    have a : s ≤ 0 := nonpos (s,n) (by simp)
    have b : ∀ item ∈ tail, item.1 ≤ 0 := by
      intro t ht
      exact nonpos t (List.mem_cons_of_mem _ ht)
    have c := nonposMixture tail b
    have d : 0 ≤ (-s) * (n : Int) := Int.mul_nonneg (by omega) (by omega)
    rw [Int.neg_mul] at d
    simp only [mixture] at safe
    intro item h lt
    rcases List.mem_cons.mp h with heq | ht
    · subst item
      simp only at lt ⊢
      by_cases hn : n = 0
      · exact hn
      have hp : 0 < (-s) * (n : Int) := Int.mul_pos (by omega) (by omega)
      rw [Int.neg_mul] at hp
      omega
    · exact ih b (by omega) item ht lt

theorem noGainWithoutBorrow (rows : List (Int × Nat))
    (empty : ∀ item ∈ rows, item.2 = 0) : mixture rows = 0 := by
  induction rows with
  | nil => rfl
  | cons head tail ih =>
    obtain ⟨s,n⟩ := head
    have a : n = 0 := empty (s,n) (by simp)
    have b := ih (by
      intro t ht
      exact empty t (List.mem_cons_of_mem _ ht))
    simp [mixture,a,b]

end TFCD

#print axioms TFCD.safeMixture
#print axioms TFCD.nonposMixture
#print axioms TFCD.negativeVeto
#print axioms TFCD.noGainWithoutBorrow
