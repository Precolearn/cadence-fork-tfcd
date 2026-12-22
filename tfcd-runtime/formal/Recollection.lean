import Std

namespace TFCD

/-- Cap is strictly larger than every local index, including at a shared join. -/
theorem recallNew (cap i d : Nat) (ok : i < cap) :
    i < min cap d ↔ i < d := by omega

theorem recallOld (cap i j d : Nat) (ok : i < cap) (past : j < i) :
    min cap d = i - j ↔ d = i - j := by omega

/-- A zero at the first position of a new recording cannot pass either interior test. -/
theorem recallBreak (i : Nat) :
    ¬(i < 0 ∨ ∃ j, j < i ∧ 0 = i - j) := by omega

def previous {A : Type} (x : Nat → A) (i : Nat) (p : Option Nat) : Prop :=
  match p with
  | none => ∀ j, j < i → x i ≠ x j
  | some k => k < i ∧ x i = x k ∧ ∀ j, k < j → j < i → x i ≠ x j

/-- The sequence of previous local occurrences fixes every equality inside a clause. -/
theorem recallShape {A B : Type} (x : Nat → A) (y : Nat → B) (n : Nat)
    (h : ∀ i, i < n → ∃ p, previous x i p ∧ previous y i p) :
    ∀ i, i < n → ∀ j, j < i → (x i = x j ↔ y i = y j) := by
  intro i
  induction i using Nat.strongRecOn with
  | ind i ih =>
    intro si j sj
    obtain ⟨p,hx,hy⟩ := h i si
    cases p with
    | none =>
      exact iff_of_false (hx j sj) (hy j sj)
    | some k =>
      obtain ⟨sk,xe,xn⟩ := hx
      obtain ⟨_,ye,yn⟩ := hy
      by_cases lt : k < j
      · exact iff_of_false (xn j lt sj) (yn j lt sj)
      rw [xe,ye]
      by_cases eq : k = j
      · simp only [eq]
      exact ih k sk (by omega) j (by omega)

theorem recallConversely {A B : Type} (x : Nat → A) (y : Nat → B) (i : Nat)
    (h : ∀ j, j < i → (x i = x j ↔ y i = y j))
    (p : Option Nat) (hx : previous x i p) : previous y i p := by
  cases p with
  | none => exact fun j hj he => hx j hj ((h j hj).mpr he)
  | some k =>
    obtain ⟨sk,xe,xn⟩ := hx
    exact ⟨sk,(h k sk).mp xe,fun j sj ji he => xn j sj ji ((h j ji).mpr he)⟩

/-- Fixed width, with starts listed in chronological order. -/
def earliest (w bound : Nat) : List Nat → Nat
  | [] => 0
  | x :: xs => if bound ≤ x then earliest w (x+w) xs + 1 else earliest w bound xs

/-- Skipping a candidate moves the lower bound to at least its start (automatic
    for sorted lists). Taking it blocks its entire half-open interval. -/
inductive Fits (w : Nat) : Nat → List Nat → Nat → Prop where
  | nil (b : Nat) : Fits w b [] 0
  | skip {b x xs k} (rest : Fits w (max b x) xs k) : Fits w b (x :: xs) k
  | take {b x xs k} (ok : b ≤ x) (rest : Fits w (x+w) xs k) :
    Fits w b (x :: xs) (k+1)

theorem recallAttains (w b : Nat) (xs : List Nat) :
    Fits w b xs (earliest w b xs) := by
  induction xs generalizing b with
  | nil => exact Fits.nil _
  | cons x xs ih =>
    rw [earliest]
    split
    · exact Fits.take (by assumption) (ih _)
    · apply Fits.skip
      rw [Nat.max_eq_left (by omega)]
      exact ih _

/-- Advancing the threshold by one width can forgo at most one interval. -/
theorem recallDominates {w b k : Nat} {xs : List Nat} (h : Fits w b xs k) :
    ∀ t, (t ≤ b → k ≤ earliest w t xs) ∧ (t ≤ b+w → k ≤ earliest w t xs + 1) := by
  induction h with
  | nil => intro t; exact ⟨fun _ => Nat.zero_le _, fun _ => Nat.zero_le _⟩
  | @skip b x xs k _ ih =>
    intro t
    rw [earliest]
    split
    · have h := (ih (x+w)).2 (by omega)
      omega
    · have h := ih t
      omega
  | @take b x xs k ok _ ih =>
    intro t
    rw [earliest]
    split
    · have h := (ih (x+w)).1 (by omega)
      omega
    · have h := ih t
      omega

theorem recallOptimal {w b k : Nat} {xs : List Nat} (h : Fits w b xs k) :
    k ≤ earliest w b xs := (recallDominates h b).1 (Nat.le_refl _)

#print axioms recallNew
#print axioms recallOld
#print axioms recallBreak
#print axioms recallShape
#print axioms recallConversely
#print axioms recallAttains
#print axioms recallDominates
#print axioms recallOptimal

end TFCD
