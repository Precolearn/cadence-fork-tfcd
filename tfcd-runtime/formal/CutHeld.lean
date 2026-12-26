import Std
namespace TFCD

def heldValid (xs : List Int) : Prop := ∀ x ∈ xs, 0 ≤ x
instance (xs : List Int) : Decidable (heldValid xs) := by unfold heldValid; infer_instance

theorem heldVeto (xs : List Int) (x : Int) (h : x ∈ xs) (neg : x < 0) : ¬ heldValid xs :=
  by
    intro all
    have := all x h
    omega

theorem heldAppend (xs ys : List Int) : heldValid (xs ++ ys) ↔ heldValid xs ∧ heldValid ys := by
  simp only [heldValid, List.mem_append]
  constructor
  · intro h
    exact ⟨fun x hx => h x (.inl hx), fun y hy => h y (.inr hy)⟩
  · rintro ⟨h, g⟩ x (hx|hy)
    · exact h x hx
    · exact g x hy

theorem heldWorst (xs : List Int) (x : Int) (atx : x ∈ xs)
    (floor : ∀ y ∈ xs, x ≤ y) : heldValid xs ↔ 0 ≤ x :=
  ⟨fun h => h x atx, fun ok y hy => Int.le_trans ok (floor y hy)⟩

theorem heldTies (a b : Int) (le : a ≤ b) (ge : b ≤ a) : a = b := by omega

theorem heldFirst (s : Nat → Int) (i j : Nat) (h : ∀ t, t < i → s i < s t)
    (g : s i = s j) : i ≤ j := by
  by_cases p : j < i
  · have := h j p; omega
  omega

def heldPiece (a b x : Int) := a ≤ x ∧ x < b
instance (a b x : Int) : Decidable (heldPiece a b x) := by unfold heldPiece; infer_instance

theorem heldJoin (a b c x : Int) (h : a ≤ b) (g : b ≤ c) :
    (heldPiece a b x ∨ heldPiece b c x) ↔ heldPiece a c x := by unfold heldPiece; omega

theorem heldRight (a b c : Int) (h : b < c) :
    ¬ heldPiece a b b ∧ heldPiece b c b := by unfold heldPiece; omega

theorem heldGap (a b c d : Int) (h : b < c) :
    ¬ heldPiece a b b ∧ ¬ heldPiece c d b := by unfold heldPiece; omega

theorem heldSlice (a b c d x : Int) (le : a ≤ c) (ge : d ≤ b) (h : heldPiece c d x) :
    heldPiece a b x := by unfold heldPiece at *; omega

theorem heldProfile (s : Int → List Int) (a b : Int)
    (h : ∀ t, heldPiece a b t → s t = s a) (t : Int) (p : heldPiece a b t) :
    heldValid (s t) ↔ heldValid (s a) := by rw [h t p]

end TFCD

#print axioms TFCD.heldVeto
#print axioms TFCD.heldAppend
#print axioms TFCD.heldWorst
#print axioms TFCD.heldTies
#print axioms TFCD.heldFirst
#print axioms TFCD.heldJoin
#print axioms TFCD.heldRight
#print axioms TFCD.heldGap
#print axioms TFCD.heldSlice
#print axioms TFCD.heldProfile
