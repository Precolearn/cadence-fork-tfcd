import Std

/- Exact arithmetic about two measured score vectors. Neither the fitted
   weights nor a solver's numeric accuracy are assumed by this development. -/
namespace TFCD

def blend (a b t : Rat) : Rat := (1-t)*a+t*b

theorem revisionMargin {a b t m : Rat}
    (h : m ≤ a) (k : m ≤ b) (u : 0 ≤ t) (v : t ≤ 1) :
    m ≤ blend a b t := by
  have z : 0 ≤ 1-t := by grind
  have := Rat.mul_le_mul_of_nonneg_left h z
  have := Rat.mul_le_mul_of_nonneg_left k u
  unfold blend
  grind

theorem revisionLead {a b c d t m e s r : Rat}
    (h : m ≤ a-c) (k : m ≤ b-d) (u : 0 ≤ t) (v : t ≤ 1)
    (enough : 2*e < m) (left : -e ≤ s) (right : r ≤ e) :
    blend c d t + r < blend a b t + s := by
  have bound := revisionMargin h k u v
  unfold blend at *
  grind

theorem revisionWinner {n : Nat} (a b noise : Fin n → Rat) (winner : Fin n)
    (m e t : Rat) (u : 0 ≤ t) (v : t ≤ 1) (enough : 2*e < m)
    (initial : ∀ j, j ≠ winner → m ≤ a winner-a j)
    (finalScore : ∀ j, j ≠ winner → m ≤ b winner-b j)
    (bounded : ∀ j, -e ≤ noise j ∧ noise j ≤ e) :
    ∀ j, j ≠ winner →
        blend (a j) (b j) t + noise j < blend (a winner) (b winner) t + noise winner := by
  intro j hn
  exact revisionLead (initial j hn) (finalScore j hn) u v enough (bounded winner).1 (bounded j).2

#print axioms TFCD.revisionMargin
#print axioms TFCD.revisionLead
#print axioms TFCD.revisionWinner
end TFCD
