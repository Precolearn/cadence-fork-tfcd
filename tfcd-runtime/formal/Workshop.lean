import Std

namespace TFCD

/-- Agreement on a set of lower positive and upper negative witnesses.
    Both predicates are fixed throughout the observations. -/
theorem shopBoundary {α : Type} (below : α → α → Prop)
    (p q approved : α → Prop)
    (positive : ∀ x, p x → ∃ y, approved y ∧ p y ∧ below y x)
    (negative : ∀ x, ¬p x → ∃ y, approved y ∧ ¬p y ∧ below x y)
    (mono : ∀ x y, below x y → q x → q y)
    (tested : ∀ y, approved y → (p y ↔ q y)) : p = q := by
  funext x
  apply propext
  constructor
  · intro hx
    obtain ⟨y, hy, py, sub⟩ := positive x hx
    exact mono y x sub ((tested y hy).mp py)
  · intro qx
    by_cases hx : p x
    · exact hx
    obtain ⟨y, hy, ny, sub⟩ := negative x hx
    exact False.elim (ny ((tested y hy).mpr (mono x y sub qx)))

/-- No analogue is required for a deduction accepted by all surviving local
    hypotheses. The true rule has to be among the survivors. -/
theorem shopAgreement {α β : Type} (candidate : α → Prop) (predict : α → β → Prop)
    (truth : α) (sample : β) (answer : Prop) (live : candidate truth)
    (consensus : ∀ r, candidate r → (predict r sample ↔ answer)) :
    predict truth sample = answer := by
  exact propext (consensus truth live)

/-- Expanding the local evidence cannot bring back a disallowed dependency. -/
theorem shopRevoke {α : Type} (v w : α → Nat) (use : α → Prop)
    (edge : α) (needed : use edge) (changed : v edge ≠ w edge) :
    (∀ i, use i → v i = w i) = False := by
  exact propext ⟨fun h => changed (h edge needed), False.elim⟩

/-- Every ordinary boundary check still gets a slot under one extra check in four. -/
theorem shopCoverage (n : Nat) :
    ∃ slot : Nat, slot % 4 ≠ 3 ∧ slot - slot / 4 = n ∧ slot ≤ 2 * n := by
  exact ⟨n + n / 3, by omega, by omega, by omega⟩

/-- A path never receives new movement credit from the size of the remaining plan. -/
theorem shopCredit (total consumed request : Nat)
    (within : consumed ≤ total) (paid : request ≤ total - consumed) :
    consumed + request ≤ total ∧ total - (consumed + request) = total - consumed - request := by
  omega

def shopContains (a b : Nat) : Bool := (a &&& b) == a

def shopLamp (terms : List Nat) (mask : Nat) : Bool :=
  terms.any fun t => shopContains t mask

def shopCovered (lamp : Nat) (terms points : List Nat) : Bool :=
  points.all (fun w => (w &&& lamp) == 0) &&
  (List.range 256).all fun m =>
    (m &&& lamp) != 0 || (if shopLamp terms m then
        points.any fun w => shopLamp terms w && shopContains w m
      else
        points.any fun w => !(shopLamp terms w) && shopContains m w)

#print axioms TFCD.shopBoundary
#print axioms TFCD.shopAgreement
#print axioms TFCD.shopRevoke
#print axioms TFCD.shopCoverage
#print axioms TFCD.shopCredit
end TFCD
