import Std

namespace TFCD

variable {I A : Type}

-- A support can have several candidate outputs. If p is one, the values
-- off p determine the value at p over the whole support.
def determinedAt (S : (I → A) → Prop) (p : I) : Prop :=
  ∀ x y, S x → S y → (∀ i, i ≠ p → y i = x i) → y p = x p

-- One output, fixed other inputs. An input clamp leaves the result in S.
-- A clamp on the output itself need not be consistent with S.
def response (S : (I → A) → Prop) (p out : I) (x y : I → A) : Prop :=
  y p ≠ x p ∧ (∀ i, i ≠ p → i ≠ out → y i = x i) ∧ (out ≠ p → S y)

theorem changedPositions {S : (I → A) → Prop} {p out : I} {x y : I → A}
    (single : determinedAt S p) (valid : S x) (seen : response S p out x y)
    (i : I) : y i ≠ x i ↔ i = p ∨ i = out := by
  rcases seen with ⟨flip, fixed, driven⟩
  constructor
  · intro changed
    by_cases hp : i = p
    · exact Or.inl hp
    · exact Or.inr (Classical.byContradiction fun ho => changed (fixed i hp ho))
  · rintro (rfl | rfl)
    · exact flip
    · by_cases eq : i = p
      · exact eq ▸ flip
      · intro stayed
        apply flip
        apply single x y valid (driven eq)
        intro j away
        by_cases atOutput : j = i
        · exact atOutput ▸ stayed
        · exact fixed j away atOutput

-- Any candidate output can serve as the button. The result identifies the true
-- direction even if there are more than three sites and values need not be binary.
theorem onePulse {S : (I → A) → Prop} {p out other : I} {x y : I → A}
    (single : determinedAt S p) (valid : S x) (seen : response S p out x y)
    (alternative : response S p other x y) : out = other := by
  have left := changedPositions single valid seen
  have right := changedPositions single valid alternative
  rcases (right out).mp ((left out).mpr (Or.inr rfl)) with heq | done
  · rcases (left other).mp ((right other).mpr (Or.inr rfl)) with same | same
    · exact heq.trans same.symm
    · exact same.symm
  · exact done

theorem passiveAmbiguity {H : Type} (estimator : H → I) {a b : I} (different : a ≠ b)
    {u v : H} (same : u = v) : estimator u ≠ a ∨ estimator v ≠ b := by
  by_cases h : estimator u = a
  · exact Or.inr (fun ok => different (h.symm.trans ((congrArg estimator same).trans ok)))
  · exact Or.inl h

theorem safePrediction {R Action World : Type} (still : R → Prop) {actual : R}
    (included : still actual) (predict : R → Action → World)
    (action : Action) (goal : World → Prop)
    (approved : ∀ r, still r → goal (predict r action)) :
    goal (predict actual action) :=
  approved actual included

theorem symmetricXor (a b c : Bool) :
    ((a = (b ^^ c)) ↔ (b = (a ^^ c))) ∧ ((b = (a ^^ c)) ↔ (c = (a ^^ b))) := by
  cases a <;> cases b <;> cases c <;> decide

-- Both wirings agree on the passive states. At 000, flipping A lights C in
-- the first and leaves C dark in the second.
def pulseA (outputC a b c : Bool) : Bool :=
  if outputC then (!a ^^ b) else c

theorem outdatedDirection :
    pulseA true false false false = true ∧ pulseA false false false false = false := by
  decide

def assign (table key : Nat) : Nat := table / (2^key) % 2
def sample (out table a b c : Nat) : Nat :=
  if out = 0 then assign table (b+2*c) + 2*b + 4*c
  else if out = 1 then a + 2*(assign table (a+2*c)) + 4*c
  else a + 2*b + 4*(assign table (a+2*b))

def pulse (out table a b c key : Nat) : Nat :=
  let x := if key = 0 then 1-a else a
  let y := if key = 1 then 1-b else b
  let z := if key = 2 then 1-c else c
  if key = out then x+2*y+4*z else sample out table x y z

end TFCD

#print axioms TFCD.changedPositions
#print axioms TFCD.onePulse
#print axioms TFCD.passiveAmbiguity
#print axioms TFCD.safePrediction
#print axioms TFCD.symmetricXor
#print axioms TFCD.outdatedDirection
