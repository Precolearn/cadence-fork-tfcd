import Std

namespace TFCD

def linkedCredit (proposed issued success : Bool) : Bool :=
  if proposed == issued then success else !success

theorem proposalResult (a i y : Bool) : linkedCredit a i (i == y) = (a == y) := by
  cases a <;> cases i <;> cases y <;> decide

theorem onlyCreditRule (f : Bool → Bool → Bool → Bool)
    (ok : ∀ a i y, f a i (i == y) = (a == y)) : f = linkedCredit := by
  funext a i b
  have h := ok a i (if b then i else !i)
  cases a <;> cases i <;> cases b <;> exact h

theorem complementaryExactly (reply : Bool → Bool) :
    (∀ a i, linkedCredit a i (reply i) = reply a) ↔ reply true = !(reply false) := by
  constructor
  · intro all
    exact (all true false).symm
  · intro diff a i
    cases a <;> cases i <;> simp [linkedCredit, diff]

theorem rawResultWrong (a i y : Bool) :
    (i == y) ≠ (a == y) ↔ a ≠ i := by
  cases a <;> cases i <;> cases y <;> decide

theorem indistinguishableOwner (a y : Bool) :
    (let tied := fun (i : Bool) => i == y
     let echo := fun (_ : Bool) => a == y
     tied a = echo a ∧ tied (!a) ≠ echo (!a)) := by
  cases a <;> cases y <;> decide

theorem oneBitAmbiguity (a i b : Bool) (diff : a ≠ i) :
    ∃ y z : Bool, (i == y) = b ∧ (a == z) = b ∧ (a == y) ≠ (a == z) := by
  refine ⟨if b then i else !i, if b then a else !a, ?_⟩
  cases a <;> cases i <;> cases b <;> first | contradiction | decide

-- The issue decision can depend on all externally visible past state.
def creditRun {S X : Type} (propose : S → X → Bool)
    (issue : S → X → Bool → Bool) (update : S → X → Bool → S) :
    S → List (X × Bool) → List S
  | s, [] => [s]
  | s, (x, y) :: rest =>
    let a := propose s x
    let i := issue s x a
    s :: creditRun propose issue update (update s x (linkedCredit a i (i == y))) rest

theorem everyCreditState {S X : Type} (propose : S → X → Bool)
    (issue : S → X → Bool → Bool) (update : S → X → Bool → S)
    (initial : S) (stream : List (X × Bool)) :
    creditRun propose issue update initial stream =
      creditRun propose (fun _ _ a => a) update initial stream := by
  induction stream generalizing initial with
  | nil => rfl
  | cons xy xs ih =>
    obtain ⟨x, y⟩ := xy
    simp only [creditRun, proposalResult]
    exact congrArg (List.cons initial) (ih _)

end TFCD

#print axioms TFCD.proposalResult
#print axioms TFCD.onlyCreditRule
#print axioms TFCD.complementaryExactly
#print axioms TFCD.rawResultWrong
#print axioms TFCD.indistinguishableOwner
#print axioms TFCD.oneBitAmbiguity
#print axioms TFCD.everyCreditState
