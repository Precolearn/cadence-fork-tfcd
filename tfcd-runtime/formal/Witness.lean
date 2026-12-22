import Std

namespace TFCD

abbrev Inputs (α : Type) := α → Prop
abbrev Gate (α : Type) := Inputs α → α → Prop

/-- Build a finite sequence from no materials. Learned observations are not
    assumed to have created inventory. -/
inductive Make {α : Type} (allow : Inputs α) (rule : Gate α) : Inputs α → Prop where
  | start : Make allow rule (fun _ => False)
  | add {stock : Inputs α} {item : α} :
      Make allow rule stock → allow item → rule stock item →
      Make allow rule (fun j => stock j ∨ j = item)

def Obtain {α : Type} (allow : Inputs α) (rule : Gate α) (target : α) : Prop :=
  ∃ stock, Make allow rule stock ∧ stock target

/-- A proof using only tested positives can be replayed against any fixed
    gate that agrees on the tested prefixes. No monotonicity is needed. -/
theorem freshPath {α : Type} (allow : Inputs α) (tested real : Gate α)
    (truthful : ∀ s i, tested s i → real s i) (target : α)
    (recorded : Obtain allow tested target) :
    Obtain allow real target = True := by
  apply propext
  constructor
  · exact fun _ => True.intro
  intro _
  obtain ⟨s, made, reached⟩ := recorded
  refine ⟨s, ?_, reached⟩
  clear reached
  induction made with
  | start => exact .start
  | @add prior item _ ok seen ih => exact .add ih ok (truthful prior item seen)

/-- Even granting all other allowed materials, no item can be first in
    this set. This argument requires monotonicity of the *actual* gate. -/
theorem freshCut {α : Type} (allow cut : Inputs α) (real : Gate α)
    (mono : ∀ s t : Inputs α, (∀ i, s i → t i) → ∀ i, real s i → real t i)
    (checked : ∀ i, cut i → ¬real (fun j => allow j ∧ ¬cut j) i)
    (target : α) (inside : cut target) :
    Obtain allow real target = False := by
  apply propext
  refine ⟨?_, False.elim⟩
  rintro ⟨s, made, reached⟩
  suffices invariant : ∀ i, s i → allow i ∧ ¬cut i from
    (invariant target reached).2 inside
  clear reached
  induction made with
  | start => exact fun _ h => False.elim h
  | @add prior item _ ok enabled ih =>
    intro j hj
    rcases hj with already | rfl
    · exact ih j already
    · exact ⟨ok, fun h => checked _ h (mono prior _ ih _ enabled)⟩

/-- An excluded target cannot be reached, including the zero-test case. -/
theorem freshExcluded {α : Type} (allow : Inputs α) (real : Gate α) (target : α)
    (excluded : ¬allow target) : Obtain allow real target = False := by
  apply propext
  refine ⟨?_, False.elim⟩
  rintro ⟨s, made, reached⟩
  suffices invariant : ∀ i, s i → allow i from excluded (invariant target reached)
  clear reached
  induction made with
  | start => exact fun _ h => False.elim h
  | add _ ok _ ih =>
    intro j hj
    rcases hj with already | rfl
    · exact ih j already
    · exact ok

/-- A single inhibitor defeats the extrapolation from a negative on the
    maximal available stock. -/
def inhibits (mask : Nat) : Bool := mask % 2 == 0

theorem freshLimit : inhibits 127 = false ∧ inhibits 0 = true := by
  simp [inhibits]

#print axioms TFCD.freshPath
#print axioms TFCD.freshCut
#print axioms TFCD.freshExcluded
#print axioms TFCD.freshLimit
end TFCD
