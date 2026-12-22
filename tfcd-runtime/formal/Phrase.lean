import Std

namespace TFCD

/-- A latent program spells a list of whole arguments, in order, allowing repeats. -/
def spell {I W : Type} (program : List I) (args : I → List W) : List W :=
  program.flatMap args

theorem phraseBind {I J W : Type} (p : List I) (children : I → List J) (args : J → List W) :
    spell (spell p children) args = spell p (fun i => spell (children i) args) := by
  simp only [spell, List.flatMap_assoc]

/-- Change the coding on the effects, leaving the program untouched. -/
theorem phraseTransport {I W V : Type} (p : List I) (args : I → List W) (code : W → V) :
    (spell p args).map code = spell p (fun i => (args i).map code) := by
  induction p with
  | nil => rfl
  | cons i rest ih =>
    simp only [spell, List.flatMap_cons, List.map_append] at *
    rw [ih]

/-- Repeating just the second argument differs from repeating the pair. -/
theorem phraseScope {W : Type} (a b : List W) (nonempty : a ≠ []) :
    a ++ b ++ b ≠ (a ++ b) ++ (a ++ b) := by
  intro eq
  have l := congrArg List.length eq
  simp only [List.length_append] at l
  have pos : 0 < a.length := List.length_pos_iff.mpr nonempty
  omega

/-- A common transcript admits no deterministic exact answer in both worlds. -/
theorem phraseTwins {X Y : Type} (a b : X → Y) (facts : List X) (q : X)
    (predict : List (X × Y) → X → Option Y)
    (same : ∀ x ∈ facts, a x = b x) (diff : a q ≠ b q) :
    predict (facts.map (fun x => (x,a x))) q ≠ some (a q) ∨
    predict (facts.map (fun x => (x,b x))) q ≠ some (b q) := by
  have equal : facts.map (fun x => (x,a x)) = facts.map (fun x => (x,b x)) :=
    List.map_congr_left fun x h => by rw [same x h]
  rw [equal]
  by_cases h : predict (facts.map (fun x => (x,b x))) q = some (a q)
  · right
    rw [h]
    exact fun h' => diff (Option.some.inj h')
  · exact Or.inl h

def fitsExamples {X Y : Type} (f : X → Y) (rows : List (X × Y)) : Prop :=
  ∀ row ∈ rows, f row.1 = row.2

/-- With exactly two surviving meanings, one discriminating demonstration suffices
    to eliminate the wrong one under exact consistency. -/
theorem phraseSeparate {X Y : Type} (a b f : X → Y) (rows : List (X × Y)) (q : X)
    (two : f = a ∨ f = b) (diff : a q ≠ b q)
    (correct : fitsExamples a rows) :
    fitsExamples f ((q,a q)::rows) ↔ f = a := by
  constructor
  · intro ok
    rcases two with h | h
    · exact h
    · have observed : f q = a q := ok (q,a q) (by simp)
      rw [h] at observed
      exact (diff observed.symm).elim
  · intro h
    rw [h]
    intro row hr
    rcases List.mem_cons.mp hr with head | tail
    · rw [head]
    · exact correct row tail

#print axioms phraseBind
#print axioms phraseTransport
#print axioms phraseScope
#print axioms phraseTwins
#print axioms phraseSeparate

end TFCD
