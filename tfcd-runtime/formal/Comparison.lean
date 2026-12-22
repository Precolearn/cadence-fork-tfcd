import Std

namespace TFCD

/-- A list records agreement with one fixed comparator, newest answer first. -/
def disagreements : List Bool → Nat
  | [] => 0
  | ok :: rest => disagreements rest + if ok then 0 else 1

/-- Membership of one comparator in the exact and at-most-one-error sets. -/
def compareState : List Bool → Bool × Bool
  | [] => (true, true)
  | ok :: rest =>
    let (perfect, live) := compareState rest
    (perfect && ok, perfect || (live && ok))

theorem compareCount (xs : List Bool) :
    ((compareState xs).1 = true ↔ disagreements xs = 0) ∧
    ((compareState xs).2 = true ↔ disagreements xs ≤ 1) := by
  induction xs with
  | nil => simp [compareState, disagreements]
  | cons x xs ih =>
    cases x <;> simp [compareState, disagreements, ih.1, ih.2] <;> omega

theorem compareSurvival {xs : List Bool} (bound : disagreements xs ≤ 1) :
    (compareState xs).2 = true := by
  exact (compareCount xs).2.mpr bound

theorem compareAgreement {H V : Type} (record : H → List Bool) (answer : H → V)
    (correct : H) (bound : disagreements (record correct) ≤ 1)
    (output : V) (unanimous : ∀ h, (compareState (record h)).2 = true → answer h = output) :
    answer correct = output := by
  exact unanimous correct (compareSurvival bound)

def prefer (a b : Nat) := if a = 0 then b else a

theorem comparePriority {H K : Type} (left : H → List Bool) (right : K → List Bool)
    (f : H → Nat) (g : K → Nat) (a : H) (b : K)
    (first : disagreements (left a) ≤ 1) (second : disagreements (right b) ≤ 1)
    (answer : Nat) (unanimous : ∀ h k, (compareState (left h)).2 = true →
      (compareState (right k)).2 = true → prefer (f h) (g k) = answer) :
    prefer (f a) (g b) = answer := by
  exact unanimous a b (compareSurvival first) (compareSurvival second)

#print axioms TFCD.compareCount
#print axioms TFCD.compareSurvival
#print axioms TFCD.compareAgreement
#print axioms TFCD.comparePriority

end TFCD
