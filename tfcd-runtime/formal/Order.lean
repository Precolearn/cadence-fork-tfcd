import Std

namespace TFCD

/-- One rule on one observation. The two flags count zero and exactly one disagreement. -/
def step (s : Bool × Bool) (ok : Bool) : Bool × Bool :=
  (s.1 && ok, (s.2 && ok) || (s.1 && !ok))

def scan : List Bool → Bool × Bool
| [] => (true, false)
| ok :: tail => step (scan tail) ok

def errors : List Bool → Nat
| [] => 0
| ok :: tail => errors tail + if ok then 0 else 1

theorem orderCategories (l : List Bool) :
    ((scan l).1 = true ↔ errors l = 0) ∧ ((scan l).2 = true ↔ errors l = 1) := by
  induction l with
  | nil => simp [scan, errors]
  | cons ok l ih =>
    cases ok <;> simp [scan, errors, step, ih.1, ih.2]

def keep (l : List Bool) : Bool := (scan l).1 || (scan l).2

theorem orderRetained (l : List Bool) :
    keep l = true ↔ errors l ≤ 1 := by
  simp [keep, (orderCategories l).1, (orderCategories l).2]
  omega

variable {Rule Event : Type}

def agrees (r : Rule → Event → Bool) (h : Rule) (a : List (Event × Bool)) :=
    a.map (fun p => r h p.1 == p.2)

/-- Whenever the target rule is available, one incorrect answer cannot cause
    a wrong unanimous reading. This says nothing about the existence of a reading. -/
theorem orderConsensus (r : Rule → Event → Bool) (actual : Rule) (a : List (Event × Bool))
    (x : Event) (v : Bool) (budget : errors (agrees r actual a) ≤ 1)
    (h : ∀ t, keep (agrees r t a) = true → r t x = v) :
    r actual x = v :=
  h actual ((orderRetained _).mpr budget)

theorem orderMustCheck (r : Rule → Event → Bool) (actual : Rule) (a : List (Event × Bool))
    (budget : errors (agrees r actual a) ≤ 1)
    (conflict : ∀ t, (scan (agrees r t a)).1 ≠ true) :
    (scan (agrees r actual a)).2 = true := by
  have notZero := mt (orderCategories (agrees r actual a)).1.mpr (conflict actual)
  exact (orderCategories _).2.mpr (by omega)

/-- An inconsistent answer set with one disagreement can be reconciled by removing
    one observation. This does not establish that a particular correction is true. -/
theorem orderRemedy (l : List Bool) (bad : errors l = 1) :
    ∃ p q : List Bool, l = p ++ (false :: q) ∧ (scan (p ++ q)).1 = true := by
  induction l with
  | nil => simp [errors] at bad
  | cons ok l ih =>
    cases ok with
    | false =>
      simp [errors] at bad
      exact ⟨[], l, rfl, (orderCategories _).1.mpr bad⟩
    | true =>
      simp [errors] at bad
      obtain ⟨p, q, hp, hs⟩ := ih bad
      exact ⟨true :: p, q, by simp [hp], by simpa [scan, step] using hs⟩

theorem orderCombined (r : Rule → Event → Bool) (f g : Rule)
    (a b : List (Event × Bool)) (x : Event) (negate : Bool)
    (fa : errors (agrees r f a) ≤ 1)
    (gb : errors (agrees r g b) ≤ 1)
    (first : ∀ t, keep (agrees r t a) = true → r t x = true)
    (second : ∀ t, keep (agrees r t b) = true → r t x = !negate) :
    (r f x && (r g x != negate)) = true := by
  rw [orderConsensus r f a x true fa first, orderConsensus r g b x (!negate) gb second]
  cases negate <;> decide

#print axioms orderCategories
#print axioms orderRetained
#print axioms orderConsensus
#print axioms orderMustCheck
#print axioms orderRemedy
#print axioms orderCombined

end TFCD
