import Std

namespace TFCD

def triadVisits (solo i : Fin 3) : Nat :=
  (if solo = i then 1 else 0) + 1 + (if solo = i then 0 else 1)

theorem perChannel (solo i : Fin 3) : triadVisits solo i = 2 := by
  unfold triadVisits
  split <;> decide

-- The outstanding credit belongs to the current triad and expires after its second request.
def cost (audit : Bool) : List Nat := if audit then [1,3,2] else [2,2,2]

theorem budgetPrefix (audit : Bool) (n : Nat) :
    ((cost audit).take n).sum ≤ 2 * ((cost audit).take n).length ∧
    (cost audit).sum = 6 := by
  cases audit <;> cases n with
  | zero => decide
  | succ n =>
    cases n with
    | zero => decide
    | succ n =>
      cases n with
      | zero => decide
      | succ n => simp [cost]

-- General finite or infinite domains. Verification requires seeing every input.
theorem exhaustiveLaw {X : Type} (world law : X → Bool) (reported : X → Bool → Prop)
    (sound : ∀ x b, reported x b → world x = b)
    (covered : ∀ x, reported x (law x)) : world = law := by
  funext x
  exact sound x (law x) (covered x)

-- Both possible outputs must agree at a shared first input to discard the second input.
theorem omitSecond (g : Bool → Bool → Bool) :
    (∃ f : Bool → Bool, ∀ x y, g x y = f x) ↔
    (∀ x, g x false = g x true) := by
  constructor
  · rintro ⟨f,h⟩ x
    exact (h x false).trans (h x true).symm
  · intro h
    refine ⟨fun x => g x false, ?_⟩
    intro x y
    cases y
    · rfl
    · exact (h x).symm

variable {State Rule : Type}

def possible (seen : State → Prop) (fits : Rule → State → Prop)
    (enabled : Rule → Prop) (x : State) : Prop :=
  seen x ∧ ∀ r, enabled r → fits r x

theorem forcedBit (seen : State → Prop) (fits : Rule → State → Prop)
    (enabled : Rule → Prop) (bit : State → Bool) (actual : State)
    (evidence : seen actual) (correct : ∀ r, enabled r → fits r actual)
    (answer : Bool) (forced : ∀ x, possible seen fits enabled x → bit x = answer) :
    bit actual = answer := forced actual ⟨evidence, correct⟩

-- Contradiction on a partial observation refutes at least one table, not necessarily all.
theorem jointConflict (seen : State → Prop) (fits : Rule → State → Prop)
    (enabled : Rule → Prop) (actual : State) (evidence : seen actual)
    (empty : ¬ ∃ x, possible seen fits enabled x) :
    ∃ r, enabled r ∧ ¬ fits r actual := by
  apply Classical.byContradiction
  intro none
  apply empty
  refine ⟨actual, evidence, ?_⟩
  intro r onRule
  apply Classical.byContradiction
  intro bad
  exact none ⟨r,onRule,bad⟩

-- One audit on the second observation of a triad per twelve received observations.
-- A rule that is wrong on every subsequent full sample must mismatch by the next audit.
theorem auditGap (block a b : Nat) (left : a < 4) (right : b < 4)
    (agrees : Nat → Prop)
    (stale : ∀ t, 12 * block + 3 * a + 2 < t → ¬ agrees t) :
    ∃ t, t = 12 * (block + 1) + 3 * b + 2 ∧
      12 * block + 3 * a + 2 < t ∧ t ≤ 12 * block + 3 * a + 2 + 21 ∧ ¬ agrees t := by
  refine ⟨_, rfl, ?_, ?_, stale _ ?_⟩ <;> omega

def output (n k : Nat) : Nat := n / (2^k) % 2
def varying (n flip : Nat) : Bool :=
  [0,1,2,3].any (fun k => output n k != output n (k ^^^ flip))

end TFCD

#print axioms TFCD.perChannel
#print axioms TFCD.budgetPrefix
#print axioms TFCD.exhaustiveLaw
#print axioms TFCD.omitSecond
#print axioms TFCD.forcedBit
#print axioms TFCD.jointConflict
#print axioms TFCD.auditGap
