import Std

namespace TFCD

/-- True is agreement of one fixed rule with this reply. Newest reply first. -/
def costOfReplies : List Bool → Nat
  | [] => 0
  | x::xs => costOfReplies xs + if x then 0 else 1

def permitted (limit : Nat) : List Bool → Bool
  | [] => true
  | x::xs =>
    match limit with
    | 0 => x && permitted 0 xs
    | j+1 => permitted j xs || (x && permitted (j+1) xs)

theorem challengeBound (limit : Nat) (xs : List Bool) :
    permitted limit xs = true ↔ costOfReplies xs ≤ limit := by
  induction xs generalizing limit with
  | nil => simp [permitted, costOfReplies]
  | cons x xs ih =>
    cases limit <;> cases x <;> simp [permitted, costOfReplies, ih] <;> omega

theorem challengeMembership (x : Bool) (xs : List Bool) :
    (permitted 1 xs || (permitted 2 xs && x)) = true ↔ costOfReplies (x::xs) ≤ 2 := by
  cases x <;> simp [challengeBound, costOfReplies] <;> omega

theorem challengeConsensus {H V : Type} (log : H → List Bool) (answer : H → V)
    (correct : H) (output : V) (limit : Nat) (inRange : costOfReplies (log correct) ≤ limit)
    (agree : ∀ h, permitted limit (log h) = true → answer h = output) :
    answer correct = output := by
  exact agree correct ((challengeBound limit (log correct)).mpr inRange)

theorem challengeAbstain {H : Type} (log : H → List Bool) (limit : Nat)
    (noneLeft : ∀ h, permitted limit (log h) = false) :
    ∀ h, limit < costOfReplies (log h) := by
  intro h
  have enough := challengeBound limit (log h)
  rw [noneLeft h] at enough
  simp at enough
  exact enough

#print axioms TFCD.challengeBound
#print axioms TFCD.challengeMembership
#print axioms TFCD.challengeConsensus
#print axioms TFCD.challengeAbstain
end TFCD
