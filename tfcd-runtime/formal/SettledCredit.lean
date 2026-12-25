import Std

namespace TFCD.Credit

inductive Phase where
  | first
  | second
  | direct
  | single
  deriving DecidableEq

structure Observation where
  correct : Bool
  reply : Bool
  again : Bool
  deriving DecidableEq

def bill (p : Phase) (o : Observation) : Nat :=
  match p with
  | .direct => 0
  | .single => 1
  | _ => if o.reply then 2 else 1

def wrong (p : Phase) (o : Observation) : Nat :=
  (if 0 < bill p o ∧ o.reply ≠ o.correct then 1 else 0) +
  (if bill p o = 2 ∧ o.again ≠ o.correct then 1 else 0)

def accepts (p : Phase) (o : Observation) : Bool :=
  match p with
  | .direct => true
  | .single => o.reply
  | _ => o.reply && o.again

def change (p : Phase) (o : Observation) : Int :=
  if accepts p o then (if o.correct then 1 else -1) else 0

def step (p : Phase) (o : Observation) : Phase :=
  match p with
  | .first => if accepts p o then .second else .first
  | .second => if accepts p o then .direct else .second
  | _ => .single

def reserve (p : Phase) (mistakes : Nat) : Int :=
  match p with
  | .first => 0
  | .second => 1
  | .direct => 2
  | .single => if mistakes = 0 then 1 else 0

end TFCD.Credit

namespace TFCD
open Credit

theorem creditChangeBound (p : Phase) (o : Observation) (n : Nat)
    (ok : n + wrong p o ≤ 1) :
    reserve (step p o) (n + wrong p o) ≤ reserve p n + change p o := by
  obtain ⟨x, y, z⟩ := o
  cases p <;> cases x <;> cases y <;> cases z <;>
    simp [wrong, bill, step, change, accepts, reserve] at * <;>
    split <;> omega

def faults (p : Phase) : List Observation → Nat
  | [] => 0
  | x :: xs => wrong p x + faults (step p x) xs

def gain (p : Phase) : List Observation → Int
  | [] => 0
  | x :: xs => change p x + gain (step p x) xs

def charge (p : Phase) : List Observation → Nat
  | [] => 0
  | x :: xs => bill p x + charge (step p x) xs

theorem creditRemaining (xs : List Observation) (p : Phase) (n : Nat)
    (ok : n + faults p xs ≤ 1) :
    0 ≤ reserve p n + gain p xs := by
  induction xs generalizing p n with
  | nil =>
    cases p <;> simp [gain, reserve] <;> split <;> omega
  | cons x xs ih =>
    simp only [faults] at ok
    have h := creditChangeBound p x n (by omega)
    have t := ih (step p x) (n + wrong p x) (by omega)
    rw [gain]
    omega

theorem creditPrefixSafe (xs : List Observation) (ok : faults .first xs ≤ 1) :
    0 ≤ gain .first xs := by
  simpa [reserve] using creditRemaining xs .first 0 (by omega)

end TFCD

#print axioms TFCD.creditChangeBound
#print axioms TFCD.creditRemaining
#print axioms TFCD.creditPrefixSafe
