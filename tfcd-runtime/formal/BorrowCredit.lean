import Std

namespace TFCD.Borrow

structure Balance where
  available : Nat
  accounted : Bool

structure Event where
  permitted : Bool
  correct : Bool
  first : Bool
  second : Bool

structure Outcome where
  next : Balance
  take : Bool
  fee : Nat

def start : Balance := ⟨0, false⟩

def respond (s : Balance) (o : Event) : Outcome :=
  if s.available > 0 ∧ o.permitted then
    ⟨⟨s.available - 1, s.accounted⟩, true, 0⟩
  else if !o.first then
    ⟨s, false, 1⟩
  else if s.accounted then
    ⟨⟨s.available + 1, true⟩, true, 1⟩
  else if s.available = 0 then
    if o.second then ⟨⟨1, false⟩, true, 2⟩ else ⟨⟨0, true⟩, false, 2⟩
  else
    ⟨⟨s.available - 1, true⟩, true, 1⟩

def mistakes (s : Balance) (e : Event) : Nat :=
  (if 0 < (respond s e).fee ∧ e.first ≠ e.correct then 1 else 0) +
  (if 1 < (respond s e).fee ∧ e.second ≠ e.correct then 1 else 0)

def reward (s : Balance) (e : Event) : Int :=
  if (respond s e).take then (if e.correct then 1 else -1) else 0

-- A first accepted singleton holds back two points until a reply is known wrong.
def potential (s : Balance) (used : Nat) : Int :=
  s.available + (if s.accounted ∧ used = 0 then (2 : Int) else 0)

def faults (s : Balance) : List Event → Nat
  | [] => 0
  | e :: xs => mistakes s e + faults (respond s e).next xs

def gain (s : Balance) : List Event → Int
  | [] => 0
  | e :: xs => reward s e + gain (respond s e).next xs

def charge (s : Balance) : List Event → Nat
  | [] => 0
  | e :: xs => (respond s e).fee + charge (respond s e).next xs

end TFCD.Borrow

namespace TFCD
open Borrow

set_option maxHeartbeats 2000000 in
theorem borrowStep (s : Balance) (e : Event) (n : Nat)
    (ok : n + mistakes s e ≤ 1) :
    potential (respond s e).next (n + mistakes s e) ≤ potential s n + reward s e := by
  obtain ⟨b,h⟩ := s
  obtain ⟨p,y,a,c⟩ := e
  cases b <;> cases h <;> cases p <;> cases y <;> cases a <;> cases c <;>
    simp [mistakes, respond, reward, potential] at * <;> omega

theorem borrowRemainder (xs : List Event) (s : Balance) (n : Nat)
    (ok : n + faults s xs ≤ 1) :
    0 ≤ potential s n + gain s xs := by
  induction xs generalizing s n with
  | nil =>
    simp [potential, gain]
    split <;> omega
  | cons e xs ih =>
    simp only [faults] at ok
    have step := borrowStep s e n (by omega)
    have rest := ih (respond s e).next (n + mistakes s e) (by omega)
    rw [gain]
    omega

theorem borrowPrefixSafe (xs : List Event) (ok : faults start xs ≤ 1) :
    0 ≤ gain start xs := by
  simpa [potential, start] using borrowRemainder xs start 0 (by omega)

end TFCD

#print axioms TFCD.borrowStep
#print axioms TFCD.borrowRemainder
#print axioms TFCD.borrowPrefixSafe
