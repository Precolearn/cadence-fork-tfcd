import Std
namespace TFCD

def iqToken (n left : Nat) (wish : Bool) : Nat :=
  if left = 0 then 0 else if left = n then 2 else if wish then 1 else 0

def iqSpent (c : Nat) : Nat := if c = 0 then 0 else 1

def iqSchedule (left : Nat) : List Bool → List Nat
  | [] => []
  | w :: ws =>
    let c := iqToken (ws.length+1) left w
    c :: iqSchedule (left-iqSpent c) ws

theorem iqBefore (n left : Nat) (w : Bool) (xs : List Bool) (e : xs.length = n) :
    (iqSchedule left (w :: xs)).head? = some (iqToken (n+1) left w) := by
  simp [iqSchedule,e]

theorem iqDeadline (n : Nat) (w : Bool) : iqToken (n+1) (n+1) w = 2 := by
  simp [iqToken]

theorem iqSpare (n left : Nat) (h : 0 < left) (p : left < n) (w : Bool) :
    iqToken n left w = if w then 1 else 0 := by
  simp [iqToken, show left ≠ 0 by omega, show left ≠ n by omega]

theorem iqFeasible (n left : Nat) (p : left ≤ n+1) (w : Bool) :
    iqSpent (iqToken (n+1) left w) ≤ left ∧
    left - iqSpent (iqToken (n+1) left w) ≤ n := by
  unfold iqToken
  split
  · simp [iqSpent] <;> omega
  · split
    · simp [iqSpent]; omega
    · split <;> simp [iqSpent] <;> omega

theorem iqEvery (xs : List Bool) (left : Nat) (p : left ≤ xs.length) :
    ((iqSchedule left xs).map iqSpent).sum = left := by
  induction xs generalizing left with
  | nil => simp at p; simp [iqSchedule,p]
  | cons w ws ih =>
    rw [List.length_cons] at p
    have h := iqFeasible ws.length left p w
    simp only [iqSchedule, List.map_cons, List.sum_cons]
    rw [ih _ h.2]
    omega

theorem iqSize (xs : List Bool) (left : Nat) :
    (iqSchedule left xs).length = xs.length := by
  induction xs generalizing left with
  | nil => rfl
  | cons w ws ih => simp [iqSchedule,ih]

theorem iqFull (xs : List Bool) :
    iqSchedule xs.length xs = List.replicate xs.length 2 := by
  induction xs with
  | nil => rfl
  | cons w ws ih => simp [iqSchedule, iqDeadline, iqSpent, ih, List.replicate_succ]

theorem iqEight (xs : List Bool) (h : xs.length = 32) :
    ((iqSchedule 8 xs).map iqSpent).sum = 8 := iqEvery xs 8 (by omega)

theorem iqBlock (xs : List Bool) (h : xs.length = 4) :
    ((iqSchedule 1 xs).map iqSpent).sum = 1 := iqEvery xs 1 (by omega)

theorem iqForcedWitness : iqSchedule 1 [false,false,false,true] = [0,0,0,2] ∧
    iqSchedule 1 [false,false,false,false] = [0,0,0,2] := by decide

end TFCD

#print axioms TFCD.iqBefore
#print axioms TFCD.iqDeadline
#print axioms TFCD.iqSpare
#print axioms TFCD.iqFeasible
#print axioms TFCD.iqEvery
#print axioms TFCD.iqSize
#print axioms TFCD.iqFull
#print axioms TFCD.iqEight
#print axioms TFCD.iqBlock
#print axioms TFCD.iqForcedWitness
