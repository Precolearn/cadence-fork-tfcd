import Std
namespace TFCD

def stEnter (seen win : Bool) : Bool := seen && win

theorem stWait (w : Bool) : stEnter false w = false := by cases w <;> decide

theorem stEntry (w : Bool) : stEnter true w = w := by cases w <;> decide

theorem stSignal (a z y : Bool) : ((a == z) == (z == y)) = (a == y) := by
  cases a <;> cases z <;> cases y <;> decide

theorem stNested (n small large : Nat) (hs : small ≤ large) (hl : large ≤ n) :
    small ≤ n := Nat.le_trans hs hl

theorem stRoom (available used need : Nat) (h : used+need ≤ available) :
    available-used ≥ need ∧ available-used-need = available-(used+need) := by omega

theorem stFeasible (used available need : Nat) (h : used ≤ available)
    (h2 : need ≤ available-used) : used+need ≤ available := by omega

theorem stSum (all equalSize sameSlots selected : Int) :
    all-selected = (all-equalSize)+(equalSize-sameSlots)+(sameSlots-selected) := by omega

def stNext (balance : Int) (take win : Bool) : Int :=
  if balance < 0 ∨ take=false then balance else balance + (if win then 1 else -1)

theorem stBound (b : Int) (t w : Bool) (h : b ≥ -1) : stNext b t w ≥ -1 := by
  unfold stNext
  split
  · exact h
  · cases w <;> simp <;> omega

theorem stLocked (t w : Bool) : stNext (-1) t w = -1 := by
  simp [stNext]

theorem stOverbooked (personAvailable twice : Nat) (hp : personAvailable=1) (ht : twice=2) :
    ¬ twice ≤ personAvailable := by omega

theorem stLast (w : Bool) : stNext 0 true w = (if w then 1 else -1) := by
  cases w <;> decide

theorem stBlind (take : Bool) :
    (if take then stNext 0 take false else stNext 0 take true) <
      (if take then stNext 0 false false else stNext 0 true true) := by
  cases take <;> decide

end TFCD
#print axioms TFCD.stWait
#print axioms TFCD.stEntry
#print axioms TFCD.stSignal
#print axioms TFCD.stNested
#print axioms TFCD.stRoom
#print axioms TFCD.stFeasible
#print axioms TFCD.stSum
#print axioms TFCD.stBound
#print axioms TFCD.stLocked
#print axioms TFCD.stOverbooked
#print axioms TFCD.stLast
#print axioms TFCD.stBlind
