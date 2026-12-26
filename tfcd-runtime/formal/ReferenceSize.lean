import Std
namespace TFCD

def rzValue (wins losses missed avoided : Int) : Int :=
  wins - losses - missed + avoided

theorem rzPartition (w l m a : Int) :
    rzValue w l m a = (w-m) - (l-a) := by unfold rzValue; omega

theorem rzHelps (w l m a : Int) :
    w-l < rzValue w l m a ↔ m < a := by unfold rzValue; omega

theorem rzChange (w l m a x y n b : Int) :
    rzValue w l m a - rzValue x y n b = (w-l-(x-y)) - (m-n) + (a-b) := by
  unfold rzValue
  omega

theorem rzFirst (w l later : Nat) (h : later ≤ w) :
    l + later ≤ w + l ∧ w + l - (l + later) = w - later := by omega

theorem rzLocked (w l : Nat) (atFloor : (w:Int) - l = -1) : l = w + 1 := by omega

theorem rzZero (m a : Int) : rzValue 0 0 m a = 0 ↔ m = a := by
  unfold rzValue
  omega

theorem rzNoSupport (w l : Nat) (h : w+l = 0) : w = 0 ∧ l = 0 := by omega

theorem rzSample (a b c : Nat) (eq : a+b = c) (half : a = b) :
    2*b = c := by omega

theorem rzSameStart :
    rzValue 3 1 0 0 = 2 ∧ rzValue 3 1 3 0 = -1 := by decide

end TFCD

#print axioms TFCD.rzPartition
#print axioms TFCD.rzHelps
#print axioms TFCD.rzChange
#print axioms TFCD.rzFirst
#print axioms TFCD.rzLocked
#print axioms TFCD.rzZero
#print axioms TFCD.rzNoSupport
#print axioms TFCD.rzSample
#print axioms TFCD.rzSameStart
