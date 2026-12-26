import Std

namespace TFCD

def ftFunds (k b w l u f : Int) := k+b+w-l-u-2*min f w

-- Among w reported successes any min(f,w) could actually have failed.
theorem ftLow (k b w l u f a z t : Int) (haz : a ≤ w) (ha : a ≤ f)
    (hz : 0 ≤ z) (ht : 0 ≤ t) :
    ftFunds k b w l u f ≤ k+b+w-l-u-2*a+2*z+2*t := by
  unfold ftFunds
  omega

theorem ftSharp (k b w l u f : Int) :
    k+b+w-l-u-2*(min f w)+2*0+2*0 = ftFunds k b w l u f := by
  unfold ftFunds
  omega

theorem ftNext (k b w l u f : Int) :
    0 ≤ ftFunds k b w l (u+1) f ↔ 1 ≤ ftFunds k b w l u f := by
  unfold ftFunds
  omega

theorem ftLoss (k b w l u f : Int) :
    ftFunds k b w (l+1) u f = ftFunds k b w l (u+1) f := by
  unfold ftFunds
  omega

theorem ftFirst (k b l u : Int) :
    ftFunds k b 1 l u 1 = ftFunds k b 0 l (u+1) 1 := by
  unfold ftFunds
  omega

theorem ftLater (k b w l u f : Int) (hw : f ≤ w) :
    ftFunds k b (w+1) l u f = ftFunds k b w l (u+1) f + 2 := by
  unfold ftFunds
  omega

theorem ftRestore (k b w l u : Int) (hw : 1 ≤ w) :
    ftFunds k b w l u 0 = ftFunds k b w l u 1 + 2 := by
  unfold ftFunds
  omega

theorem ftSpent (k b w l u f : Int) (hw : w ≤ f) :
    ftFunds k b w l u f = k+b-(w+l+u) := by
  unfold ftFunds
  omega

theorem ftStuck (k b w l u : Int) (h : k+b = 1)
    (hs : w+l+u = 1) (hl : 0 ≤ l) (hu : 0 ≤ u) :
    ftFunds k b w l u 1 = 0 := by
  unfold ftFunds
  omega

theorem ftStart (k b f : Int) :
    ftFunds k b f 0 0 f ≥ 1 ↔ k+b ≥ f+1 := by
  unfold ftFunds
  omega

theorem ftFirstRisk (a : Int) (bound : a ≤ 1) :
    -2 ≤ 0-2*a := by omega

theorem ftLineRisk (a : Int) (bound : a ≤ 1) :
    -3 ≤ -1-2*a := by omega

theorem ftSix (first second : Nat) (h : first+5 ≤ second) :
    6 ≤ second+1 := by omega

theorem ftSeven (first second third : Nat) (h : first+5 ≤ second) (later : second < third) :
    7 ≤ third+1 := by omega

end TFCD
#print axioms TFCD.ftLow
#print axioms TFCD.ftSharp
#print axioms TFCD.ftNext
#print axioms TFCD.ftLoss
#print axioms TFCD.ftFirst
#print axioms TFCD.ftLater
#print axioms TFCD.ftRestore
#print axioms TFCD.ftSpent
#print axioms TFCD.ftStuck
#print axioms TFCD.ftStart
#print axioms TFCD.ftFirstRisk
#print axioms TFCD.ftLineRisk
#print axioms TFCD.ftSix
#print axioms TFCD.ftSeven
