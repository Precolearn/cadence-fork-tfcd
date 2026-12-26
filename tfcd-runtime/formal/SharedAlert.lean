import Std
namespace TFCD

def alertWindow (t j : Nat) : Prop := j + 5 ≤ t ∧ t ≤ j + 12

theorem alertReceipt (j t : Nat) (h : alertWindow t j) : j+4 < t := by
  unfold alertWindow at h
  omega

theorem alertEnd (t j : Nat) (h : t ≤ 679) (p : j ≥ 675) : ¬ alertWindow t j := by
  unfold alertWindow
  omega

theorem alertFirst (j : Nat) : alertWindow (j+5) j ∧ ¬ alertWindow (j+4) j := by
  unfold alertWindow
  omega

theorem alertLast (j : Nat) : alertWindow (j+12) j ∧ ¬ alertWindow (j+13) j := by
  unfold alertWindow
  omega

theorem alertCount (m n u v : Nat) (a : m = n+u) (b : n = v+680) :
    m = u+v+680 := by omega

theorem alertBounds (known lost total unseen : Nat)
    (h : total = known+lost) (p : lost ≤ unseen) :
    known ≤ total ∧ total ≤ known+unseen := by omega

theorem alertGain (a b j : Int) (w : a ≤ j) (p : b ≥ 0) : a-b ≤ j := by omega

theorem alertCommon (j l h y : Bool) :
    ((if h = y then 1 else 0) - (if j = y then 1 else 0) : Int) =
    ((if l = y then 1 else 0) - (if j = y then 1 else 0) : Int) +
    ((if h = y then 1 else 0) - (if l = y then 1 else 0) : Int) := by omega

theorem alertBinary (j l y : Bool) (h : j ≠ l) : (j = y ↔ l ≠ y) := by
  cases j <;> cases l <;> cases y <;> simp_all

theorem alertClock (kept all : Nat) (h : kept ≤ all) (p : kept ≥ 2) : all ≥ 2 := by omega

theorem alertLoss (x y : Nat) (h : x ≤ 5) (p : y ≥ 2821) :
    x + 2816 ≤ y := by omega

theorem alertMissed (on uncovered : Nat) (h : on + uncovered = 11) (p : on = 1) :
    uncovered = 10 := by omega

theorem alertBlindMass (s h : Nat) (p : s ≤ 11*h) : s ≤ h*11 := by omega

theorem alertBound (n h s : Nat) (p : s ≤ 11*h) (q : 20*s > 11*n) : 20*h > n := by omega

end TFCD

#print axioms TFCD.alertReceipt
#print axioms TFCD.alertEnd
#print axioms TFCD.alertFirst
#print axioms TFCD.alertLast
#print axioms TFCD.alertCount
#print axioms TFCD.alertBounds
#print axioms TFCD.alertGain
#print axioms TFCD.alertCommon
#print axioms TFCD.alertBinary
#print axioms TFCD.alertClock
#print axioms TFCD.alertLoss
#print axioms TFCD.alertMissed
#print axioms TFCD.alertBlindMass
#print axioms TFCD.alertBound
