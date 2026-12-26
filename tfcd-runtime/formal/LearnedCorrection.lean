import Std
namespace TFCD

def lcLow (wins sent : Int) := 2*wins-sent

theorem lcIssue (w s : Int) (h : 0 ≤ lcLow w s) : -1 ≤ lcLow w (s+1) := by
  unfold lcLow at *; omega

theorem lcPost (w s : Int) : lcLow (w+1) s = lcLow w s + 2 := by
  unfold lcLow; omega

theorem lcTruth (w s a : Int) (h : w ≤ a) : lcLow w s ≤ a-(s-a) := by
  unfold lcLow; omega

theorem lcReserve (posted sent pending : Int) :
    lcLow posted (sent+pending) = lcLow posted sent - pending := by
  unfold lcLow; omega

theorem lcFloor (w s : Int) (h : lcLow w s = -1) :
    lcLow w (s+1) < -1 := by unfold lcLow at *; omega

theorem lcBoth (w s u p : Int) (h : 0 ≤ lcLow w s) (k : 0 ≤ lcLow u p) :
    -1 ≤ lcLow w (s+1) ∧ -1 ≤ lcLow u (p+1) := ⟨lcIssue w s h, lcIssue u p k⟩

theorem lcRollback (n : Int) (h : 2 ≤ n) : n * (-1) < -1 := by
  simp; omega

theorem lcLate (i t : Nat) : i+4 < t ↔ i+5 ≤ t := by omega

theorem lcReceipt (sent label : Bool) :
    (if sent = label then sent else !sent) = label := by
  cases sent <;> cases label <;> decide

theorem lcTwo (home remote y : Bool) (h : home ≠ remote) :
    home ≠ y ↔ remote = y := by
  cases home <;> cases remote <;> cases y <;> simp_all

theorem lcSplit (current future : Int) : current+future-current=future := by omega

theorem lcCount : 64 + (676 - 64)/4 + 31 = 248 := by decide

theorem lcFirst (n w : Nat) :
    4*(w+1)*2 > 4*(n+2) ↔ 2*w > n := by omega

theorem lcMispair (x y : Nat) (h : x ≠ y) :
    x+y=y+x ∧ (x,y) ≠ (y,x) := by
  constructor
  · omega
  · intro e; exact h (congrArg Prod.fst e)

theorem lcOverconfident : (9-8)^2+(9-8)^2+8^2 > (9-6)^2+(9-6)^2+6^2 ∧
    8*2 > 9 ∧ 6*2 > 9 := by decide

end TFCD

#print axioms TFCD.lcIssue
#print axioms TFCD.lcPost
#print axioms TFCD.lcTruth
#print axioms TFCD.lcReserve
#print axioms TFCD.lcFloor
#print axioms TFCD.lcBoth
#print axioms TFCD.lcRollback
#print axioms TFCD.lcLate
#print axioms TFCD.lcReceipt
#print axioms TFCD.lcTwo
#print axioms TFCD.lcSplit
#print axioms TFCD.lcCount
#print axioms TFCD.lcFirst
#print axioms TFCD.lcMispair
#print axioms TFCD.lcOverconfident
