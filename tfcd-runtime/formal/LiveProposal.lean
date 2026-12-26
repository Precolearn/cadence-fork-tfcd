import Std
namespace TFCD

def lpHit (a y : Bool) : Int := if a == y then 1 else 0

def lpDirect (ready ok : Bool) (credit : Int) (h d : Bool) : Bool :=
  if ready && ok && decide (credit ≥ 0) then d else h

def lpCost (z h y : Bool) : Int := lpHit z y - lpHit h y

theorem lpSame (h y : Bool) : lpCost h h y = 0 := by simp [lpCost]

theorem lpWin (d h y : Bool) (diff : d ≠ h) :
    lpCost d h y = if d == y then 1 else -1 := by
  cases d <;> cases h <;> cases y <;> first | contradiction | rfl

theorem lpReject (ready ok : Bool) (credit : Int) (h d : Bool) (low : credit < 0) :
    lpDirect ready ok credit h d = h := by
  simp [lpDirect,show ¬ credit ≥ 0 by omega]

theorem lpOneOf (ready ok : Bool) (credit : Int) (h d : Bool) :
    lpDirect ready ok credit h d = d ∨ lpDirect ready ok credit h d = h := by
  unfold lpDirect
  split <;> simp

theorem lpNeverFlip (ready : Bool) (credit : Int) (h d : Bool) :
    lpDirect ready false credit h d = h := by simp [lpDirect]

theorem lpRange (z h y : Bool) : -1 ≤ lpCost z h y ∧ lpCost z h y ≤ 1 := by
  cases z <;> cases h <;> cases y <;> decide

theorem lpProtect (ready ok : Bool) (credit : Int) (h d y : Bool) (start : -1 ≤ credit) :
    -1 ≤ credit + lpCost (lpDirect ready ok credit h d) h y := by
  by_cases bad : credit < 0
  · rw [lpReject ready ok credit h d bad, lpSame]
    omega
  · have bound := lpRange (lpDirect ready ok credit h d) h y
    omega

theorem lpPool :
    let gain := lpCost true false true
    let loss := lpCost true false false
    0 ≤ gain ∧ 0 ≤ gain + loss ∧ -1 ≤ gain + loss + loss ∧ loss + loss < -1 := by
  decide

theorem lpNotMarginal :
    lpHit true true + lpHit true false = 1 ∧
    lpCost true false true + lpCost true true false = 1 ∧
    lpCost true true true + lpCost true false false = -1 := by decide

theorem lpCounterfactual (d h z y : Bool) :
    lpCost d h y - lpCost z h y = lpHit d y - lpHit z y := by
  unfold lpCost
  omega

end TFCD

#print axioms TFCD.lpSame
#print axioms TFCD.lpWin
#print axioms TFCD.lpReject
#print axioms TFCD.lpOneOf
#print axioms TFCD.lpNeverFlip
#print axioms TFCD.lpRange
#print axioms TFCD.lpProtect
#print axioms TFCD.lpPool
#print axioms TFCD.lpNotMarginal
#print axioms TFCD.lpCounterfactual
