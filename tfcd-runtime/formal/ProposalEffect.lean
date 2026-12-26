import Std
namespace TFCD

def peHit (z y : Bool) : Int := if z == y then 1 else 0
def peAdv (d h y : Bool) : Int := peHit d y - peHit h y
def peVote (d h y : Bool) : Int :=
  if d == h then 0 else if d == y then 1 else -1
def peWeight (wins losses : Int) := 2*wins - (wins + losses)

theorem peIdentity (d h y : Bool) : peAdv d h y = peVote d h y := by
  cases d <;> cases h <;> cases y <;> decide

theorem peReconstruct (z d y : Bool) : ((d == z) == (z == y)) = (d == y) := by
  cases z <;> cases d <;> cases y <;> decide

theorem peDifference (wins losses : Int) : peWeight wins losses = wins-losses := by
  unfold peWeight
  omega

theorem peThreshold (wins losses : Int) : peWeight wins losses ≥ 2 ↔ losses+2 ≤ wins := by
  rw [peDifference]
  omega

theorem peStatic (x h y : Bool) : peAdv x h y - peAdv x h y = 0 := by omega

theorem peHistories (x d h y : Bool) :
    peAdv x h y - peAdv d h y = peHit x y - peHit d y := by
  unfold peAdv
  omega

def peTake (early late : Bool) : Int :=
  (if early then (1:Int) else 0) + (if !early && late then (1:Int) else 0)

theorem peTwo (early late : Bool) : peTake early late ≤ 1 := by
  cases early <;> cases late <;> decide

theorem peHigh : peTake true true < 1+1 := by decide

def peThree (a b c : Bool) : Int :=
  peTake a b + (if !a && c then (1:Int) else 0)

theorem peSkip : peThree true true true = 1 ∧ peThree false true true = 2 := by decide

theorem peFirst (u v : Bool) : peThree true u v < peThree false true true := by
  cases u <;> cases v <;> decide

theorem peHistoryBound (changed wins losses : Int) (h : wins + losses ≤ changed)
    (hu : 0 ≤ wins) (hv : 0 ≤ losses) :
    -changed ≤ wins - losses ∧ wins - losses ≤ changed := by omega

end TFCD

#print axioms TFCD.peIdentity
#print axioms TFCD.peReconstruct
#print axioms TFCD.peDifference
#print axioms TFCD.peThreshold
#print axioms TFCD.peStatic
#print axioms TFCD.peHistories
#print axioms TFCD.peTwo
#print axioms TFCD.peHigh
#print axioms TFCD.peSkip
#print axioms TFCD.peFirst
#print axioms TFCD.peHistoryBound
