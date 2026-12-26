import Std
namespace TFCD

def boQuota (j k c : Nat) : Nat := 1 + if (j+k)%9/3=c then 1 else 0
def boCount (j c : Nat) : Nat := ((List.range 9).map fun k => boQuota j k c).sum
def boSize (p n : Nat) : Nat := 3*p+3*n+3

theorem boPerClass : boSize 2 1 = 12 ∧ boSize 1 2 = 12 := by decide
theorem boReserve : 6*3 + 3*2 = 24 ∧ 6*3^2+3*2^2 = 66 := by decide
theorem boScale (m : Nat) (tight : 9 * m = 8 * 24) : False := by omega
theorem boUnits (m q : Nat) (ok : 9 * m = 12 * q) : q % 3 = 0 := by omega

-- Six three-row owners each with a majority of two, three two-row owners with opposite labels.
theorem boMoved : 9*2 = 18 ∧ 3^6 * 2^3 = 5832 := by decide
theorem boNegative : (24:Int)-2*18 = -12 := by decide
theorem boRotateThree (a b c : Int) :
    2*a+2*b+2*c = 2*(a+b+c) := by omega
theorem boRotateTwo (a b : Int) : 3*a+3*b = 3*(a+b) := by omega
theorem boCenter (x : Int) : x+(1-x)=1 := by omega

-- Outcomes are binary. The first loss belongs to the policy that made the choice.
def boFollow (debt gain : Int) := if debt < 0 then debt else debt + gain
theorem boCap (d g : Int) (h : -1 ≤ d) (k : -1 ≤ g) : -1 ≤ boFollow d g := by
  unfold boFollow
  split <;> omega
theorem boLock (d g : Int) (h : d < 0) : boFollow d g = d := by
  simp [boFollow, h]
theorem boHome (c r h : Int) (bound : c-r ≥ -1) (paid : r-h ≥ -1) : c-h ≥ -2 := by omega
theorem boSharp : (1:Int)-2 = -1 ∧ (2:Int)-3 = -1 ∧ (1:Int)-3 < -1 := by decide
theorem boSuffix (common x y : Int) : (common+x)-(common+y)=x-y := by omega
theorem boLabels (e d ep dp : Int) : e-d=(e-ep)-(d-dp)+(ep-dp) := by omega
end TFCD

#print axioms TFCD.boPerClass
#print axioms TFCD.boReserve
#print axioms TFCD.boScale
#print axioms TFCD.boUnits
#print axioms TFCD.boMoved
#print axioms TFCD.boNegative
#print axioms TFCD.boRotateThree
#print axioms TFCD.boRotateTwo
#print axioms TFCD.boCenter
#print axioms TFCD.boCap
#print axioms TFCD.boLock
#print axioms TFCD.boHome
#print axioms TFCD.boSharp
#print axioms TFCD.boSuffix
#print axioms TFCD.boLabels
