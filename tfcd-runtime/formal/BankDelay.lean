import Std
namespace TFCD

def bdGate (banks width : Nat) := 533+2*(banks+1)+5*(banks*width+24)
def bdBand (low : Bool) (fast slow score : Nat) : Nat :=
  let gate := if !low && 30 ≤ slow then 1000 else 200
  if score ≤ gate then 0 else if slow<30 then 1
  else if fast<1010 then 2 else if fast<1100 then 3 else 4

theorem bdLocator : bdGate 3 64=bdGate 2 96+2 ∧ bdGate 2 64+320=bdGate 2 96 := by decide
theorem bdLow (f s x : Nat) (h : s<30) :
    bdBand true f s x=bdBand false f s x := by
  simp [bdBand, Nat.not_le.mpr h]
theorem bdStrict : bdBand true 1100 30 200=0 ∧ bdBand false 1100 30 1000=0 := by decide
theorem bdLimit : bdBand true 1100 30 201=4 ∧ bdBand false 1100 30 201=0 := by decide
theorem bdEarly : bdBand false 1010 30 1001=3 ∧ bdBand false 1100 30 1001=4 := by decide

def bdJoint (old fresh good loss : Nat) : Bool :=
  decide (old=16 ∧ fresh=128 ∧ good=320 ∧ loss=0)
theorem bdKeep (a b c d : Nat) (h : bdJoint a b c d=true) : d=0 := by
  simp [bdJoint] at h
  omega
theorem bdFail (a b : Nat) : bdJoint a b 319 0=false := by simp [bdJoint]
theorem bdExact (a b c d : Nat) (ha : a≤80) (hb : b≤80) (hc : c≤80) (hd : d≤80)
    (total : a+b+c+d=320) : a=80 ∧ b=80 ∧ c=80 ∧ d=80 := by omega
theorem bdEach (a b : Nat) (h : a+b=0) : a=0 ∧ b=0 := by omega
theorem bdMask : (1:Int)-1=0 ∧ 0< (1:Int) := by decide
theorem bdPaired (ok bothBad fixes regress : Int) :
    (ok+fixes)-(ok+regress)=(bothBad+fixes)-(bothBad+regress) := by omega
theorem bdUnion (both before after : Int) :
    (both+before)+(both+after)-both=both+before+after := by omega
theorem bdWindow : 42+20=62 ∧ 62-20+1=43 := by decide

end TFCD

#print axioms TFCD.bdLocator
#print axioms TFCD.bdLow
#print axioms TFCD.bdStrict
#print axioms TFCD.bdLimit
#print axioms TFCD.bdEarly
#print axioms TFCD.bdKeep
#print axioms TFCD.bdFail
#print axioms TFCD.bdExact
#print axioms TFCD.bdEach
#print axioms TFCD.bdMask
#print axioms TFCD.bdPaired
#print axioms TFCD.bdUnion
#print axioms TFCD.bdWindow
