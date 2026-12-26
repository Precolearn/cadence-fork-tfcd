import Std
namespace TFCD

def rsDelta (r p g z u ug : Int) : List Int :=
  [p-r,p-g,p-z,p-u,(p-g)-(u-ug)]

def rsCount (line : List Nat) (place role : Nat) : Nat :=
  ((List.range 10).filter fun i => line[(place+10-i)%10]? == some role).length

theorem rsPairs : 30*29*3*2=5220 := by decide
theorem rsMultiplicity : 400+1780+1840+900+300=5220 ∧
    400+2*1780+3*1840+4*900+5*300=30*6*9*9 := by decide
theorem rsOmit : 60-2*9-9-9=24 ∧ 30-9-9=12 ∧ 30*24=12*60 := by decide
theorem rsVolume : 30*9*596=160920 ∧ 30*9*2*28=15120 := by decide
theorem rsOwn (p g u ug : Int) : (p-g)-(u-ug)=(p-u)-(g-ug) := by omega
theorem rsRepeat (a b u : Int) : (a-u)+(b-u)=a+b-2*u := by omega
theorem rsLeave (a b : Int) : 12*(a+b)=12*a+12*b := by omega
theorem rsSplit (d e : Int) : (d+e)+(d-e)=2*d ∧ (d+e)-(d-e)=2*e := by omega
theorem rsBound (d e cap : Int) (a : cap≤d) (b : cap≤e) : 2*cap≤d+e := by omega
theorem rsBatches (a b c : Int) (x : 0<a) (y : 0<b) (z : 0<c) : 0<a+b+c := by omega
theorem rsReverse : (0:Int)< 2+2-1 ∧ ¬(0:Int)< -1 := by decide
theorem rsReal : (0:Int)< 1964 ∧ (1964:Int)-2226= -262 ∧ (1133:Int)-1389= -256 := by decide
theorem rsExtra : (-262:Int)-2*(-459)=656 ∧ (-256:Int)-2*(-268)=280 := by decide
theorem rsBalance (p g u ug : Int) (h : p<g) (j : u-ug<p-g) :
    0<(p-g)-(u-ug) ∧ p-g<0 := by omega

end TFCD

#print axioms TFCD.rsPairs
#print axioms TFCD.rsMultiplicity
#print axioms TFCD.rsOmit
#print axioms TFCD.rsVolume
#print axioms TFCD.rsOwn
#print axioms TFCD.rsRepeat
#print axioms TFCD.rsLeave
#print axioms TFCD.rsSplit
#print axioms TFCD.rsBound
#print axioms TFCD.rsBatches
#print axioms TFCD.rsReverse
#print axioms TFCD.rsReal
#print axioms TFCD.rsExtra
#print axioms TFCD.rsBalance
