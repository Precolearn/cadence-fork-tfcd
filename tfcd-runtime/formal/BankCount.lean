import Std
namespace TFCD

-- Readouts are compared on the same row, in units of correct predictions.
theorem bcMarginal (own other both : Nat) :
    ((both : Int) + own) - (both + (other : Int)) = (own : Int) - other := by omega
theorem bcPath (a b c : Int) : a-c=(a-b)+(b-c) := by omega
theorem bcAxes (a b c d : Int) : (a-b)-(c-d)=(a-c)-(b-d) := by omega
theorem bcBoth (a b c : Int) (h : a>c) : a>b ∨ b>c := by omega
theorem bcCannotRank : (11:Int)-10>0 ∧ (11:Int)-12<0 := by decide
theorem bcFresh (a b : Int) (h : a>0) (poor : b≤ -a) : b<0 ∧ a+b ≤ 0 := by omega
theorem bcTradeoff : 2*96=3*64 ∧ 3*96>192 ∧ 2*64<192 := by decide
theorem bcExtra (n k : Nat) (h : n≤k) : min k n=n := by omega
theorem bcFilled (n k : Nat) (h : k≤n) : min k n=k := by omega
theorem bcClipped (c : Nat) (ok : c<1) : c=0 := by omega
theorem bcUpdate (i cap : Nat) (h : 1<cap) (valid : i<cap) :
    (i+1)%cap ≠ i := by
  by_cases edge : i+1=cap
  · rw [edge, Nat.mod_self]
    omega
  · rw [Nat.mod_eq_of_lt (by omega : i+1<cap)]
    omega
theorem bcEarly : 64*620 - (60+61+62+63+616*64)=10 := by decide
theorem bcLeave (a b : Int) (h : b≥0) : a-b≤a := by omega

def bcPass (s v : Int) : Bool :=
  decide (0 < s ∧ 7*(1000*s)^2 > 2365^2*v)
theorem bcSign (s v : Int) (p : bcPass s v=true) : 0<s := by
  simp [bcPass] at p
  exact p.1
theorem bcZero (s : Int) (p : 0<s) : bcPass s 0=true := by
  have z : 0 < 1000*s := by omega
  have h : 0 < 7*(1000*s)^2 := Int.mul_pos (by decide) (Int.pow_pos z)
  simp [bcPass,p,h]

end TFCD

#print axioms TFCD.bcMarginal
#print axioms TFCD.bcPath
#print axioms TFCD.bcAxes
#print axioms TFCD.bcBoth
#print axioms TFCD.bcCannotRank
#print axioms TFCD.bcFresh
#print axioms TFCD.bcTradeoff
#print axioms TFCD.bcExtra
#print axioms TFCD.bcFilled
#print axioms TFCD.bcClipped
#print axioms TFCD.bcUpdate
#print axioms TFCD.bcEarly
#print axioms TFCD.bcLeave
#print axioms TFCD.bcSign
#print axioms TFCD.bcZero
