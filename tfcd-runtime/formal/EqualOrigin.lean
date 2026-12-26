import Std
namespace TFCD

def eoValue (armed : Bool) (earned : Int) := if armed then earned else 0

def eoPair (left right : Bool) (p r : Int) :=
  eoValue left p - eoValue right r

theorem eoBoth (p r : Int) : eoPair true true p r = p-r := rfl

theorem eoNeither (p r : Int) : eoPair false false p r = 0 := by
  simp [eoPair,eoValue]

theorem eoSeparate (l r : Bool) (x y : Int) :
    eoPair l r x y = (if l && r then x-y else 0) +
      (if l && !r then x else 0) - (if !l && r then y else 0) := by
  cases l <;> cases r <;> simp [eoPair,eoValue] <;> omega

theorem eoBaseline (p r h : Int) : (p-h)-(r-h) = p-r := by omega

theorem eoTrap : (3:Int) - 1 > 0 ∧ (3:Int) - 4 < 0 := by decide

theorem eoPerson (p r h : Int) (a : p-h ≥ -1) (b : r-h ≤ 0) : p-r ≥ -1 := by
  omega

theorem eoUnbounded (n : Nat) :
    (0:Int)-0 ≥ -1 ∧ (n:Int)+1-0 ≥ -1 ∧ (0:Int)-((n:Int)+1) < -(n:Int) := by
  omega

def eoChanges (up down : Nat) : Nat := up + down

theorem eoSwaps (up down both n : Nat) (h : up+both=n) (k : down+both=n) :
    eoChanges up down = 2*up := by unfold eoChanges; omega

theorem eoLimit (up down negatives positives : Nat) (h : up=down) (a : up≤negatives) (b : down≤positives) :
    eoChanges up down ≤ 2*min negatives positives := by unfold eoChanges; omega

theorem eoPure (up down negatives positives : Nat) (h : up=down) (a : up≤negatives) (b : down≤positives)
    (c : negatives=0 ∨ positives=0) : eoChanges up down = 0 := by
  unfold eoChanges
  omega

theorem eoRepeat (left right penalty : Int) :
    2*left+penalty ≤ 2*right+penalty ↔ left ≤ right := by omega

theorem eoHalfPenalty (l r a b : Int) :
    2*l+2*a ≤ 2*r+2*b ↔ l+a ≤ r+b := by omega

end TFCD
#print axioms TFCD.eoBoth
#print axioms TFCD.eoNeither
#print axioms TFCD.eoSeparate
#print axioms TFCD.eoBaseline
#print axioms TFCD.eoTrap
#print axioms TFCD.eoPerson
#print axioms TFCD.eoUnbounded
#print axioms TFCD.eoSwaps
#print axioms TFCD.eoLimit
#print axioms TFCD.eoPure
#print axioms TFCD.eoRepeat
#print axioms TFCD.eoHalfPenalty
