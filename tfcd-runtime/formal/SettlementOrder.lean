import Std

namespace TFCD

theorem soFour (a b c d : Int) :
    d-a=(b-a)+(c-a)+(d-b-c+a) := by omega

theorem soSymmetry (a b c d : Int) :
    (d-c)-(b-a)=(d-b)-(c-a) := by omega

theorem soRefund (first retry fast both : Int)
    (slowSame : first=retry) (fastSame : fast=both) :
    both-retry-fast+first=0 := by omega

theorem soJoint (a b c d : Int) (same : a=b) (same' : a=c) (diff : a≠d) :
    d-b-c+a≠0 := by omega

theorem soFirst (w l : Int) (borrow : w+l=1) (lost : w=0) : w-l = -1 := by omega

theorem soFloor (first wins losses wait : Int)
    (reserve : 1+wins-losses-wait ≥ 0) (start : first ≥ -1) :
    first+wins-losses-wait ≥ -2 := by omega

theorem soOriginal (first wins losses wait : Int)
    (reserve : 1+wins-losses-wait ≥ 0) (start : first=1) :
    first+wins-losses-wait ≥ 0 := by omega

theorem soPaid (n wins : Nat) :
    (n < 2 + 2*wins) ↔ n ≤ 1+2*wins := by omega

theorem soLook (t : Nat) (h : 20 ≤ t) : (t-4)-(t-20)=16 := by omega

theorem soBalanced (a b : Nat) : 2*(a+b) ≥ 6 ↔ a+b ≥ 3 := by omega

theorem soTie (k : Nat) (pos : 0 < k) (a b : Nat) :
    k*a ≥ k*b ↔ a ≥ b := by
  constructor
  · intro h
    apply Classical.byContradiction
    intro bad
    have la : a < b := by omega
    exact (Nat.not_lt.mpr h) (Nat.mul_lt_mul_of_pos_left la pos)
  · intro h
    exact Nat.mul_le_mul_left k h

theorem soWhenOne (t n : Nat) (seen : n=t-4) (p : t ≥ 20) (later : n < 20) :
    16 ≤ n ∧ t ≤ 23 := by omega

end TFCD
#print axioms TFCD.soFour
#print axioms TFCD.soSymmetry
#print axioms TFCD.soRefund
#print axioms TFCD.soJoint
#print axioms TFCD.soFirst
#print axioms TFCD.soFloor
#print axioms TFCD.soOriginal
#print axioms TFCD.soPaid
#print axioms TFCD.soLook
#print axioms TFCD.soBalanced
#print axioms TFCD.soTie
#print axioms TFCD.soWhenOne
