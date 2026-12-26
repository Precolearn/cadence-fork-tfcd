import Std
namespace TFCD

def lsLimit : Int := 9007199254740992
def lsCut : Int := 6305039478318694
def lsUpper : Int := 9016206453995732
def lsValid (x : Int) : Prop := lsCut ≤ x ∧ x ≤ lsUpper
def lsWeight (x : Int) (a ok : Bool) : Int :=
  if a == ok then x - lsCut else lsCut - x
def lsWithin (x : Int) : Prop := -lsLimit < x ∧ x < lsLimit
def lsPick (a b c : Int) : Bool := decide (a + b + c > 0)

theorem lsRange : 3 * (lsUpper - lsCut) < lsLimit := by decide

theorem lsCutoff (a ok : Bool) : lsWeight lsCut a ok = 0 := by
  cases a <;> cases ok <;> decide

theorem lsOne (a y : Bool) (x : Int) :
    lsWeight x a (a == y) = if y then x - lsCut else lsCut - x := by
  cases a <;> cases y <;> rfl

theorem lsSwitch (a b y : Bool) (x : Int) :
    lsWeight x a (a == y) = lsWeight x b (b == y) := by rw [lsOne,lsOne]

theorem lsBound (x : Int) (a ok : Bool) (h : lsValid x) :
    lsCut - lsUpper ≤ lsWeight x a ok ∧ lsWeight x a ok ≤ lsUpper - lsCut := by
  unfold lsValid at h
  unfold lsWeight
  split <;> omega

theorem lsPrefixes (x y z : Int) (u v w p q r : Bool)
    (hx : lsValid x) (hy : lsValid y) (hz : lsValid z) :
    lsWithin (lsWeight x u p) ∧
    lsWithin (lsWeight x u p + lsWeight y v q) ∧
    lsWithin (lsWeight x u p + lsWeight y v q + lsWeight z w r) := by
  have h1 := lsBound x u p hx
  have h2 := lsBound y v q hy
  have h3 := lsBound z w r hz
  have h4 := lsRange
  unfold lsWithin
  omega

theorem lsPermute (x y z : Int) : lsPick x y z = lsPick z x y := by
  unfold lsPick
  rw [show x+y+z = z+x+y by omega]

theorem lsReissue (x y z : Int) (a b c p q r u v w : Bool) :
    lsPick (lsWeight x a (a == u)) (lsWeight y b (b == v)) (lsWeight z c (c == w)) =
    lsPick (lsWeight x p (p == u)) (lsWeight y q (q == v)) (lsWeight z r (r == w)) := by
  simp only [lsOne]

theorem lsTie (x y z : Int) (h : x+y+z = 0) : lsPick x y z = false := by
  unfold lsPick
  rw [h]
  decide

theorem lsSign (x y z : Int) : lsPick x y z = true ↔ x+y+z > 0 := by
  simp [lsPick]

theorem lsFourth : lsLimit ≤ 4 * (lsUpper - lsCut) := by decide

end TFCD

#print axioms TFCD.lsRange
#print axioms TFCD.lsCutoff
#print axioms TFCD.lsOne
#print axioms TFCD.lsSwitch
#print axioms TFCD.lsBound
#print axioms TFCD.lsPrefixes
#print axioms TFCD.lsPermute
#print axioms TFCD.lsReissue
#print axioms TFCD.lsTie
#print axioms TFCD.lsSign
#print axioms TFCD.lsFourth
