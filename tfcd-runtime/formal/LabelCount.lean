import Std

namespace TFCD

-- p and q are disagreements in opposite directions, e agreements.
-- x,y,z count ones allocated to the three sets.
def lcLegal (p q e r x y z : Int) : Prop :=
  0 ≤ x ∧ x ≤ p ∧ 0 ≤ y ∧ y ≤ q ∧ 0 ≤ z ∧ z ≤ e ∧ x+y+z = r

def lcValue (p q x y : Int) : Int := q - p + 2*(x-y)
def lcWorst (p q e r : Int) : Int := -(p+q) + 2*max 0 (max (q-r) (r-q-e))

theorem lcBounds (p q e r x y z : Int) (h : lcLegal p q e r x y z) :
    lcWorst p q e r ≤ lcValue p q x y ∧ lcValue p q x y ≤ -lcWorst q p e r := by
  unfold lcLegal at h
  unfold lcValue lcWorst
  omega

theorem lcAttain (p q e r : Int)
    (h : 0 ≤ p ∧ 0 ≤ q ∧ 0 ≤ e ∧ 0 ≤ r ∧ r ≤ p+q+e) :
    ∃ x y z, lcLegal p q e r x y z ∧ lcValue p q x y = lcWorst p q e r := by
  refine ⟨max 0 (r-q-e), min q r, r - max 0 (r-q-e) - min q r, ?_⟩
  unfold lcLegal lcValue lcWorst
  omega

theorem lcBest (p q e r : Int)
    (h : 0 ≤ p ∧ 0 ≤ q ∧ 0 ≤ e ∧ 0 ≤ r ∧ r ≤ p+q+e) :
    ∃ x y z, lcLegal p q e r x y z ∧ lcValue p q x y = -lcWorst q p e r := by
  obtain ⟨y,x,z,a,b⟩ := lcAttain q p e r (by omega)
  refine ⟨x,y,z,?_⟩
  unfold lcLegal lcValue at *
  omega

theorem lcExtreme (p q e r : Int) (h : 0 ≤ e) :
    lcWorst p q e r = -(p+q) ↔ q ≤ r ∧ r ≤ q+e := by
  unfold lcWorst
  omega

theorem lcError (p q e r t : Int) (h : r-1 ≤ t ∧ t ≤ r+1) :
    max (-(p+q)) (lcWorst p q e r-2) ≤ lcWorst p q e t := by
  unfold lcWorst
  omega

theorem lcReach (p q e r : Int) (h : 0 ≤ p ∧ 0 ≤ q ∧ 0 ≤ e ∧ 0 ≤ r ∧ r ≤ p+q+e)
    (lift : -(p+q) < lcWorst p q e r) :
    ∃ t, 0 ≤ t ∧ t ≤ p+q+e ∧ r-1 ≤ t ∧ t ≤ r+1 ∧
          lcWorst p q e t = lcWorst p q e r-2 := by
  unfold lcWorst at *
  by_cases u : r < q
  · exact ⟨r+1, by omega⟩
  · exact ⟨r-1, by omega⟩

theorem lcRefine (p q e r a b c s : Int) :
    lcWorst (p+a) (q+b) (e+c) (r+s) ≤ lcWorst p q e r + lcWorst a b c s := by
  unfold lcWorst
  omega

theorem lcPair (p q x y : Int) (h : 0 ≤ x ∧ x ≤ p ∧ 0 ≤ y ∧ y ≤ q) :
    lcWorst p 0 0 x + lcWorst 0 q 0 y = lcValue p q x y := by
  unfold lcWorst lcValue
  omega

theorem lcMargin (p q x y : Int) (h : 0 ≤ p ∧ 0 ≤ q) :
    0 < max (-(p+q)) (lcValue p q x y-2) ↔ 3 ≤ lcValue p q x y := by omega

theorem lcExample :
    lcWorst 1 2 17 13 = -3 ∧ -lcWorst 2 1 17 13 = 3 ∧
    lcWorst 4 1 15 13 = -5 ∧ -lcWorst 1 4 15 13 = 5 := by decide

end TFCD
#print axioms TFCD.lcBounds
#print axioms TFCD.lcAttain
#print axioms TFCD.lcBest
#print axioms TFCD.lcExtreme
#print axioms TFCD.lcError
#print axioms TFCD.lcReach
#print axioms TFCD.lcRefine
#print axioms TFCD.lcPair
#print axioms TFCD.lcMargin
#print axioms TFCD.lcExample
