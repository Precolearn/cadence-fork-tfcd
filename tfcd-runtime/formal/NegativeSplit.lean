import Std
namespace TFCD

def inSpan (lo hi x : Int) : Prop := lo ≤ x ∧ x < hi

theorem splitLow (lo hi z x : Int) :
    inSpan lo hi x ∧ z ≤ x ↔ inSpan (max lo z) hi x := by
  unfold inSpan
  omega

theorem splitHigh (lo hi z x : Int) :
    inSpan lo hi x ∧ z > x ↔ inSpan lo (min hi z) x := by
  unfold inSpan
  omega

theorem splitTie (lo hi z : Int) (h : inSpan lo hi z) :
    inSpan z hi z ∧ ¬ inSpan lo z z := by
  unfold inSpan at *
  omega

theorem splitLast (lo hi : Int) (h : lo < hi) : inSpan lo hi (hi-1) := by
  unfold inSpan
  omega

theorem splitGlue (lo mid hi x : Int) (a : lo ≤ mid) (b : mid ≤ hi) :
    inSpan lo hi x ↔ inSpan lo mid x ∨ inSpan mid hi x := by
  unfold inSpan
  omega

theorem splitUnique (lo mid hi x : Int) :
    ¬ (inSpan lo mid x ∧ inSpan mid hi x) := by
  unfold inSpan
  omega

theorem splitHole (lo left right hi : Int) (a : lo < left) (b : left < right)
    (c : right < hi) : inSpan lo hi left ∧ ¬ inSpan lo left left ∧ ¬ inSpan right hi left := by
  unfold inSpan
  omega

theorem splitSame (lo hi z x y : Int) (a : inSpan lo hi x) (b : inSpan lo hi y)
    (h : z ≤ lo ∨ hi ≤ z) : (z > x ↔ z > y) ∧ (z ≤ x ↔ z ≤ y) := by
  unfold inSpan at *
  omega

theorem splitEvent (p q u v : Int) : (p+q)+(u-p)+(v-q) = u+v := by omega

theorem splitCancel (p q x : Int) : p+x+(q-x) = p+q := by omega

theorem splitWorst (p q : Int) : min p q ≥ 0 ↔ p ≥ 0 ∧ q ≥ 0 := by omega

theorem splitNever (p q cap : Int) (h : min p q ≤ cap) (k : cap < 0) :
    ¬ (p ≥ 0 ∧ q ≥ 0) := by omega

theorem splitNoPoint (lo hi : Int) (h : hi ≤ lo) : ¬ ∃ x, inSpan lo hi x := by
  rintro ⟨x,hx⟩
  unfold inSpan at hx
  omega

theorem splitLocal (a b : Int) : a-b ≤ 0 ↔ a ≤ b := by omega

end TFCD

#print axioms TFCD.splitLow
#print axioms TFCD.splitHigh
#print axioms TFCD.splitTie
#print axioms TFCD.splitLast
#print axioms TFCD.splitGlue
#print axioms TFCD.splitUnique
#print axioms TFCD.splitHole
#print axioms TFCD.splitSame
#print axioms TFCD.splitEvent
#print axioms TFCD.splitCancel
#print axioms TFCD.splitWorst
#print axioms TFCD.splitNever
#print axioms TFCD.splitNoPoint
#print axioms TFCD.splitLocal
