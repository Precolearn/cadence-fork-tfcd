import Std
namespace TFCD

def policyOK (scores : List Int) (clean failed : Int) : Prop :=
  (∀ x ∈ scores, 0 ≤ x) ∧ 0 ≤ clean ∧ failed = 0

theorem policyHead (a c f : Int) (xs : List Int) :
    policyOK (a::xs) c f ↔ 0 ≤ a ∧ policyOK xs c f := by
  simp only [policyOK, List.forall_mem_cons]
  exact and_assoc

theorem policyCounter (scores : List Int) (x c f : Int) (h : x ∈ scores) (low : x < 0) :
    ¬ policyOK scores c f := by
  intro ok
  have := ok.1 x h
  omega

theorem policyBoth (a b : List Int) (c d f g : Int) (hf : f ≥ 0) (hg : g ≥ 0) :
    policyOK (a++b) (min c d) (f+g) ↔ policyOK a c f ∧ policyOK b d g := by
  simp only [policyOK, List.forall_mem_append]
  constructor
  · rintro ⟨⟨p,q⟩,r,s⟩
    exact ⟨⟨p,by omega,by omega⟩,q,by omega,by omega⟩
  · rintro ⟨⟨p,h,i⟩,q,k,j⟩
    exact ⟨⟨p,q⟩,by omega,by omega⟩

theorem policyAnyLoss (a b c : Int) (h : a < 0) (k : b > -a) :
    0 < a+b ∧ ¬ policyOK [a,b] c 0 := by
  exact ⟨by omega, policyCounter _ a _ _ (by simp) h⟩

theorem policyDelayOnly (a b : Int) (h : b < 0) : ¬policyOK [a,b] 0 0 :=
  policyCounter _ b _ _ (by simp) h

theorem policyRelative (a b c : Int) : (b-a) ≥ 0 ∧ (c-b) ≥ 0 → c ≥ a := by omega

theorem policyLocal (before after : Int) : before-after ≤ 0 ↔ before ≤ after := by omega

theorem policyBadTime (t : Nat) : ¬(1 ≤ t ∧ t ≤ 42) ↔ (t=0 ∨ t>42) := by omega

theorem policyNoDrop (a b : Int) : ¬ (a < b) ↔ b ≤ a := by omega

theorem policyVeto (p q : Int) : min p q < 0 ↔ p < 0 ∨ q < 0 := by omega

theorem policyGap (v f c : Int) : v - f ≤ c ↔ v ≤ f + c := by omega

theorem policyLate (x : Int) (h : x > 0) (s : List Int) (c : Int) : ¬policyOK s c x := by
  intro k
  have zero : x = 0 := k.2.2
  omega

end TFCD

#print axioms TFCD.policyHead
#print axioms TFCD.policyCounter
#print axioms TFCD.policyBoth
#print axioms TFCD.policyAnyLoss
#print axioms TFCD.policyDelayOnly
#print axioms TFCD.policyRelative
#print axioms TFCD.policyLocal
#print axioms TFCD.policyBadTime
#print axioms TFCD.policyNoDrop
#print axioms TFCD.policyVeto
#print axioms TFCD.policyGap
#print axioms TFCD.policyLate
