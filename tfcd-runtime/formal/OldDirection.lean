import Std
namespace TFCD

def odCost (n : Nat) (x y : Bool) := if x == y then 0 else n

theorem odUnchanged (a c : Nat) (x y : Bool) :
    (odCost a x y = a ∧ odCost c (!x) y = 0) ∨
    (odCost a x y = 0 ∧ odCost c (!x) y = c) := by
  cases x <;> cases y <;> simp [odCost]

theorem odFlipped (a c : Nat) (x : Bool) :
    odCost a x x + odCost c (!x) (!x) = 0 := by simp [odCost]

theorem odMinimum (a c : Nat) (x y : Bool) :
    min a c ≤ odCost a x y + odCost c (!x) y := by
  rcases odUnchanged a c x y with ⟨h,k⟩ | ⟨h,k⟩ <;> rw [h,k] <;> omega

theorem odAttain (a c : Nat) (x : Bool) :
    ∃ y, odCost a x y + odCost c (!x) y = min a c := by
  by_cases h : a ≤ c
  · refine ⟨!x, ?_⟩
    cases x <;> simp [odCost,Nat.min_eq_left h]
  · refine ⟨x, ?_⟩
    cases x <;> simp [odCost,Nat.min_eq_right (Nat.le_of_lt (Nat.lt_of_not_ge h))]

theorem odZero (a c : Nat) : min a c = 0 ↔ a=0 ∨ c=0 := by omega

theorem odMidpoint (d b : Nat) : d ≤ 2*b ↔ ∃ k, k ≤ d ∧ k ≤ b ∧ d-k ≤ b := by
  constructor
  · intro h
    exact ⟨d/2,by omega,by omega,by omega⟩
  · rintro ⟨k,h,i,j⟩
    omega

theorem odJoint (a c x y : Nat) :
    (a ≤ 2*x ∧ c ≤ 2*y) ↔
    (∃ k, k ≤ a ∧ k ≤ x ∧ a-k ≤ x) ∧ (∃ j, j ≤ c ∧ j ≤ y ∧ c-j ≤ y) := by
  rw [odMidpoint,odMidpoint]

theorem odPooled (a c x y : Nat) (h : a ≤ 2*x) (i : c ≤ 2*y) :
    a+c ≤ 2*(x+y) := by omega

theorem odStrictExample : min 3 3 ≤ 2*(1+1) ∧ ¬ ((3:Nat) ≤ 2*1 ∨ (3:Nat) ≤ 2*1) := by decide

theorem odSame (a c u v : Nat) (x : u≤a) (y : v≤c) :
    min (u+v) (a-u+(c-v)) = min (u+v) (a+c-(u+v)) := by omega

theorem odBetter (g p : Nat) : (∃ b, g≤b ∧ p>b) ↔ g<p := by
  constructor
  · rintro ⟨b,a,c⟩
    omega
  · intro h
    exact ⟨g,Nat.le_refl g,h⟩

end TFCD
#print axioms TFCD.odUnchanged
#print axioms TFCD.odFlipped
#print axioms TFCD.odMinimum
#print axioms TFCD.odAttain
#print axioms TFCD.odZero
#print axioms TFCD.odMidpoint
#print axioms TFCD.odJoint
#print axioms TFCD.odPooled
#print axioms TFCD.odStrictExample
#print axioms TFCD.odSame
#print axioms TFCD.odBetter
