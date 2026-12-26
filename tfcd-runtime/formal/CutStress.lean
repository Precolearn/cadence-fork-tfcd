import Std
namespace TFCD

def stressSafe (score : Nat → Int → Int) (n : Nat) (x : Int) : Prop :=
  ∀ i, i < n → score i x ≥ 0

def stressBlock (x : Int) (n : Nat) : Prop := x < 0 ∧ 0 < n
instance (x : Int) (n : Nat) : Decidable (stressBlock x n) := by unfold stressBlock; infer_instance

theorem stressAdvance (s : Nat → Int → Int) (k : Nat) (x : Int) :
    stressSafe s (k+1) x ↔ stressSafe s k x ∧ s k x ≥ 0 := by
  constructor
  · intro h
    exact ⟨fun i hi => h i (by omega), h k (by omega)⟩
  · rintro ⟨h,g⟩ i hi
    by_cases e : i = k
    · rw [e]; exact g
    exact h i (by omega)

theorem stressBefore (s : Nat → Int → Int) (m n : Nat) (x : Int)
    (p : m ≤ n) (h : stressSafe s n x) : stressSafe s m x :=
  fun j hj => h j (by omega)

theorem stressGone (s : Nat → Int → Int) (k : Nat) (domain : Int → Prop)
    (h : ∀ x, domain x → stressSafe s k x → s k x < 0) :
    ∀ x, domain x → ¬ stressSafe s (k+1) x := by
  intro x hx p
  have e := (stressAdvance s k x).mp p
  have g := h x hx e.1
  omega

theorem stressEarliest (s : Nat → Int → Int) (k : Nat) (domain : Int → Prop)
    (x : Int) (p : domain x) (prior : stressSafe s k x)
    (n : Nat) (veto : ∀ y, domain y → ¬ stressSafe s n y) : k < n := by
  by_cases le : n ≤ k
  · exact False.elim (veto x p (stressBefore s n k x le prior))
  omega

theorem stressUniform (s : Nat → Int → Int) (k : Nat) (domain : Int → Prop)
    (h : ∀ x, domain x → s k x < 0) (x : Int) (p : domain x) :
    ¬ stressSafe s (k+1) x := by
  apply stressGone s k domain _ x p
  exact fun y hy _ => h y hy

theorem stressMin (x y : Int) : min x y < 0 ↔ x < 0 ∨ y < 0 := by omega

theorem stressMeanMask (x : Int) (h : x > 0) : -x + 2*x > 0 ∧ -x < 0 := by omega

theorem stressPeak (v cap : Int) (h : v ≤ cap) (u : cap < 0) : v < 0 := by omega

theorem stressOneWorld (v : Int) (h : v < 0) : min v 0 < 0 := by omega

theorem stressCount (n : Nat) (h : 0 < n) : n ≠ 0 := by omega

end TFCD

#print axioms TFCD.stressAdvance
#print axioms TFCD.stressBefore
#print axioms TFCD.stressGone
#print axioms TFCD.stressEarliest
#print axioms TFCD.stressUniform
#print axioms TFCD.stressMin
#print axioms TFCD.stressMeanMask
#print axioms TFCD.stressPeak
#print axioms TFCD.stressOneWorld
#print axioms TFCD.stressCount
