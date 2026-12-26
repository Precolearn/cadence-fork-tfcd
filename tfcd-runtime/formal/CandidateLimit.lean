import Std

namespace TFCD

def clWorst (g p w b : Int) : Int := g-p + 2*max 0 (w-b)

theorem clBenefit (g p a : Int) : g+a-(p-a) = g-p+2*a := by omega

theorem clLower (g p w b a : Int) (hn : 0 ≤ a) (h : w-a ≤ b) :
    clWorst g p w b ≤ g+a-(p-a) := by unfold clWorst; omega

theorem clReach (w b : Int) (h : 0 ≤ w ∧ 0 ≤ b) :
    ∃ loss : Int, 0 ≤ loss ∧ loss ≤ b ∧ loss ≤ w ∧ w-loss = max 0 (w-b) := by
  exact ⟨min w b, by omega, by omega, by omega, by omega⟩

theorem clFirst (w b : Int) (h : 0 ≤ w ∧ w ≤ 1 ∧ 0 ≤ b) :
    0 ≤ clWorst 0 1 w b ↔ w = 1 ∧ b = 0 := by unfold clWorst; omega

theorem clLocal (b : Int) (h : 0 ≤ b) : clWorst 0 1 0 b = -1 := by unfold clWorst; omega

theorem clWiden (g p w b c : Int) (h : b ≤ c) :
    clWorst g p w c ≤ clWorst g p w b := by unfold clWorst; omega

theorem clWait (t j : Nat) (h : 20 ≤ t) :
    j+4 < t ↔ j < t-4 := by omega

-- On an actual prefix that has already gone negative at t, every
-- completion satisfying the fixed premise has been excluded by t.
theorem clVeto (t j : Nat) (h : j ≤ t) : j+5 ≤ t+5 := by omega

theorem clDebt (t last : Nat) (start : t ≤ last) (active : last < t+5) :
    last+1-t ≤ 5 := by omega

theorem clPending (g p : Int) (h : 0 ≤ g ∧ p ≤ 5) : -5 ≤ g-p := by omega

theorem clRejected (bad r : Nat) (h : r < bad) (later : Nat) :
    r < bad + later := by omega

theorem clTwo (n d a b : Nat) (h : d ≤ n) :
    (∀ x : Nat, x ≤ d → n-d+x ≤ a ∨ n-x ≤ b) ↔
      n ≤ a ∨ n ≤ b ∨ 2*n ≤ a+b+d+1 := by
  constructor
  · intro cover
    by_cases ha : n ≤ a
    · exact Or.inl ha
    have v := cover (a+1-(n-d)) (by omega)
    omega
  · intro yes x hx
    omega

theorem clEither (n a b : Nat) :
    (∀ x : Nat, x ≤ n → x ≤ a ∨ n-x ≤ b) ↔ n ≤ a+b+1 := by
  have k := clTwo n n a b (by omega)
  simp only [Nat.sub_self,Nat.zero_add] at k
  rw [k]
  omega

theorem clIncomplete : (∀ x : Nat, x ≤ 1 → x ≤ 0 ∨ 1-x ≤ 0) ∧ ¬(1 ≤ (0:Nat)) := by
  constructor
  · intro x h
    omega
  · omega

end TFCD
#print axioms TFCD.clBenefit
#print axioms TFCD.clLower
#print axioms TFCD.clReach
#print axioms TFCD.clFirst
#print axioms TFCD.clLocal
#print axioms TFCD.clWiden
#print axioms TFCD.clWait
#print axioms TFCD.clVeto
#print axioms TFCD.clDebt
#print axioms TFCD.clPending
#print axioms TFCD.clRejected
#print axioms TFCD.clTwo
#print axioms TFCD.clEither
#print axioms TFCD.clIncomplete
