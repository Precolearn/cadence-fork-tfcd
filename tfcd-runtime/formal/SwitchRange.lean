import Std
namespace TFCD

def bandRank (x l h : Nat) : Bool := decide (l ≤ x ∧ x < h)

theorem bandSingle (x a : Nat) : bandRank x a (a+1) = true ↔ x = a := by
  simp only [bandRank, decide_eq_true_eq]
  omega

theorem bandTrigger (x l h v : Nat) (p : l ≤ x ∧ x < h) (a : h ≤ v) :
    v > x := by omega

theorem bandQuiet (x l h v : Nat) (p : l ≤ x ∧ x < h) (a : v ≤ l) :
    ¬ v > x := by omega

theorem bandTie (l v h : Nat) (p : l ≤ v ∧ v < h) :
    bandRank v l h = true ∧ ¬ (v > v) := by
  simp only [bandRank, decide_eq_true_eq]
  omega

theorem bandIntersect (x a b c d : Nat) :
    (a ≤ x ∧ x < b) ∧ (c ≤ x ∧ x < d) ↔ max a c ≤ x ∧ x < min b d := by omega

theorem bandNext (x l h k : Nat) (a : l ≤ h) (b : h ≤ k) :
    l ≤ x ∧ x < k ↔ (l ≤ x ∧ x < h) ∨ (h ≤ x ∧ x < k) := by omega

theorem bandNoOverlap (x l h k : Nat) :
    ¬ ((l ≤ x ∧ x < h) ∧ (h ≤ x ∧ x < k)) := by omega

theorem bandMerge (x a b c d : Nat) (p : a ≤ c) (q : c ≤ b) :
    (a ≤ x ∧ x < b) ∨ (c ≤ x ∧ x < d) ↔ a ≤ x ∧ x < max b d := by omega

theorem bandGap (x a b c d : Nat) (p : b ≤ x ∧ x < c) :
    ¬ ((a ≤ x ∧ x < b) ∨ (c ≤ x ∧ x < d)) := by omega

theorem bandMid (l h : Nat) (p : l ≤ h) :
    2*l ≤ l+h ∧ l+h ≤ 2*h := by omega

theorem bandClose (l h x : Nat) (p : l < h) :
    l ≤ x ∧ x < h ↔ l ≤ x ∧ x ≤ h-1 := by omega

theorem bandSweep (v p n : Int) : v+p-n = v+(p-n) := by omega

theorem bandCost (now late : Bool) : (now && late) = true ↔ now = true ∧ late = true := by simp

end TFCD

#print axioms TFCD.bandSingle
#print axioms TFCD.bandTrigger
#print axioms TFCD.bandQuiet
#print axioms TFCD.bandTie
#print axioms TFCD.bandIntersect
#print axioms TFCD.bandNext
#print axioms TFCD.bandNoOverlap
#print axioms TFCD.bandMerge
#print axioms TFCD.bandGap
#print axioms TFCD.bandMid
#print axioms TFCD.bandClose
#print axioms TFCD.bandSweep
#print axioms TFCD.bandCost
