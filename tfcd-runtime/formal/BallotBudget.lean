import Std

namespace TFCD

-- n is the number of positive votes, prior counts already corrupted slots.
def bbFault (truth : Bool) (n : Nat) := if truth then 3-n else n

def bbSplit (n : Nat) : Prop := n = 1 ∨ n = 2

def bbSkip (prior n : Nat) : Prop := prior = 0 ∧ bbSplit n

def bbChoose (n : Nat) : Bool := decide (n ≥ 2)

theorem bbSplitCost (t : Bool) (n : Nat) (d : bbSplit n) :
    1 ≤ bbFault t n := by
  unfold bbSplit at d
  cases t <;> simp [bbFault] <;> omega

theorem bbAccept (t : Bool) (prior n : Nat) (valid : n ≤ 3)
    (budget : prior + bbFault t n ≤ 2) (take : ¬ bbSkip prior n) :
    bbChoose n = t := by
  cases t <;> simp [bbChoose,bbSkip,bbSplit,bbFault] at * <;> omega

theorem bbWitness (n : Nat) (h : bbSplit n) :
    bbFault true n ≤ 2 ∧ bbFault false n ≤ 2 := by
  unfold bbSplit at h
  simp [bbFault]
  omega

theorem bbNoRepeat (a b p q : Nat) (t : Bool)
    (h : bbSkip p a) (cost : p + bbFault t a ≤ q) : ¬ bbSkip q b := by
  have step := bbSplitCost t a h.2
  unfold bbSkip
  omega

def bbSafe (width budget : Nat) (choose : Nat → Option Bool) : Prop :=
  ∀ (truth : Bool) (ones : Nat), ones ≤ width →
    (if truth then width-ones else ones) ≤ budget → choose ones ≠ some (!truth)

theorem bbLower (width : Nat) (f : Nat → Option Bool)
    (clean : f width = some true) (safe : bbSafe width 2 f) : 3 ≤ width := by
  by_cases h : width ≤ 2
  · exact False.elim (safe false width (Nat.le_refl _) h clean)
  · omega

theorem bbAfterOne (f : Nat → Option Bool) (safe : bbSafe 2 1 f) : f 1 = none := by
  have a := safe true 1 (by decide) (by decide)
  have b := safe false 1 (by decide) (by decide)
  cases h : f 1 with
  | none => rfl
  | some v => cases v <;> simp_all

theorem bbNoHidden (t : Bool) (n : Nat) (valid : n ≤ 3) (budget : bbFault t n ≤ 2) :
    bbFault t n ≥ 1 ↔ bbSplit n := by
  cases t <;> simp [bbFault,bbSplit] at * <;> omega

theorem bbSpent (past n : Nat) (twice : 2 ≤ past) (budget : past + n ≤ 2) : n = 0 := by
  omega

theorem bbSingleSource (liar a b other : Nat) (inPair : liar = a ∨ liar = b)
    (outside : other ≠ a ∧ other ≠ b) : other ≠ liar := by omega

theorem bbEscape (a b c d : Nat) (diff : c ≠ d) (distinct : ¬ (c=a ∧ d=b) ∧ ¬ (c=b ∧ d=a)) :
    (c ≠ a ∧ c ≠ b) ∨ (d ≠ a ∧ d ≠ b) := by omega

theorem bbOverlap (j k : Nat) (ordered : j < k) :
    (k ≤ j+4 ↔ k < j+5) ∧ (k > j+4 ↔ j+5 ≤ k) ∧ j+5 ≤ k+4 := by omega

theorem bbExtend (x y z : Nat) (first : x ≤ y) (ok : y+5 ≤ z) : x+5 ≤ z := by omega

theorem bbUnanimous (n : Nat) (f : Nat → Option Bool) (clean : f n = some true) :
    ¬ bbSafe n n f := by
  intro safe
  exact safe false n (Nat.le_refl _) (Nat.le_refl _) clean

end TFCD
#print axioms TFCD.bbSplitCost
#print axioms TFCD.bbAccept
#print axioms TFCD.bbWitness
#print axioms TFCD.bbNoRepeat
#print axioms TFCD.bbLower
#print axioms TFCD.bbAfterOne
#print axioms TFCD.bbNoHidden
#print axioms TFCD.bbSpent
#print axioms TFCD.bbSingleSource
#print axioms TFCD.bbEscape
#print axioms TFCD.bbOverlap
#print axioms TFCD.bbExtend
#print axioms TFCD.bbUnanimous
