import Std
namespace TFCD

def rsWindow (p g : Int) : Int :=
  if 2 ≤ p then 1 else if p ≤ -2 then -1 else
    if 8 ≤ g then 1 else if g ≤ -8 then -1 else 0

theorem rsSign (p g : Int) : -1 ≤ rsWindow p g ∧ rsWindow p g ≤ 1 := by
  unfold rsWindow
  repeat' split
  all_goals omega

theorem rsSymmetric (p g : Int) : rsWindow (-p) (-g) = -rsWindow p g := by
  unfold rsWindow
  repeat' split
  all_goals omega

theorem rsWeak (p g : Int) (low : -2 < p) (high : p < 2) :
    rsWindow p g = rsWindow 0 g := by
  unfold rsWindow
  repeat' split
  all_goals omega

theorem rsLocal (p g h : Int) (strong : 2 ≤ p ∨ p ≤ -2) :
    rsWindow p g = rsWindow p h := by
  unfold rsWindow
  repeat' split
  all_goals omega

theorem rsAge (t b j : Nat) :
    max b (t-64) ≤ j ∧ j < t ↔ b ≤ j ∧ j < t ∧ t ≤ j+64 := by omega

theorem rsClear (t j : Nat) (future : j < t) : ¬ (max t (t-64) ≤ j) := by omega

theorem rsPrefix (a b c : Int) : (c-a)-(b-a) = c-b := by omega

theorem rsIgnore (p g : Int) (empty : p = 0) (lo : -8 < g) (hi : g < 8) :
    rsWindow p g = 0 := by
  unfold rsWindow
  repeat' split
  all_goals omega

theorem rsCounterexample : rsWindow (-2) 8 = -1 ∧ rsWindow 0 8 = 1 := by decide

theorem rsClock (t : Nat) (valid : 124 ≤ t) :
    60+64*((t-60)/64) ≤ t ∧ t < 60+64*((t-60)/64)+64 := by omega

end TFCD
#print axioms TFCD.rsSign
#print axioms TFCD.rsSymmetric
#print axioms TFCD.rsWeak
#print axioms TFCD.rsLocal
#print axioms TFCD.rsAge
#print axioms TFCD.rsClear
#print axioms TFCD.rsPrefix
#print axioms TFCD.rsIgnore
#print axioms TFCD.rsCounterexample
#print axioms TFCD.rsClock
