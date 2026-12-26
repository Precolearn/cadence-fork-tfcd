import Std
namespace TFCD

def rsWinning (n bad : Nat) : Prop := 2 * bad < n
instance rsDec (n bad : Nat) : Decidable (rsWinning n bad) :=
  inferInstanceAs (Decidable (2 * bad < n))

theorem rsUnanimous (x : Nat) (h : x ≤ 2) (p : x = 0 ∨ x = 3) : x = 0 := by omega

theorem rsPrior (x : Nat) (h : x ≤ 2) : x = 0 ∨ (0 < x ∧ x < 3) := by omega

theorem rsCorrection (x extra : Nat) (h : x + extra ≤ 2) : rsWinning 5 (x + extra) := by
  unfold rsWinning; omega

theorem rsLater (x extra y : Nat) (p : x > 0) (h : x + extra + y ≤ 2) :
    rsWinning 3 y := by unfold rsWinning; omega

theorem rsTwo (x : Nat) (p : x = 2) : ¬ rsWinning 3 x := by
  unfold rsWinning; omega

theorem rsThreeLies : ¬ rsWinning 5 3 := by decide

def rsCost (asked tail retry : Nat) : Nat := 3 * (asked-tail) + 2 * retry

theorem rsExact (asked tail retry base : Nat) (b : tail ≤ asked) (r : retry ≤ 1) :
    rsCost asked tail retry ≤ 3 * base ↔ asked + retry ≤ base + tail := by
  unfold rsCost; omega

theorem rsUnpaid (n : Nat) : rsCost n 0 1 > 3 * n := by
  unfold rsCost; omega

theorem rsExcess : rsCost 239 1 1 = 3 * 235 + 11 := by decide

theorem rsUseful (j : Nat) : j + 8 < 680 ↔ j ≤ 671 := by omega

theorem rsPending (j : Nat) : j + 4 < 680 ∧ 680 ≤ j + 8 ↔ 672 ≤ j ∧ j ≤ 675 := by omega

theorem rsCohort (fault item : Nat) (p : fault ≤ item) :
    max (fault+8) (item+4) = fault+8 ↔ item ≤ fault+4 := by omega

theorem rsBurst (fault first last : Nat) (a : fault ≤ first) (b : first ≤ last)
    (c : last + 4 ≤ fault + 8) : last - first + 1 ≤ 5 := by omega

end TFCD

#print axioms TFCD.rsUnanimous
#print axioms TFCD.rsPrior
#print axioms TFCD.rsCorrection
#print axioms TFCD.rsLater
#print axioms TFCD.rsTwo
#print axioms TFCD.rsThreeLies
#print axioms TFCD.rsExact
#print axioms TFCD.rsUnpaid
#print axioms TFCD.rsExcess
#print axioms TFCD.rsUseful
#print axioms TFCD.rsPending
#print axioms TFCD.rsCohort
#print axioms TFCD.rsBurst
