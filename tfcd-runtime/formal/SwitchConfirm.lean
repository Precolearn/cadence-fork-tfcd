import Std
namespace TFCD

def confirmCell (first drop normal score : Nat) : Bool :=
  decide (20 ≤ first ∧ first ≤ 42 ∧ drop = 0 ∧ normal ≤ score)

theorem confirmLate (r d n h : Nat) (p : r > 42) :
    confirmCell r d n h = false := by
  simp only [confirmCell, decide_eq_false_iff_not]
  omega
theorem confirmNever (d n h : Nat) : confirmCell 0 d n h = false := by
  simp [confirmCell]
theorem confirmSlip (r d n h : Nat) (p : d ≠ 0) :
    confirmCell r d n h = false := by
  simp [confirmCell,p]
theorem confirmRetain (r d n h : Nat) (p : n > h) :
    confirmCell r d n h = false := by
  simp only [confirmCell, decide_eq_false_iff_not]
  omega
theorem confirmPass (r d n h : Nat) :
    confirmCell r d n h = true ↔ 20 ≤ r ∧ r ≤ 42 ∧ d = 0 ∧ n ≤ h := by
  simp [confirmCell]
theorem confirmCount (correct errors : Nat) (h : correct+errors = 20) :
    correct ≥ 19 ↔ errors ≤ 1 := by omega
theorem confirmStart (cut start finish : Nat) (h : cut ≤ start) (f : finish = start+20) :
    20 ≤ finish-cut ∧ (finish-cut ≤ 42 ↔ start ≤ cut+22) := by omega
theorem confirmEnds (t cut : Nat) (h : cut+20 ≤ t) :
    20 ≤ t-cut ∧ (t-cut ≤ 62 ↔ t ≤ cut+62) := by omega
theorem confirmNested (small large : List Bool) (p : small ⊆ large)
    (v : false ∈ small) : false ∈ large := p v
theorem confirmOffset (phase member : Nat) (p : phase < 4) (k : member < 20) :
    phase*20 + member < 80 := by omega
theorem confirmFamily : 4096*4*20-(1*20+17+1) = 327642 := by decide
theorem confirmFault : confirmCell 29 0 680 679 = false := by decide
theorem confirmNegative (total lost : Int) (h : total > 0) (p : lost < 0) :
    total - lost > total ∧ total - lost > 0 := by omega

end TFCD

#print axioms TFCD.confirmLate
#print axioms TFCD.confirmNever
#print axioms TFCD.confirmSlip
#print axioms TFCD.confirmRetain
#print axioms TFCD.confirmPass
#print axioms TFCD.confirmCount
#print axioms TFCD.confirmStart
#print axioms TFCD.confirmEnds
#print axioms TFCD.confirmNested
#print axioms TFCD.confirmOffset
#print axioms TFCD.confirmFamily
#print axioms TFCD.confirmFault
#print axioms TFCD.confirmNegative
