import Std

namespace TFCD

-- The same external binary target grades two different actions.
theorem lcReceipt (localBit issued answer : Bool) :
    ((localBit == answer) == (localBit == issued)) = (issued == answer) := by
  cases localBit <;> cases issued <;> cases answer <;> decide

theorem lcOpposite (a h truth : Bool) (diff : a ≠ h) :
    (a = truth) ↔ (h ≠ truth) := by
  cases a <;> cases h <;> cases truth <;> simp_all

theorem lcGap (x h : Nat) (a : x ≤ 1) (b : h ≤ 1) :
    -1 ≤ (x : Int)-h ∧ (x : Int)-h ≤ 1 := by omega

theorem lcDominance (best other d : Int) (h : other ≤ best) :
    other+d ≤ best+d := by omega

theorem lcFeasible (best other d : Int) (h : other ≤ best)
    (old : -1 ≤ other+d) : -1 ≤ best+d := by omega

theorem lcStep (stay change d : Int) :
    max stay change + d = max (stay+d) (change+d) := by omega

theorem lcWider (a b stay : Int) (h : a ≤ b) :
    max stay a ≤ max stay b := by omega

theorem lcDebit (paid : Int) (openN : Nat) (b : 0 ≤ paid-openN) :
    -1 ≤ paid-((openN: Int)+1) := by omega

theorem lcProved (paid : Int) (openN : Nat) (b : 0 < paid-openN) :
    0 ≤ paid-((openN: Int)+1) := by omega

theorem lcPending (confirmed pending : Int) (count : Nat)
    (h : -(count:Int) ≤ pending) : confirmed-count ≤ confirmed+pending := by omega

theorem lcSettle (old : Int) (gain : Int) (unit : gain = -1 ∨ gain = 1) :
    old+gain+1 = old ∨ old+gain+1 = old+2 := by omega

theorem lcCutoff (t delay paid : Nat) (clock : paid+delay ≤ t) (lag : 0 < delay) :
    paid < t := by omega

theorem lcOwner (a b : Int) (h : -1 ≤ a) (k : -1 ≤ b) : -2 ≤ a+b := by omega

theorem lcPool : ∃ a b : Int, 0 ≤ a+b ∧ b < -1 := by
  exact ⟨2, -2, by decide⟩

end TFCD
#print axioms TFCD.lcReceipt
#print axioms TFCD.lcOpposite
#print axioms TFCD.lcGap
#print axioms TFCD.lcDominance
#print axioms TFCD.lcFeasible
#print axioms TFCD.lcStep
#print axioms TFCD.lcWider
#print axioms TFCD.lcDebit
#print axioms TFCD.lcProved
#print axioms TFCD.lcPending
#print axioms TFCD.lcSettle
#print axioms TFCD.lcCutoff
#print axioms TFCD.lcOwner
#print axioms TFCD.lcPool
