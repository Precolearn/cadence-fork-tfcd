import Std
namespace TFCD

def msChoose (flag j l : Bool) : Bool := if flag then l else j
def msAdmit (sent replay : Bool) : Bool := sent == replay

theorem msAgreement (flag j : Bool) : msChoose flag j j = j := by simp [msChoose]

theorem msEligible (a j l : Bool) :
    msAdmit a j = msAdmit a l ↔ j = l := by
  cases a <;> cases j <;> cases l <;> decide

theorem msPartition (j l : Bool) :
    msChoose (j != l) j l = l ∧ msChoose (j == l) j l = j := by
  cases j <;> cases l <;> decide

theorem msSwitch (a j l : Bool) (h : j ≠ l) :
    msAdmit a j = !msAdmit a l := by
  cases a <;> cases j <;> cases l <;> simp_all [msAdmit]

theorem msNotEquivalent : ∃ f : Bool → Bool, ∃ g : Bool → Nat,
    f true = f false ∧ g true ≠ g false := by
  exact ⟨fun _ => true, fun b => if b then 1 else 0, by decide⟩

def msKnown (j t : Nat) : Bool := decide (j + 4 < t)
theorem msEarliest (j t : Nat) : msKnown j t ↔ j + 5 ≤ t := by
  simp [msKnown]; omega

theorem msReceipt (j : Nat) :
    msKnown j (j + 4) = false ∧ msKnown j (j + 5) = true := by simp [msKnown]

theorem msLate (j : Nat) (h : j ≥ 676) : ¬ j + 4 < 680 := by omega
theorem msOffByOne : 675 + 4 < 680 ∧ ¬ 675 + 5 < 680 := by decide

def msBoth (a b : Bool) : Bool := a && b

theorem msPair (a b : Bool) : msBoth a b = true ↔ a = true ∧ b = true := by
  simp [msBoth]

theorem msPairIndex : (∃ k : Nat, k = 1) ∧ (∃ j : Nat, j = 2) ∧
    ¬ (∃ k : Nat, k = 1 ∧ k = 2) := by
  exact ⟨⟨1,rfl⟩,⟨2,rfl⟩,by omega⟩

def msResidual (c e r s : Int) : Int := (c-r) - (s-e)
theorem msSum (c e r s : Int) :
    c-e = (r-e) + (s-e) + msResidual c e r s := by unfold msResidual; omega
theorem msR (c e r s : Int) (h : r=e) : msResidual c e r s = c-s := by
  unfold msResidual; omega
theorem msZero (c e r s : Int) (h : r=e) (h' : s=c) :
    msResidual c e r s = 0 := by unfold msResidual; omega

end TFCD

#print axioms TFCD.msAgreement
#print axioms TFCD.msEligible
#print axioms TFCD.msPartition
#print axioms TFCD.msSwitch
#print axioms TFCD.msNotEquivalent
#print axioms TFCD.msEarliest
#print axioms TFCD.msReceipt
#print axioms TFCD.msLate
#print axioms TFCD.msOffByOne
#print axioms TFCD.msPair
#print axioms TFCD.msPairIndex
#print axioms TFCD.msSum
#print axioms TFCD.msR
#print axioms TFCD.msZero
