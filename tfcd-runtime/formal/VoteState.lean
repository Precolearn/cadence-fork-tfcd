import Std
namespace TFCD

def vsRead {α : Type} (u v : Bool) (uj ul : Bool) (vj vl : α) :=
  (if u then ul else uj, if v then vl else vj)
theorem vsCommon {α : Type} (u v flag : Bool) (a b : α) :
    vsRead u v flag flag a b = (flag, if v then b else a) := by
  simp [vsRead]

theorem vsIdentical {α β : Type} (run : Bool × α → β) (u v flag : Bool) (a b : α) :
    run (vsRead u v flag flag a b) = run (vsRead v v flag flag a b) := by
  rw [vsCommon, vsCommon]

theorem vsTwo {α β : Type} (run : Bool × α → β) (u flag : Bool) (a b : α)
    (h : run (flag, a) ≠ run (flag, b)) :
    run (vsRead u false flag flag a b) ≠ run (vsRead u true flag flag a b) := by
  simpa [vsRead] using h

def vsSigned (ok : Bool) (x : Int) := if ok then -x else x
def vsTrip (ok : Bool) (x k : Int) := decide (vsSigned ok x > k)

theorem vsSuccess (x k : Int) : vsTrip true x k = true ↔ x < -k := by
  simp [vsTrip, vsSigned]; omega

theorem vsFailure (x k : Int) : vsTrip false x k = true ↔ x > k := by
  simp [vsTrip, vsSigned]

theorem vsNoBoth (x k : Int) (h : 0 ≤ k) :
    ¬ (vsTrip true x k ∧ vsTrip false x k) := by
  simp [vsTrip, vsSigned]; omega

theorem vsBetween (x low high : Int) (a : low < -x) (b : -x ≤ high) :
    vsTrip true x low = true ∧ vsTrip true x high = false := by
  simp [vsTrip, vsSigned]; omega

theorem vsTie (x y z : Int) : x < y ↔ x + z < y + z := by omega

theorem vsExample : (-19 : Int) < -9 ∧ (-19 : Int) < 0 ∧
    vsTrip true (-9) 7 = true ∧ vsTrip true 0 7 = false := by decide

theorem vsDelay (j a b : Nat) (h : a = j+4) (k : b = a+1) : b = j+5 := by omega

end TFCD

#print axioms TFCD.vsCommon
#print axioms TFCD.vsIdentical
#print axioms TFCD.vsTwo
#print axioms TFCD.vsSuccess
#print axioms TFCD.vsFailure
#print axioms TFCD.vsNoBoth
#print axioms TFCD.vsBetween
#print axioms TFCD.vsTie
#print axioms TFCD.vsExample
#print axioms TFCD.vsDelay
