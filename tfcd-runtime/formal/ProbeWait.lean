import Std

namespace TFCD

def pxWindow (bad : Bool) (d : Nat) := bad && decide (5 ≤ d ∧ d < 25)
def pxNet (hits requests : Int) := hits*4 - requests

theorem pxNoAnticipation (b : Bool) (d : Nat) (h : d ≤ 4) :
    pxWindow b d = false := by
  have h' : ¬ (5 ≤ d ∧ d < 25) := by omega
  simp [pxWindow, h']

theorem pxNoReport (d : Nat) : pxWindow false d = false := by
  simp [pxWindow]

theorem pxAfter (d : Nat) (h : 5 ≤ d) (k : d < 25) :
    pxWindow true d = true := by simp [pxWindow, h, k]

theorem pxRest (b : Bool) (d : Nat) (h : 25 ≤ d) :
    pxWindow b d = false := by
  have h' : ¬ (5 ≤ d ∧ d < 25) := by omega
  simp [pxWindow, h']

theorem pxPrior (i t : Nat) (h : t+1 ≤ i+4) (k : i+4 ≤ t+3) :
    i < t ∧ t ≤ i+3 := by omega

theorem pxDecision (i j : Nat) :
    i+4 < j ↔ i+5 ≤ j := by omega

theorem pxReserve (used remaining : Nat) (h : used+remaining < 248) :
    used+1+remaining ≤ 248 := by omega

theorem pxExhausted (used remaining : Nat) (h : used+remaining = 248) :
    ¬ used+1+remaining ≤ 248 := by omega

theorem pxParts (a q w f : Int) : (q-a)+(w-q)+(f-w) = f-a := by omega

theorem pxTie (x n m : Int) (h : n < m) : pxNet x m < pxNet x n := by
  unfold pxNet; omega

theorem pxCancel (a w : Int) (b : Bool) :
    (if b then w else a)-w = (if b then 0 else a-w) := by
  cases b <;> simp

theorem pxMissing (b : Bool) (h : b = false) (d : Nat) :
    pxWindow b d = false := by simp [h, pxWindow]

theorem pxShared {α β : Type} (f : α → β) {x y : α} (h : x = y) :
    f x = f y := by rw [h]

theorem pxBound (i t : Nat) (h : i < t) : i+4 < t+4 := by omega
end TFCD

#print axioms TFCD.pxNoAnticipation
#print axioms TFCD.pxNoReport
#print axioms TFCD.pxAfter
#print axioms TFCD.pxRest
#print axioms TFCD.pxPrior
#print axioms TFCD.pxDecision
#print axioms TFCD.pxReserve
#print axioms TFCD.pxExhausted
#print axioms TFCD.pxParts
#print axioms TFCD.pxTie
#print axioms TFCD.pxCancel
#print axioms TFCD.pxMissing
#print axioms TFCD.pxShared
#print axioms TFCD.pxBound
