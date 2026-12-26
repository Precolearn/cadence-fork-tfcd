import Std
namespace TFCD

def rrSlots (warm p : Nat) :=
  warm + ((676 - warm + (3 - p)) / 4)

theorem rrExact (w p : Nat) (a : w = 32 ∨ w = 64) (b : p < 4) :
    rrSlots w p = (if w = 32 then 193 else 217) := by
  unfold rrSlots
  split <;> omega

theorem rrRoom (prior due extra N : Nat) (a : prior + due = N) :
    prior + extra + due < 232 ↔ extra + N < 232 := by omega

theorem rrRequired (used due : Nat) (h : used + (due+1) ≤ 232) :
    used < 232 ∧ used + 1 + due ≤ 232 := by omega

theorem rrExtra (used due : Nat) (h : used + due < 232) :
    used + 1 + due ≤ 232 := by omega

theorem rrWait (used due : Nat) (h : used + due = 232) :
    ¬ used + 1 + due ≤ 232 := by omega

theorem rrBudget (used due : Nat) (h : used + due ≤ 232) :
    used * 3 + 2 ≤ 698 := by omega

theorem rrLast (p : Nat) (a : p < 4) :
    672 + p < 676 ∧ 672 + p + 4 < 680 ∧ 680 ≤ 672 + p + 8 := by omega

theorem rrEnd (start d : Nat) (h : start ≤ 680) :
    d ≤ min 42 (680-start) ↔ d ≤ 42 ∧ start+d ≤ 680 := by omega

theorem rrHeld (total hits : Nat) (a : hits ≤ total) :
    hits + (total-hits) = total := by omega

theorem rrCannot (total hits : Nat) (h : total > 0) :
    ¬ (hits = total ∧ total-hits = total) := by omega

theorem rrCue {α β : Type} (f : α → β) (old new : α) (h : old = new) :
    f old = f new := by rw [h]

theorem rrMissing (used due : Nat) (h : used = 232) (a : 0 < due) :
    used + due > 232 := by omega

end TFCD

#print axioms TFCD.rrExact
#print axioms TFCD.rrRoom
#print axioms TFCD.rrRequired
#print axioms TFCD.rrExtra
#print axioms TFCD.rrWait
#print axioms TFCD.rrBudget
#print axioms TFCD.rrLast
#print axioms TFCD.rrEnd
#print axioms TFCD.rrHeld
#print axioms TFCD.rrCannot
#print axioms TFCD.rrCue
#print axioms TFCD.rrMissing
