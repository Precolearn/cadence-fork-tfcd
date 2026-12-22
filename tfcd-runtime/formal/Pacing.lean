import Std

namespace TFCD

def sleepSlice (remaining : Nat) : Nat :=
  if remaining > 8000000 then remaining * 7 / 8 else remaining

theorem positiveDelay (n : Nat) (ahead : n > 0) :
    0 < sleepSlice n ∧ sleepSlice n ≤ n := by
  unfold sleepSlice
  split <;> omega

-- Assume each sleep and clock read uses at most 8/7 of the requested
-- duration in raw time, plus an explicit scheduling allowance.
theorem largeWake (left elapsed allowance : Nat) (big : 8000000 < left)
    (clock : 7 * elapsed ≤ 8 * sleepSlice left + 7 * allowance) :
    elapsed ≤ left + allowance := by
  unfold sleepSlice at clock
  rw [if_pos big] at clock
  omega

theorem wakeBound (left elapsed allowance : Nat)
    (clock : 7 * elapsed ≤ 8 * sleepSlice left + 7 * allowance) :
    elapsed ≤ left + allowance + 1142858 := by
  unfold sleepSlice at clock
  split at clock <;> omega

inductive Released (due : Nat) : Nat → Nat → Prop where
  | ready (now : Nat) (ok : due ≤ now) : Released due now now
  | waited (now spent last : Nat) (needed : now < due)
      (later : Released due (now + spent) last) : Released due now last

theorem noEarly {due now last : Nat} (h : Released due now last) :
    due ≤ last ∧ now ≤ last := by
  induction h with
  | ready => omega
  | waited _ _ _ _ _ ih => omega

-- A lower clock ratio bounds the remaining unslept part of a long wait.
theorem shrinkWake (left spent : Nat) (long : 8000000 < left)
    (minimum : sleepSlice left * 7 ≤ spent * 8) :
    left - spent ≤ left / 4 := by
  unfold sleepSlice at minimum
  rw [if_pos long] at minimum
  omega

end TFCD

#print axioms TFCD.positiveDelay
#print axioms TFCD.largeWake
#print axioms TFCD.wakeBound
#print axioms TFCD.noEarly
#print axioms TFCD.shrinkWake
