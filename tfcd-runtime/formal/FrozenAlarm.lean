import Std

namespace TFCD

-- All amounts have a common denominator d. The active sum excludes the r
-- starts that have not yet occurred. A receipt consumes one of those starts.
def step (s d : Nat) (miss : Bool) :=
  if miss then 4 * (s + d) else s + d

def total (s d r : Nat) := s + r * d

theorem fairStep (a b s d r : Nat) (few : 2 * a ≤ b) :
    a * total (step s d true) (2 * d) r + b * total (step s d false) (2 * d) r ≤
    2 * (a + b) * total s d (r + 1) := by
  have bound := Nat.mul_le_mul_right (s + d) few
  simp [total, step]
  grind

-- At every history, B possible continuations have equal weight. The number
-- leading to a miss can depend on the entire prefix. We count even crossings
-- before the observation gate opens, which can only increase the count.
def mass (bad : List Bool → Nat) (B T : Nat) (history : List Bool) (s d : Nat) : Nat → Nat
  | 0 => if T * d ≤ s then 1 else 0
  | r + 1 =>
    if T * d ≤ total s d (r + 1) then B ^ (r + 1)
    else bad history * mass bad B T (true :: history) (step s d true) (2 * d) r +
      (B - bad history) * mass bad B T (false :: history) (step s d false) (2 * d) r

theorem crossingBound (bad : List Bool → Nat) (B T : Nat) (few : ∀ h, 3 * bad h ≤ B)
    (history : List Bool) (s d r : Nat) :
    T * d * mass bad B T history s d r ≤ B ^ r * total s d r := by
  induction r generalizing history s d with
  | zero =>
    simp [mass, total]
    split <;> simp_all
  | succ r ih =>
    rw [mass]
    split
    · rename_i reached
      rw [Nat.mul_comm (T*d)]
      exact Nat.mul_le_mul_left _ reached
    · have small := few history
      have side := fairStep (bad history) (B - bad history) s d r (by omega)
      rw [Nat.add_sub_of_le (show bad history ≤ B by omega)] at side
      have yes := Nat.mul_le_mul_left (bad history)
        (ih (true :: history) (step s d true) (2*d))
      have no := Nat.mul_le_mul_left (B - bad history)
        (ih (false :: history) (step s d false) (2*d))
      have both := Nat.add_le_add yes no
      have final := Nat.mul_le_mul_left (B ^ r) side
      rw [Nat.pow_succ]
      apply Nat.le_of_mul_le_mul_left _ (show 0 < 2 by decide)
      calc
        _ = _ := by rw [Nat.mul_add (T*d), Nat.mul_add 2]; ac_rfl
        _ ≤ _ := both
        _ = _ := by rw [Nat.mul_add (B ^ r)]; ac_rfl
        _ ≤ _ := final
        _ = _ := by ac_rfl

theorem fivePercent (bad : List Bool → Nat) (B : Nat) (few : ∀ h, 3 * bad h ≤ B) :
    20 * mass bad B (20 * 87) [] 0 1 87 ≤ B ^ 87 := by
  have h := crossingBound bad B (20 * 87) few [] 0 1 87
  simp only [total, Nat.zero_add, Nat.mul_one] at h
  omega

def run (s d : Nat) : List Bool → Nat
  | [] => s
  | b :: tail => run (step s d b) (2*d) tail

theorem continued (a b d : Nat) (post : List Bool) (bound : a ≤ 4*b) :
    run a d post ≤ 4 * run b d post := by
  induction post generalizing a b d with
  | nil => exact bound
  | cons bit tail ih =>
    simp only [run]
    apply ih
    cases bit <;> simp [step] <;> omega

theorem oneFault (s d : Nat) (pre post : List Bool) (old new : Bool) :
    run s d (pre ++ new :: post) ≤ 4 * run s d (pre ++ old :: post) := by
  induction pre generalizing s d with
  | nil =>
    simp only [List.nil_append, run]
    apply continued
    cases old <;> cases new <;> simp [step] <;> omega
  | cons bit tail ih =>
    simp only [List.cons_append, run]
    exact ih _ _

theorem protectedTrigger (pre post : List Bool) (old new : Bool) (scale remaining : Nat)
    (alarm : 80 * 87 * scale ≤ total (run 0 1 (pre ++ new :: post)) scale remaining) :
    20 * 87 * scale ≤ total (run 0 1 (pre ++ old :: post)) scale remaining := by
  have bound := oneFault 0 1 pre post old new
  unfold total at *
  omega

end TFCD

#print axioms TFCD.fairStep
#print axioms TFCD.crossingBound
#print axioms TFCD.fivePercent
#print axioms TFCD.continued
#print axioms TFCD.oneFault
#print axioms TFCD.protectedTrigger
