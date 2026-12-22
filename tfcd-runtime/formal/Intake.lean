import Std

namespace TFCD

-- Ghost input tape for complete seconds. The actual receiver keeps only outstanding items.
structure Lane (Value Sample : Type) where
  tape : List Sample
  through : Nat
  told : Nat
  disk : Value

variable {Value Sample : Type}

inductive Executed (step : Value → Sample → Value) (initial : Value) :
    Lane Value Sample → Prop where
  | start : Executed step initial ⟨[], 0, 0, initial⟩
  | accept {s} (h : Executed step initial s) (a : Sample)
      (room : s.tape.length < s.told + 4) :
      Executed step initial {s with tape := s.tape ++ [a]}
  | replace {s} (h : Executed step initial s)
      (idle : s.told = s.through)
      (left right : List Sample) (a : Sample)
      (next : s.tape = left ++ a :: right)
      (atEnd : left.length = s.through) :
      Executed step initial {s with through := s.through+1, disk := step s.disk a}
  | report {s} (h : Executed step initial s) (done : s.told < s.through) :
      Executed step initial {s with told := s.through}

def laneCorrect (step : Value → Sample → Value) (initial : Value)
    (s : Lane Value Sample) : Prop :=
  s.told ≤ s.through ∧ s.through ≤ s.told + 1 ∧
  s.through ≤ s.tape.length ∧ s.tape.length ≤ s.told + 4 ∧
  s.disk = (s.tape.take s.through).foldl step initial

theorem intakePrefix (step : Value → Sample → Value) (initial : Value)
    {s : Lane Value Sample} (h : Executed step initial s) :
    laneCorrect step initial s := by
  induction h with
  | start => simp [laneCorrect]
  | @accept s _ a room ih =>
    obtain ⟨lo, hi, enough, cap, disk⟩ := ih
    simp only [laneCorrect, List.length_append, List.length_singleton]
    exact ⟨lo, hi, by omega, by omega, by rw [List.take_append_of_le_length enough]; exact disk⟩
  | @replace s _ idle left right a next atEnd ih =>
    obtain ⟨lo, hi, enough, cap, disk⟩ := ih
    have more : s.through < s.tape.length := by
      rw [next, List.length_append, List.length_cons]
      omega
    simp only [laneCorrect]
    refine ⟨by omega, by omega, more, cap, ?_⟩
    rw [disk, next, ← atEnd]
    have keep : left.take (left.length + 1) = left := List.take_of_length_le (by omega)
    simp [List.take_append, keep]
  | @report s _ done ih =>
    obtain ⟨lo, hi, enough, cap, disk⟩ := ih
    exact ⟨Nat.le_refl _, Nat.le_succ _, enough, by dsimp; omega, disk⟩

theorem intakeBound (step : Value → Sample → Value) (initial : Value)
    {s : Lane Value Sample} (h : Executed step initial s) :
    s.tape.length - s.told ≤ 4 ∧ s.through - s.told ≤ 1 ∧
    s.told ≤ s.through ∧ s.through ≤ s.tape.length := by
  obtain ⟨a, b, c, d, _⟩ := intakePrefix step initial h
  omega

theorem intakeResume (step : Value → Sample → Value) (initial : Value)
    {s : Lane Value Sample} (h : Executed step initial s) (more : List Sample) :
    ((s.tape ++ more).drop s.through).foldl step s.disk =
      (s.tape ++ more).foldl step initial := by
  obtain ⟨_, _, enough, _, disk⟩ := intakePrefix step initial h
  have same : s.disk = ((s.tape ++ more).take s.through).foldl step initial := by
    rw [List.take_append_of_le_length enough]
    exact disk
  rw [same, ← List.foldl_append, List.take_append_drop]

-- Keeping only the suffix not explicitly reported still suffices if reopening
-- yields the actual persisted prefix length. Discard duplicates before replay.
theorem intakeRetained (step : Value → Sample → Value) (initial : Value)
    {s : Lane Value Sample} (h : Executed step initial s) (more : List Sample) :
    (((s.tape ++ more).drop s.told).drop (s.through - s.told)).foldl step s.disk =
      (s.tape ++ more).foldl step initial := by
  have t := intakeBound step initial h
  rw [List.drop_drop, show s.told + (s.through - s.told) = s.through by omega]
  exact intakeResume step initial h more

end TFCD

#print axioms TFCD.intakePrefix
#print axioms TFCD.intakeBound
#print axioms TFCD.intakeResume
#print axioms TFCD.intakeRetained
