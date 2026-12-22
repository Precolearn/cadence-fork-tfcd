import Std

namespace TFCD

inductive Phase
  | clean | one | two | three | past | dead
deriving DecidableEq

open Phase

-- A true bit records a disagreement with the reported outcome.
def step : Phase → Bool → Phase
  | clean, false => clean
  | clean, true => one
  | one, true => two
  | two, true => three
  | one, false | two, false | three, false | past, false => past
  | _, _ => dead

def run (s : Phase) (xs : List Bool) : Phase := xs.foldl step s

def good (n : Nat) := List.replicate n false
def bad (n : Nat) := List.replicate n true

theorem joinSteps (s : Phase) (a b : List Bool) :
    run s (a ++ b) = run (run s a) b := by
  simp [run]

theorem sameTail (s : Phase) (n : Nat) (h : step s false = s) :
    run s (good n) = s := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [show good (n + 1) = good n ++ [false] by simp [good, List.replicate_succ']]
    rw [joinSteps, ih]
    exact h

def single (xs : List Bool) : Prop :=
  ∃ a b c : Nat, b ≤ 3 ∧ xs = good a ++ bad b ++ good c

theorem noFalseExclusion (xs : List Bool) (h : single xs) : run clean xs ≠ dead := by
  obtain ⟨a, b, c, le, rfl⟩ := h
  rw [joinSteps, joinSteps, sameTail clean a rfl]
  have casesB : b = 0 ∨ b = 1 ∨ b = 2 ∨ b = 3 := by omega
  rcases casesB with rfl | rfl | rfl | rfl
  · change run clean (good c) ≠ dead
    rw [sameTail clean c rfl]
    decide
  all_goals
    cases c with
    | zero => decide
    | succ c =>
      rw [show good (c+1) = [false] ++ good c by simp [good, List.replicate_succ]]
      rw [joinSteps]
      change run past (good c) ≠ dead
      rw [sameTail past c rfl]
      decide

def describes : Phase → List Bool → Prop
  | clean, xs => ∃ a, xs = good a
  | one, xs => ∃ a, xs = good a ++ [true]
  | two, xs => ∃ a, xs = good a ++ [true,true]
  | three, xs => ∃ a, xs = good a ++ [true,true,true]
  | past, xs => single xs
  | dead, _ => True

theorem correctStep (s : Phase) (xs : List Bool) (b : Bool) (h : describes s xs) :
    describes (step s b) (xs ++ [b]) := by
  cases s with
  | clean =>
    obtain ⟨a, rfl⟩ := h
    cases b
    · exact ⟨a+1, by simp [good, List.replicate_succ']⟩
    · exact ⟨a, rfl⟩
  | one =>
    obtain ⟨a, rfl⟩ := h
    cases b
    · exact ⟨a,1,1,by decide,rfl⟩
    · exact ⟨a, by simp⟩
  | two =>
    obtain ⟨a, rfl⟩ := h
    cases b
    · exact ⟨a,2,1,by decide,rfl⟩
    · exact ⟨a, by simp⟩
  | three =>
    obtain ⟨a, rfl⟩ := h
    cases b
    · exact ⟨a,3,1,by decide,rfl⟩
    · trivial
  | past =>
    obtain ⟨a,k,c,le,rfl⟩ := h
    cases b
    · exact ⟨a,k,c+1,le,by simp [good, List.replicate_succ']⟩
    · trivial
  | dead => cases b <;> trivial

theorem history (xs : List Bool) : describes (run clean xs) xs := by
  suffices h : ∀ ys : List Bool, describes (run clean ys.reverse) ys.reverse by
    simpa using h xs.reverse
  intro ys
  induction ys with
  | nil => exact ⟨0,rfl⟩
  | cons b ys ih =>
    rw [List.reverse_cons, joinSteps]
    exact correctStep _ _ b ih

theorem recognized (xs : List Bool) : run clean xs ≠ dead ↔ single xs := by
  refine ⟨?_, noFalseExclusion xs⟩
  have h := history xs
  generalize run clean xs = s at *
  intro live
  cases s with
  | clean => obtain ⟨a,rfl⟩ := h; exact ⟨a,0,0,by decide,by simp [bad,good]⟩
  | one => obtain ⟨a,rfl⟩ := h; exact ⟨a,1,0,by decide,by simp [bad,good]⟩
  | two => obtain ⟨a,rfl⟩ := h; exact ⟨a,2,0,by decide,by simp [bad,good]⟩
  | three => obtain ⟨a,rfl⟩ := h; exact ⟨a,3,0,by decide,by simp [bad,good]⟩
  | past => exact h
  | dead => contradiction

-- Presence constraints and the representability of the true world are assumptions.
theorem unanimous {World : Type} (truth : World) (seen : World → Prop)
    (bits : World → List Bool) (direction : World → Bool) (answer : Bool)
    (visible : seen truth) (bounded : single (bits truth))
    (same : ∀ w, seen w → run clean (bits w) ≠ dead → direction w = answer) :
    direction truth = answer :=
  same truth visible (noFalseExclusion _ bounded)

end TFCD

#print axioms TFCD.joinSteps
#print axioms TFCD.sameTail
#print axioms TFCD.noFalseExclusion
#print axioms TFCD.correctStep
#print axioms TFCD.history
#print axioms TFCD.recognized
#print axioms TFCD.unanimous
