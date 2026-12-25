import Std

namespace TFCD

inductive Basis where
  | signed | positive | negative | center
  deriving DecidableEq

abbrev Evidence := Bool × Bool × Int
abbrev Tally := Int × Int

def score (b : Basis) (a ok : Bool) (w : Int) : Tally :=
  let truth := if ok then a else !a
  match b with
  | .signed =>
    let v := if ok then 2*w else -(2*w)
    if a then (0, v) else (v, 0)
  | .positive => if truth then (0, 2*w) else (2*w, 0)
  | .negative => if truth then (-(2*w), 0) else (0, -(2*w))
  | .center => if truth then (-w, w) else (w, -w)

def gap (s : Tally) := s.2 - s.1

def sumVotes (b : Basis) : List Evidence → Tally
  | [] => (0, 0)
  | (a, ok, w) :: xs =>
    let v := score b a ok w
    let r := sumVotes b xs
    (v.1 + r.1, v.2 + r.2)

theorem oneGap (b : Basis) (a ok : Bool) (w : Int) :
    gap (score b a ok w) = gap (score .signed a ok w) := by
  cases b <;> cases a <;> cases ok <;> simp [score, gap] <;> omega

theorem allGaps (b : Basis) (xs : List Evidence) :
    gap (sumVotes b xs) = gap (sumVotes .signed xs) := by
  induction xs with
  | nil => rfl
  | cons head xs ih =>
    obtain ⟨a, ok, w⟩ := head
    have h := oneGap b a ok w
    simp only [sumVotes, gap] at h ih ⊢
    omega

theorem sameFixedChoice (b : Basis) (xs : List Evidence) (c : Tally) :
    (sumVotes b xs).2 + c.2 > (sumVotes b xs).1 + c.1 ↔
      (sumVotes .signed xs).2 + c.2 > (sumVotes .signed xs).1 + c.1 := by
  have h := allGaps b xs
  unfold gap at h
  omega

theorem centerBalanced (xs : List Evidence) :
    (sumVotes .center xs).1 + (sumVotes .center xs).2 = 0 := by
  induction xs with
  | nil => rfl
  | cons head xs ih =>
    obtain ⟨a, ok, w⟩ := head
    cases a <;> cases ok <;> simp only [sumVotes, score, Bool.not_true, Bool.not_false,
      if_true, Bool.false_eq_true, if_false] <;> omega

theorem centerUnique (xs : List Evidence) (u : Tally)
    (balanced : u.1 + u.2 = 0) (same : gap u = gap (sumVotes .signed xs)) :
    u = sumVotes .center xs := by
  have a := centerBalanced xs
  have b := allGaps .center xs
  unfold gap at same b
  apply Prod.ext <;> omega

theorem absoluteTestDiffers :
    let xs : List Evidence := [(false, false, 4), (true, false, 2)]
    let u := sumVotes .signed xs
    let v := sumVotes .center xs
    u.2 > u.1 ∧ v.2 > v.1 ∧ gap u = gap v ∧ u.2 < -2 ∧ ¬ v.2 < -2 := by
  decide

end TFCD

#print axioms TFCD.oneGap
#print axioms TFCD.allGaps
#print axioms TFCD.sameFixedChoice
#print axioms TFCD.centerBalanced
#print axioms TFCD.centerUnique
#print axioms TFCD.absoluteTestDiffers
