import Std

namespace TFCD

-- On the clean transcript d accepted answers have at least two positive
-- receipts, s have exactly one. k denotes all acceptances including guesses.
def lvBacked (d s : Int) : Int := d + max 0 (s-1)
def lvRounds (g : Int) : Int := (g+1)/2
def lvFee (g : Int) : Int := min (2*lvRounds g) (lvRounds g + 2)
def lvWorst (g : Int) : Int := if g ≤ 0 then 0 else lvFee g + 1

theorem lvSafe (right k : Int) : 0 ≤ right - (k-right) ↔ k ≤ 2*right := by omega

theorem lvFirst (d s k : Int) (h : s+d ≤ k ∧ k = 1 ∧ 0 ≤ s ∧ 0 ≤ d)
    (safe : k ≤ 2*lvBacked d s) : d = 1 ∧ s = 0 := by
  unfold lvBacked at safe
  omega

theorem lvClean (g d s k : Int) (h : 0 < g ∧ g ≤ k ∧ 0 < d ∧ 0 ≤ s)
    (safe : k ≤ 2*lvBacked d s) : lvFee g ≤ 2*d+s := by
  unfold lvFee lvRounds lvBacked at *
  omega

theorem lvTight (g d s k cost : Int) (h : 0 < g ∧ g ≤ k ∧ 0 < d ∧ 0 ≤ s)
    (safe : k ≤ 2*lvBacked d s) (payments : 2*d+s ≤ cost ∧ cost ≤ lvFee g) :
    cost = 2*d+s ∧ cost = lvFee g ∧ k ≤ 2*lvRounds g ∧
    ((s = 0 ∧ d = lvRounds g ∧ d ≤ 2) ∨ (d = 1 ∧ s = lvRounds g ∧ 2 ≤ s)) := by
  unfold lvFee lvRounds lvBacked at *
  omega

theorem lvNoMiss (g k misses : Int)
    (h : 0 ≤ misses ∧ k ≤ 2*lvRounds g ∧ g ≤ k - 2*misses) :
    misses = 0 := by
  unfold lvRounds at *
  omega

-- The last vote is now negative. A tied pair can certify neither sign.
-- In the singleton case one earlier singleton can still be false.
theorem lvLast (g d s k : Int)
    (tight : (s = 0 ∧ d = lvRounds g) ∨ (d = 1 ∧ s = lvRounds g ∧ 2 ≤ s))
    (safe : k ≤ 2*(if s = 0 then d-1 else d + max 0 (s-2))) : k < g := by
  unfold lvRounds at *
  split at safe <;> omega

theorem lvLower (g d s k cost after : Int) (h : 0 < g ∧ g ≤ k ∧ 0 < d ∧ 0 ≤ s)
    (safe : k ≤ 2*lvBacked d s) (paid : 2*d+s ≤ cost)
    (keep : g ≤ after)
    (flip : cost ≤ lvFee g → after ≤ 2*(if s = 0 then d-1 else d + max 0 (s-2))) :
    lvWorst g ≤ cost := by
  unfold lvWorst
  split
  · omega
  by_cases hc : cost ≤ lvFee g
  · obtain ⟨_,_,_,p⟩ := lvTight g d s k cost h safe ⟨paid,hc⟩
    have := lvLast g d s after (by omega) (flip hc)
    omega
  · omega

theorem lvCovered (g k right : Int)
    (h : 0 < g ∧ 0 < k ∧ k ≤ g ∧ 1 ≤ right)
    (paid : min (k-1) (lvRounds g) ≤ right) :
    0 ≤ right - (k-right) := by
  unfold lvRounds at *
  omega

theorem lvAttain (g : Int) (h : 0 < g) :
    lvWorst g = 2 + (if g ≤ 2 then 0 else lvRounds g) + 1 := by
  unfold lvWorst lvFee lvRounds
  split <;> split <;> omega

theorem lvMirror (g b early late : Int)
    (h : 0 ≤ b ∧ g ≤ early+late ∧ late ≤ b) :
    max 0 (g-b) ≤ max 0 early ∧ lvWorst (max 0 (g-b)) ≤ lvWorst (max 0 early) := by
  unfold lvWorst lvFee lvRounds
  split <;> split <;> omega

end TFCD
#print axioms TFCD.lvSafe
#print axioms TFCD.lvFirst
#print axioms TFCD.lvClean
#print axioms TFCD.lvTight
#print axioms TFCD.lvNoMiss
#print axioms TFCD.lvLast
#print axioms TFCD.lvLower
#print axioms TFCD.lvCovered
#print axioms TFCD.lvAttain
#print axioms TFCD.lvMirror
