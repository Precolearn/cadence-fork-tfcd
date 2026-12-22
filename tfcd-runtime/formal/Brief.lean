import Std

namespace TFCD

/-- Ordinary tag with flags, early site count, work and optional timestamp. -/
def briefTag (flags early work wide : Nat) : Nat :=
  flags + 32 * early + 128 * work + 32768 * wide

theorem briefFields (f e w t : Nat) (hf : f < 32) (he : e ≤ 3) (hw : w ≤ 75) (ht : t ≤ 1) :
    briefTag f e w t % 32 = f ∧
    briefTag f e w t / 32 % 4 = e ∧
    briefTag f e w t / 128 % 128 = w ∧
    briefTag f e w t / 16384 % 2 = 0 ∧
    briefTag f e w t / 32768 = t ∧ briefTag f e w t < 65536 := by
  unfold briefTag
  omega

theorem briefUnique (f e w t a b c d : Nat)
    (hf : f < 32) (he : e ≤ 3) (hw : w ≤ 75) (ht : t ≤ 1)
    (ha : a < 32) (hb : b ≤ 3) (hc : c ≤ 75) (hd : d ≤ 1)
    (same : briefTag f e w t = briefTag a b c d) :
    f = a ∧ e = b ∧ w = c ∧ t = d := by
  have left := briefFields f e w t hf he hw ht
  have right := briefFields a b c d ha hb hc hd
  rw [same] at left
  omega

theorem briefEscape (f e w t x : Nat) (hf : f < 32) (he : e ≤ 3)
    (hw : w ≤ 75) (ht : t ≤ 1) (hx : x < 32) :
    briefTag f e w t < 49152 ∧ 49152 + x < 65535 := by
  unfold briefTag
  omega

/-- Every cut has an explicit timestamp. Otherwise elide exactly a regular step. -/
def briefTime (p q : Int) (cut : Bool) : Option Int :=
  if cut || q != p + 1000000000 then some q else none

theorem briefRestores (p q : Int) (cut : Bool) :
    (briefTime p q cut).getD (p + 1000000000) = q := by
  cases cut <;> by_cases h : q = p + 1000000000 <;> simp [briefTime, h]

/-- Advance the saved prefix and the uncommitted suffix in observed seconds. -/
def briefCommit (k s n : Nat) (urgent : Bool) : Nat × Nat :=
  if urgent ∨ n + 1 = k then (s + n + 1, 0) else (s, n + 1)

theorem briefProgress (k s n : Nat) (urgent : Bool) (below : n < k) :
    (briefCommit k s n urgent).1 + (briefCommit k s n urgent).2 = s+n+1 ∧
    (briefCommit k s n urgent).2 < k ∧
    (urgent = true → (briefCommit k s n urgent).2 = 0) := by
  unfold briefCommit
  split <;> simp_all <;> omega

/-- Short, timestamp and fragment records, a single header and clean end. -/
theorem briefCost (u v w : Nat) (some : 0 < u + v + w) :
    8 + 6*u + 14*v + 26*w + 19 < 8 + 700*(u+v+w) := by omega

/-- For whole contiguous seconds including gaps, an absolute record occurs
    per segment, and the batch sender has at least one packet per segment. -/
theorem briefVersusBatch (n cuts batches : Nat) (start : 0 < batches)
    (included : cuts ≤ batches) :
    8 + 6*n + 8*cuts + 19 < 8 + 13*n + 40*batches := by omega

end TFCD

#print axioms TFCD.briefFields
#print axioms TFCD.briefUnique
#print axioms TFCD.briefEscape
#print axioms TFCD.briefRestores
#print axioms TFCD.briefProgress
#print axioms TFCD.briefCost
#print axioms TFCD.briefVersusBatch
