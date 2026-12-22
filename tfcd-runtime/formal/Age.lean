import Std

namespace TFCD

def agePick (present : Bool) (source stamp now ttl fallback candidate : Nat) : Nat :=
  if present ∧ 0 < source ∧ source ≤ stamp ∧ stamp ≤ now ∧ now ≤ source + ttl
  then candidate else fallback

theorem ageLate (present : Bool) (source stamp now ttl fallback candidate : Nat)
    (late : source + ttl < now) :
    agePick present source stamp now ttl fallback candidate = fallback := by
  unfold agePick
  split <;> omega

/-- The latest eligible observation precedes a decision by two periods. -/
theorem ageSlow (present : Bool) (source stamp now fallback candidate period : Nat)
    (slow : period ≥ 5000000) (delay : source + 2 * period ≤ now) :
    agePick present source stamp now 8000000 fallback candidate = fallback := by
  apply ageLate
  omega

/-- At a fixed 1 ms cadence with positive seal offset, one version can cover
    at most six consecutive accepted decisions. -/
theorem ageSpan (first last source : Nat)
    (lag : source + 2 ≤ first)
    (fresh : last * 1000000 + 1 ≤ source * 1000000 + 8000000) :
    last + 1 ≤ first + 6 := by
  omega

/-- Fixed period and seal cost, first group already warmed up, all services on time.
    The branch that skips a commit has enough slack for the next identical cost. -/
theorem ageTrigger (source current next : Nat) (flush : Bool)
    (start : current = next - 1000000)
    (later : 1000000 ≤ next)
    (service : flush = true → next ≤ source + 2005000)
    (spare : flush = false → current + 1000000 < source + 8000000) :
    next ≤ source + 8000000 := by
  cases flush <;> simp_all <;> omega

/-- Bounded integer residual in any common signed fixed-point units. -/
theorem ageClip (margin amount limit : Int)
    (low : -limit ≤ amount) (high : amount ≤ limit)
    (away : margin ≤ -limit ∨ margin > limit) (positive : 0 < limit) :
    (0 < margin + amount ↔ 0 < margin) := by
  omega

#print axioms TFCD.ageLate
#print axioms TFCD.ageSlow
#print axioms TFCD.ageSpan
#print axioms TFCD.ageTrigger
#print axioms TFCD.ageClip
end TFCD
