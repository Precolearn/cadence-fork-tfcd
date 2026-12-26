import Std

namespace TFCD

-- a = b - 1. The previous tick leaves at most a-1 due at the next tick.
theorem caUrgent (a old current : Nat) (h : old+1 ≤ a)
    (added : current ≤ old+1) : current+1 ≤ a+1 := by omega

-- The arrival can use the last slot only if it is not urgent.
theorem caQueue (a s old current : Nat) (ha : 1 ≤ a) (hs : 1 ≤ s)
    (inv : old+1 ≤ a*(s+1)) (added : current ≤ old+1) :
    current-(a+1)+1 ≤ a*s := by
  rw [Nat.mul_add, Nat.mul_one] at inv
  have : 0 < a*s := Nat.mul_pos ha hs
  omega

-- A sorted prefix of length paid clears every deficit iff it does so
-- for every cumulative deadline count, including the largest tie class.
theorem caPrefix (count quota paid : Nat) :
    count-paid ≤ quota ↔ count-quota ≤ paid := by omega

theorem caEnough (a s old current : Nat) (ha : 1 ≤ a) (hs : 1 ≤ s)
    (inv : old+1 ≤ a*(s+1)) (added : current ≤ old+1) :
    current-(a*s-1) ≤ a+1 := by
  have := caQueue a s old current ha hs inv added
  omega

theorem caMonotone (old proposed actual : Nat)
    (x : old ≤ actual) (y : proposed ≤ actual) : max old proposed ≤ actual := by omega

theorem caDefault (d best delta : Int) (safe : delta ≤ 2-(d-best)) :
    d+delta-best < 3 := by omega

theorem caAhead (d best delta : Int) (safe : delta ≤ d-best-3) :
    best+delta+3 ≤ d := by omega

theorem caEarlier (p rival delta : Int) (safe : delta ≤ rival-p-1) :
    p+delta < rival := by omega

theorem caLater (p rival delta : Int) (safe : delta ≤ rival-p) :
    p+delta ≤ rival := by omega

theorem caMoves (n i wallet returns : Nat) (hi : i < n) (h : n ≤ wallet) :
    i < wallet+returns := by omega

theorem caPair (a b u v : Nat) (before : a < b) :
    a+u < b+u ∧ (a+v ≤ b+v) := by omega

theorem caLast (b slot t n : Nat) (urgent : slot=b → t+1 < n) (inRange : t < n) :
    (if slot=b then t+1 else t) < n := by
  split
  · exact urgent (by assumption)
  · exact inRange

theorem caDelay {α : Type} (x y : Nat → α) (t : Nat)
    (past : ∀ i, i < t → x i = y i) (now : x t = y t) (k : Nat) :
    (if k < t+1 then x k else y k) = y k := by
  split
  · by_cases e : k=t
    · simpa [e] using now
    · exact past k (by omega)
  · rfl

end TFCD
#print axioms TFCD.caUrgent
#print axioms TFCD.caQueue
#print axioms TFCD.caPrefix
#print axioms TFCD.caEnough
#print axioms TFCD.caMonotone
#print axioms TFCD.caDefault
#print axioms TFCD.caAhead
#print axioms TFCD.caEarlier
#print axioms TFCD.caLater
#print axioms TFCD.caMoves
#print axioms TFCD.caPair
#print axioms TFCD.caLast
#print axioms TFCD.caDelay
