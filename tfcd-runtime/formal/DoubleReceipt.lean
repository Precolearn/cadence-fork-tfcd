import Std

namespace TFCD

def drAnswer (truth left right : Bool) : Option Bool :=
  if left = right then some (truth ^^ left) else none

theorem drSymmetric (t a b : Bool) :
    drAnswer t a b = drAnswer t b a := by
  cases a <;> cases b <;> rfl

theorem drDrop (t a b : Bool) :
    drAnswer t a b = none ↔ a ≠ b := by
  cases a <;> cases b <;> simp [drAnswer]

theorem drCounterfeit (t : Bool) :
    drAnswer t true true = drAnswer (!t) false false ∧
    drAnswer t true true ≠ some t := by
  cases t <;> decide

theorem drOnly (t a b v : Bool) (out : drAnswer t a b = some v) (bad : t ≠ v) :
    a = true ∧ b = true := by
  cases t <;> cases a <;> cases b <;> cases v <;> simp_all [drAnswer]

theorem drBudget (drops falseClaims : Nat) (h : drops + 2 * falseClaims ≤ 2) :
    (drops ≤ 2 ∧ falseClaims = 0) ∨ (drops = 0 ∧ falseClaims = 1) := by omega

-- The input of ask is the list of corrupted addresses, ordered by issue time.
-- Requests at t depend only on corruptions returned before t.
def drCausal (ask : List Nat → Nat → Bool) : Prop :=
  ∀ xs ys t, xs.filter (fun j => j + 4 < t) = ys.filter (fun j => j + 4 < t) →
    ask xs t = ask ys t

theorem drPrefix (ask : List Nat → Nat → Bool) (ok : drCausal ask)
    (a b t : Nat) (early : t ≤ b+4) : ask [a,b] t = ask [a] t := by
  apply ok
  have h : ¬ b + 4 < t := by omega
  simp [List.filter, h]

theorem drFirst (ask : List Nat → Nat → Bool) (ok : drCausal ask)
    (a t : Nat) (early : t ≤ a+4) : ask [a] t = ask [] t := by
  apply ok
  have h : ¬ a + 4 < t := by omega
  simp [List.filter, h]

theorem drAllPairs (ask : List Nat → Nat → Bool) (ok : drCausal ask)
    (a b : Nat) (order : a ≤ b) :
    (ask [a,b] a ∧ ask [a,b] b) ↔ (ask [] a ∧ ask [a] b) := by
  rcases Nat.eq_or_lt_of_le order with h | h
  · subst b
    rw [drPrefix ask ok a a a (by omega),drFirst ask ok a a (by omega)]
  · rw [drPrefix ask ok a b a (by omega),drPrefix ask ok a b b (by omega),
        drFirst ask ok a a (by omega)]

theorem drMasks (q additions removals d : Nat)
    (pairs : 2 * d + 2 * removals = q * (q-1) + 2 * additions) :
    1 + 3*q + 4*d + 4*removals = 1 + 3*q + 2*(q*(q-1)) + 4*additions := by omega

theorem drLast (j : Nat) :
    (j+4 < 680 ↔ j ≤ 675) ∧ (j+5 < 680 ↔ j < 675) := by omega

theorem drIndirect (a k : Nat) (h : a+5 ≤ k) (trigger : k+5 < 680) :
    a+10 < 680 ∧ a < k := by omega

end TFCD
#print axioms TFCD.drSymmetric
#print axioms TFCD.drDrop
#print axioms TFCD.drCounterfeit
#print axioms TFCD.drOnly
#print axioms TFCD.drBudget
#print axioms TFCD.drPrefix
#print axioms TFCD.drFirst
#print axioms TFCD.drAllPairs
#print axioms TFCD.drMasks
#print axioms TFCD.drLast
#print axioms TFCD.drIndirect
