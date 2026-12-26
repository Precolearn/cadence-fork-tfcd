import Std
namespace TFCD

def zpUse (s : Int) (want support : Bool) : Bool :=
  if s < 0 then false else if s = 0 then want && support else want

def zpNext (s : Int) (e : Bool × Bool × Bool) : Int :=
  if zpUse s e.1 e.2.1 then s + (if e.2.2 then 1 else -1) else s

def zpEnd (s : Int) : List (Bool × Bool × Bool) → Int
  | [] => s
  | e :: es => zpEnd (zpNext s e) es

def zpMiss (s : Int) : List (Bool × Bool × Bool) → Nat
  | [] => 0
  | e :: es =>
    (if s = 0 ∧ zpUse s e.1 e.2.1 = true ∧ e.2.2 = false then 1 else 0) +
      zpMiss (zpNext s e) es

theorem zpGateZero (w h : Bool) : zpUse 0 w h = (w && h) := by simp [zpUse]

theorem zpPositive (s : Int) (p : s > 0) (w h : Bool) : zpUse s w h = w := by
  simp [zpUse, show ¬ s < 0 by omega, show s ≠ 0 by omega]

theorem zpFrozen (e : Bool × Bool × Bool) : zpNext (-1) e = -1 := by
  simp [zpNext, zpUse]

theorem zpBound (s : Int) (p : s ≥ -1) (e : Bool × Bool × Bool) :
    zpNext s e ≥ -1 := by
  by_cases h : s < 0
  · have a : s = -1 := by omega
    rw [a, zpFrozen]; decide
  · unfold zpNext
    split
    · split <;> omega
    · exact p

theorem zpAccounting (s : Int) (e : Bool × Bool × Bool) :
    (if s < 0 then 1 else 0 : Nat) +
      (if s = 0 ∧ zpUse s e.1 e.2.1 = true ∧ e.2.2 = false then 1 else 0) =
    (if zpNext s e < 0 then 1 else 0) := by
  by_cases h : s < 0
  · simp [zpNext, zpUse, h, show s ≠ 0 by omega]
  · by_cases z : s = 0
    · subst s
      rcases e with ⟨i,a,b⟩
      cases i <;> cases a <;> cases b <;> decide
    · have t : ¬ zpNext s e < 0 := by
        unfold zpNext
        split
        · split <;> omega
        · omega
      simp [z,t,h]

theorem zpMissIdentity (s : Int) (es : List (Bool × Bool × Bool)) :
    (if s < 0 then 1 else 0 : Nat) + zpMiss s es =
    (if zpEnd s es < 0 then 1 else 0) := by
  induction es generalizing s with
  | nil => simp [zpEnd, zpMiss]
  | cons e es ih =>
    rw [zpMiss, ← Nat.add_assoc, zpAccounting, zpEnd, ih]

theorem zpAtMostOne (es : List (Bool × Bool × Bool)) : zpMiss 0 es ≤ 1 := by
  have h := zpMissIdentity 0 es
  by_cases p : zpEnd 0 es < 0 <;> simp [p] at h <;> omega

theorem zpInvariant (s : Int) (p : s ≥ -1) (es : List (Bool × Bool × Bool)) :
    zpEnd s es ≥ -1 := by
  induction es generalizing s with
  | nil => exact p
  | cons e es ih => exact ih _ (zpBound s p e)

theorem zpBetter : zpEnd 0 [(true,false,false),(true,true,true)] >
    zpEnd 0 [(true,true,false),(true,true,true)] := by decide

theorem zpWorse : zpEnd 0 [(true,false,true),(true,true,false)] <
    zpEnd 0 [(true,true,true),(true,true,false)] := by decide

end TFCD
#print axioms TFCD.zpGateZero
#print axioms TFCD.zpPositive
#print axioms TFCD.zpFrozen
#print axioms TFCD.zpBound
#print axioms TFCD.zpAccounting
#print axioms TFCD.zpMissIdentity
#print axioms TFCD.zpAtMostOne
#print axioms TFCD.zpInvariant
#print axioms TFCD.zpBetter
#print axioms TFCD.zpWorse
