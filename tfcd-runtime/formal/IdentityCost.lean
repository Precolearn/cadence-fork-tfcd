import Std

namespace TFCD

def assignedGain (delta : Nat → Int) (belongs : Nat → Bool) : Nat → Int
  | 0 => 0
  | n + 1 => assignedGain delta belongs n + if belongs n then delta n else 0

theorem hiddenOwner (delta : Nat → Int) (n : Nat)
    (safe : ∀ belongs : Nat → Bool, 0 ≤ assignedGain delta belongs n)
    (i : Nat) (hi : i < n) : 0 ≤ delta i := by
  have isolate : ∀ m, assignedGain delta (fun j => decide (i = j)) m =
      if i < m then delta i else 0 := by
    intro m
    induction m with
    | zero => simp [assignedGain]
    | succ m ih =>
      rw [assignedGain, ih]
      simp only [decide_eq_true_eq]
      by_cases eq : i = m
      · subst i
        simp
      · simp [eq, show i < m + 1 ↔ i < m by omega]
  have h := safe (fun j => decide (i = j))
  rw [isolate, if_pos hi] at h
  exact h

namespace Bill

-- Unfold the decisions on one fixed external path. The two answer branches
-- denote the truthful and the inverted reply, even when H is correct.
inductive Plan where
  | stop
  | stay (next : Plan)
  | switchToC (next : Plan)
  | ask (correct inverted : Plan)

def reset (fresh : Bool) : Nat := if fresh then 2 else 1

-- 'left' counts missing supporting answers at this decision. The model is
-- generous. Free information can select the next step and skip any bad proposal.
-- Even the first contradiction on this question cannot certify which vote erred.
def secures : Plan → Bool → Nat → Nat → Nat → Prop
  | .stop, _, _, need, _ => need = 0
  | .stay more, fresh, _, need, cap =>
    secures more fresh (reset fresh) need cap
  | .switchToC more, fresh, left, need, cap =>
    left = 0 ∧ secures more fresh (reset fresh) (need - 1) cap
  | .ask yes no, fresh, left, need, cap =>
    cap > 0 ∧ secures yes fresh (left - 1) need (cap - 1) ∧
      (fresh = true → secures no false left need (cap - 1))

def due (fresh : Bool) (left need : Nat) :=
  if need = 0 then 0
  else if fresh then 2 * (need - 1) + min 2 left + (if need > 1 ∨ left > 0 then 1 else 0)
  else need - 1 + min 1 left

def price (need : Nat) := if need = 0 then 0 else 2 * need + 1

-- Witnesses only for the relaxed single-path problem with a favorable
-- opportunity at every decision. These do not identify real opportunities.
def afterFault : Nat → Plan
  | 0 => .stop
  | n + 1 => .ask (.switchToC (afterFault n)) .stop

def favorable : Nat → Plan
  | 0 => .stop
  | n + 1 =>
    .ask (.ask (.switchToC (favorable n)) (afterFault (n + 1)))
      (.ask (afterFault (n + 1)) .stop)

end Bill
open Bill

theorem remainingCost (strategy : Plan) (fresh : Bool) (left need cap : Nat)
    (ok : secures strategy fresh left need cap) : due fresh left need ≤ cap := by
  induction strategy generalizing fresh left need cap with
  | stop =>
    simp only [secures] at ok
    simp [ok, due]
  | stay more ih =>
    simp only [secures] at ok
    have next := ih _ _ _ _ ok
    by_cases zero : need = 0
    · simp [due, zero]
    cases fresh <;> simp [due, reset, zero] at next ⊢ <;> (try split) <;> omega
  | switchToC more ih =>
    simp only [secures] at ok
    have next := ih _ _ _ _ ok.2
    have done := ok.1
    subst left
    by_cases small : need ≤ 1
    · have h : ¬ 1 < need := by omega
      cases fresh <;> simp [due, h] <;> split <;> omega
    have nz : need - 1 ≠ 0 := by omega
    have pos : need ≠ 0 := by omega
    cases fresh <;> simp [due, reset, nz, pos, show 1 < need by omega] at next ⊢ <;> omega
  | ask correct inverted good bad =>
    simp only [secures] at ok
    have pos := ok.1
    have yes := good _ _ _ _ ok.2.1
    by_cases zero : need = 0
    · simp [due, zero]
    cases fresh with
    | false =>
      simp [due, zero] at yes ⊢
      omega
    | true =>
      have no := bad _ _ _ _ (ok.2.2 rfl)
      simp [due, zero] at yes no ⊢
      split at yes <;> split <;> omega

theorem freshCost (strategy : Plan) (wins cap : Nat) (ok : secures strategy true 2 wins cap) :
    price wins ≤ cap := by
  have h := remainingCost _ _ _ _ _ ok
  simp [due, price] at h ⊢
  split at h <;> split <;> omega

theorem sharedPrefixCost (whole prefixPlan : Plan) (wins late budgetA budgetB : Nat)
    (a : secures whole true 2 wins budgetA)
    (b : secures prefixPlan true 2 (wins - late) budgetB) :
    price wins + price (wins - late) ≤ budgetA + budgetB :=
  Nat.add_le_add (freshCost _ _ _ a) (freshCost _ _ _ b)

theorem costAfterFault (wins cap : Nat) (enough : wins ≤ cap) :
    secures (afterFault wins) false 1 wins cap := by
  induction wins generalizing cap with
  | zero => simp [afterFault, secures]
  | succ n ih =>
    rw [afterFault, secures]
    refine ⟨by omega, ?_, by simp⟩
    rw [secures]
    exact ⟨rfl, ih (cap - 1) (by omega)⟩

theorem favorableCost (wins cap : Nat) (enough : price wins ≤ cap) :
    secures (favorable wins) true 2 wins cap := by
  induction wins generalizing cap with
  | zero => simp [favorable, secures]
  | succ n ih =>
    simp [price] at enough
    have tail := costAfterFault (n+1) (cap-1-1) (by omega)
    rw [favorable, secures]
    refine ⟨by omega, ?_, ?_⟩
    · rw [secures]
      refine ⟨by omega, ?_, fun _ => tail⟩
      rw [secures]
      exact ⟨rfl, ih (cap-1-1) (by
        simp [price]
        split <;> omega)⟩
    · intro _
      rw [secures]
      exact ⟨by omega, tail, by simp⟩

end TFCD

#print axioms TFCD.hiddenOwner
#print axioms TFCD.remainingCost
#print axioms TFCD.freshCost
#print axioms TFCD.sharedPrefixCost
#print axioms TFCD.costAfterFault
#print axioms TFCD.favorableCost
