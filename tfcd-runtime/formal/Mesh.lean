import Std

/- Scalar envelopes for a finite feedback grid. A distance may be an upper
   bound on a block norm. No statement identifies real arithmetic with C. -/
namespace TFCD

def meshRate (c : Rat) : Rat := c * (1 + 4/256)

/-- Sum four incoming contributions (zero for a missing edge) in a common norm. -/
theorem meshRow {a r w e n s c d : Rat} (hc : 0 ≤ c)
    (hr : r ≤ d) (hw : w ≤ d) (he : e ≤ d) (hn : n ≤ d) (hs : s ≤ d)
    (localBound : a ≤ c * (r + (w+e+n+s)/256)) :
    a ≤ meshRate c * d := by
  have u : r + (w+e+n+s)/256 ≤ (1 + 4/256) * d := by grind
  have h := Rat.mul_le_mul_of_nonneg_left u hc
  unfold meshRate
  grind

/-- The global uniform envelope follows even for directed cycles. -/
theorem meshGlobal {ι : Type} (z center west east north south : ι → Rat)
    {c d : Rat} (hc : 0 ≤ c)
    (bounded : ∀ i, center i ≤ d ∧ west i ≤ d ∧ east i ≤ d ∧ north i ≤ d ∧ south i ≤ d)
    (row : ∀ i, z i ≤ c * (center i + (west i + east i + north i + south i)/256)) :
    ∀ i, z i ≤ meshRate c * d := by
  intro i
  obtain ⟨a,b,g,f,j⟩ := bounded i
  exact meshRow hc a b g f j (row i)

/-- If a row is skipped, both its current state and its dependencies stayed
    unchanged. The evaluated rows supply their own residual checks. -/
theorem meshRefresh {ι α : Type} (metric : α → α → Rat)
    (old value before after : ι → α) (active : ι → Prop) (ε : Rat)
    (untouched : ∀ i, ¬ active i → old i = value i ∧ before i = after i ∧ metric (old i) (before i) ≤ ε)
    (tested : ∀ i, active i → metric (value i) (after i) ≤ ε) :
    ∀ i, metric (value i) (after i) ≤ ε := by
  intro i
  by_cases a : active i
  · exact tested i a
  · obtain ⟨h, g, b⟩ := untouched i a
    rw [← h, ← g]
    exact b

/-- Transfer a computed residual and an evaluation error to a global
    fixed-point error, assuming the finite maximum and fixed point exist. -/
theorem meshResidual {ι α : Type} (metric : α → α → Rat)
    (tri : ∀ a b c, metric a c ≤ metric a b + metric b c)
    (x z h : ι → α) (F : (ι → α) → ι → α)
    {d c ε η : Rat} (rate : meshRate c ≤ 66/100)
    (fixed : F z = z) (atMax : ∃ i, metric (x i) (z i) = d)
    (contraction : ∀ i, metric (F x i) (F z i) ≤ meshRate c * d)
    (eval : ∀ i, metric (h i) (F x i) ≤ η)
    (done : ∀ i, metric (x i) (h i) ≤ ε) :
    d ≤ (ε + η)/(1 - meshRate c) := by
  obtain ⟨i, attains⟩ := atMax
  have a := tri (x i) (h i) (z i)
  have b := tri (h i) (F x i) (z i)
  have g := contraction i
  rw [fixed] at g
  have := eval i
  have := done i
  have pos : 0 < 1 - meshRate c := by grind
  apply Rat.le_of_mul_le_mul_right _ pos
  rw [Rat.div_mul_cancel (by grind)]
  grind

#print axioms TFCD.meshRow
#print axioms TFCD.meshGlobal
#print axioms TFCD.meshRefresh
#print axioms TFCD.meshResidual
end TFCD
