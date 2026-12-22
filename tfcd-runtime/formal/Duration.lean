import Std

namespace TFCD

-- The interval has survived until tick 2 before it can change.
def exposed (d : Nat) : List Nat :=
  [d + 1 - 2 - (d + 1 - 3), d + 1 - 3 - (d + 1 - 4),
   d + 1 - 4 - (d + 1 - 8), d + 1 - 8 - (d + 1 - 16),
   d + 1 - 16 - (d + 1 - 32), d + 1 - 32 - (d + 1 - 64),
   d + 1 - 64 - (d + 1 - 128), d + 1 - 128]

theorem riskSplit (d a b : Nat) (le : a ≤ b) :
    (d + 1 - a) - (d + 1 - b) = min (d + 1) b - a := by omega

theorem riskTotal (d : Nat) : (exposed d).sum = d - 1 := by
  simp only [exposed, List.sum_cons, List.sum_nil]
  omega

theorem cutSurvival (d : Nat) (positive : 0 < d) :
    (exposed (d+1)).sum = (exposed d).sum + 1 := by
  rw [riskTotal, riskTotal]
  omega

-- Compact scoring in one bin equals an observation-by-observation sum.
def err (p : Nat) (hit : Bool) : Nat :=
  if hit then (4096 - p) * (4096 - p) else p * p

def binLoss (n h p : Nat) : Nat :=
  (n-h) * (p*p) + h * ((4096-p)*(4096-p))

theorem eventCount (xs : List Bool) : xs.count true ≤ xs.length := by
  exact List.count_le_length

theorem scoreBin (xs : List Bool) (p : Nat) :
    (xs.map (err p)).sum = binLoss xs.length (xs.count true) p := by
  induction xs with
  | nil => simp [binLoss]
  | cons b xs ih =>
    have bound := eventCount xs
    cases b
    · simp only [List.map_cons, List.sum_cons, ih, List.length_cons, List.count_cons,
                 show (false == true) = false by rfl, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
      rw [binLoss, binLoss, show xs.length + 1 - xs.count true = xs.length - xs.count true + 1 by omega]
      simp only [Nat.add_mul, Nat.one_mul, err, Bool.false_eq_true, ↓reduceIte]
      omega
    · simp only [List.map_cons, List.sum_cons, ih, List.length_cons, List.count_cons,
                 beq_self_eq_true, ↓reduceIte]
      simp only [binLoss, Nat.add_sub_add_right, Nat.add_mul, Nat.one_mul, err, ↓reduceIte]
      omega

def clampRate (p : Nat) := max 1 (min 4095 p)

theorem interiorRate (p : Nat) : 1 ≤ clampRate p ∧ clampRate p < 4096 := by
  unfold clampRate
  omega

-- Selection can be reconstructed using 256 historical observations and
-- at most the 15 samples since the last selection.
theorem windowCover (n : Nat) :
    n - 271 ≤ (n - n % 16) - 256 ∧ n % 16 ≤ min n 271 := by omega

theorem tickOrder (start cursor : Nat) (later : start < cursor) :
    start + (cursor - 1 - start) + 1 = cursor := by omega

def canConfirm (stable seen next : Nat) : Prop := next ≠ stable ∧ next = seen

theorem stableWait (stable next : Nat) : ¬ canConfirm stable stable next := by
  simp [canConfirm]

end TFCD

#print axioms TFCD.riskSplit
#print axioms TFCD.riskTotal
#print axioms TFCD.cutSurvival
#print axioms TFCD.eventCount
#print axioms TFCD.scoreBin
#print axioms TFCD.interiorRate
#print axioms TFCD.windowCover
#print axioms TFCD.tickOrder
#print axioms TFCD.stableWait
