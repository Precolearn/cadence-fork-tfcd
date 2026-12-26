import Std
namespace TFCD

def followObserve (q b : Bool) : Option Bool := if q then some b else none

theorem followHidden (x y : Bool) : followObserve false x = followObserve false y := rfl

theorem followSeen (x y : Bool) : followObserve true x = followObserve true y ↔ x = y := by
  simp [followObserve]

def followTrace {S : Type} (ask : S → Bool) (step : S → Option Bool → S) :
    S → List Bool → List S
  | _, [] => []
  | s, b :: tail => s :: followTrace ask step (step s (followObserve (ask s) b)) tail

def followSame {S : Type} (ask : S → Bool) (step : S → Option Bool → S) :
    S → List Bool → List Bool → Prop
  | _, [], [] => True
  | s, b :: l, c :: r => (ask s = true → b = c) ∧
      followSame ask step (step s (followObserve (ask s) b)) l r
  | _, _, _ => False

theorem followReplay {S : Type} (ask : S → Bool) (step : S → Option Bool → S)
    (s : S) (l r : List Bool) (h : followSame ask step s l r) :
    followTrace ask step s l = followTrace ask step s r := by
  induction l generalizing s r with
  | nil => cases r <;> simp_all [followSame, followTrace]
  | cons b l ih =>
    cases r with
    | nil => simp [followSame] at h
    | cons c r =>
      rw [followSame] at h
      have e : followObserve (ask s) b = followObserve (ask s) c := by
        cases e : ask s with
        | false => rfl
        | true => rw [h.1 e]
      simp only [followTrace]
      rw [← e, ih _ _ h.2]

theorem followSeparate : followObserve false false = followObserve false true ∧
    followObserve true false ≠ followObserve true true := by decide

def followPass (old fresh keep misses : Int) : Prop :=
  old ≥ 0 ∧ fresh ≥ 0 ∧ keep ≥ 0 ∧ misses = 0
instance (x y z n : Int) : Decidable (followPass x y z n) := by unfold followPass; infer_instance

theorem followReject (a b c d : Int) (h : b < 0) : ¬ followPass a b c d := by
  unfold followPass; omega

theorem followLoss (a b c d : Int) (h : c < 0) : ¬ followPass a b c d := by
  unfold followPass; omega

theorem followDispute (a b c d : Int) (h : d > 0) : ¬ followPass a b c d := by
  unfold followPass; omega

theorem followFirst (bad : Nat → Prop) (i j : Nat)
    (e : bad i) (h : ∀ t, t < j → ¬ bad t) : j ≤ i := by
  by_cases gt : i < j
  · exact False.elim (h i gt e)
  omega

theorem followUnvisited (count n : Nat) (h : count ≤ n) : count + (n-count) = n := by omega

theorem followCounterexample : ∃ f : Nat → Bool, f 1 = false ∧ f 0 = true :=
  ⟨fun i => i == 0, by decide⟩

end TFCD

#print axioms TFCD.followHidden
#print axioms TFCD.followSeen
#print axioms TFCD.followReplay
#print axioms TFCD.followSeparate
#print axioms TFCD.followReject
#print axioms TFCD.followLoss
#print axioms TFCD.followDispute
#print axioms TFCD.followFirst
#print axioms TFCD.followUnvisited
#print axioms TFCD.followCounterexample
