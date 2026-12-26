import Std

namespace TFCD

-- The state may contain queued feedback. An unqueried outcome never enters it.
def sdObserve (asked truth : Bool) : Option Bool := if asked then some truth else none

def sdRun {S : Type} (start : S) (ask : Nat → S → Bool)
    (step : Nat → S → Option Bool → S) (truth : Nat → Bool) : Nat → S
  | 0 => start
  | n+1 =>
      let s := sdRun start ask step truth n
      step n s (sdObserve (ask n s) (truth n))

theorem sdObs (ask a b : Bool) (h : ask = true → a = b) :
    sdObserve ask a = sdObserve ask b := by
  cases ask <;> simp_all [sdObserve]

theorem sdPrefix {S : Type} (start : S) (ask : Nat → S → Bool)
    (step : Nat → S → Option Bool → S) (a b : Nat → Bool) (n : Nat)
    (h : ∀ t, t < n → ask t (sdRun start ask step a t) = true → a t = b t) :
    sdRun start ask step a n = sdRun start ask step b n := by
  induction n with
  | zero => rfl
  | succ n ih =>
      have prev := ih (fun t ht => h t (by omega))
      simp only [sdRun]
      rw [← prev, sdObs _ _ _ (h n (by omega))]

theorem sdOutput {S A : Type} (start : S) (ask : Nat → S → Bool)
    (step : Nat → S → Option Bool → S) (out : Nat → S → A)
    (a b : Nat → Bool) (n : Nat)
    (h : ∀ t, t < n → ask t (sdRun start ask step a t) = true → a t = b t) :
    out n (sdRun start ask step a n) = out n (sdRun start ask step b n) := by
  rw [sdPrefix start ask step a b n h]

theorem sdAll {I S : Type} (start : I → S) (ask : I → Nat → S → Bool)
    (step : I → Nat → S → Option Bool → S) (a b : Nat → Bool) (n : Nat)
    (h : ∀ t, t < n → (∃ i, ask i t (sdRun (start i) (ask i) (step i) a t) = true) → a t = b t)
    (i : I) :
    sdRun (start i) (ask i) (step i) a n = sdRun (start i) (ask i) (step i) b n := by
  apply sdPrefix
  intro t ht obs
  exact h t ht ⟨i, obs⟩

def sdSign (cut t : Nat) : Bool := decide (cut ≤ t)

theorem sdOne (a b t : Nat) :
    sdSign a t = sdSign b t ↔ (t < a → t < b) ∧ (a ≤ t → b ≤ t) := by
  simp [sdSign]
  omega

theorem sdRange (lo hi a b t : Nat) (h : lo ≤ a ∧ a ≤ hi ∧ lo ≤ b ∧ b ≤ hi)
    (q : t < lo ∨ hi ≤ t) : sdSign a t = sdSign b t := by
  rw [sdOne]
  omega

theorem sdBetween (a b t : Nat) (ab : a ≤ b) :
    sdSign a t ≠ sdSign b t ↔ a ≤ t ∧ t < b := by
  rw [ne_eq, sdOne]
  omega

theorem sdConvex (a b c t : Nat) (ac : a ≤ b ∧ b ≤ c)
    (obs : sdSign a t = sdSign c t) : sdSign a t = sdSign b t := by
  rw [sdOne] at obs ⊢
  omega

theorem sdExample :
    sdSign 160 163 = sdSign 163 163 ∧ sdSign 160 159 = sdSign 163 159 ∧
    sdSign 160 161 ≠ sdSign 163 161 := by decide

end TFCD
#print axioms TFCD.sdObs
#print axioms TFCD.sdPrefix
#print axioms TFCD.sdOutput
#print axioms TFCD.sdAll
#print axioms TFCD.sdOne
#print axioms TFCD.sdRange
#print axioms TFCD.sdBetween
#print axioms TFCD.sdConvex
#print axioms TFCD.sdExample
