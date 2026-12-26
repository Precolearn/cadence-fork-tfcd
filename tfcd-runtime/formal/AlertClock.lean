import Std
namespace TFCD

def clockPositive (xs : List Nat) : Nat := (xs.filter (fun v => decide (0 < v))).length

theorem clockUpper (xs : List Nat) (cap : Nat) (h : ∀ v ∈ xs, v ≤ cap) :
    xs.sum ≤ clockPositive xs * cap := by
  induction xs with
  | nil => simp [clockPositive]
  | cons x xs ih =>
    have b := h x (by simp)
    have l := ih (fun v hv => h v (by simp [hv]))
    unfold clockPositive at *
    by_cases e : x = 0
    · simpa [e] using l
    · have p : 0 < x := by omega
      simp [p, Nat.add_mul]
      omega

theorem clockAny (xs : List Nat) : clockPositive xs ≤ xs.sum := by
  induction xs with
  | nil => simp [clockPositive]
  | cons x xs ih =>
    unfold clockPositive at *
    by_cases p : 0 < x
    · simp [p]; omega
    · simp [p]; omega

def clockSupport (x k : Nat) := 0 < x ∧ x < k
instance (x k : Nat) : Decidable (clockSupport x k) := by unfold clockSupport; infer_instance

theorem clockExtreme (x k : Nat) (h : x ≤ k) :
    ¬ clockSupport x k ↔ x = 0 ∨ x = k := by unfold clockSupport; omega

theorem clockSaturated (f : Nat → Int) (s : Nat → Bool)
    (h : ∀ t, f t ≠ 0 → s t = true) (t : Nat) : (if s t then f t else 0) = f t := by
  by_cases p : f t = 0
  · simp [p]
  · simp [h t p]

theorem clockTie (x y : Int) (h : x = y) : ¬ x > y := by omega

theorem clockMoment (a b c d : Int) : a + b + (c + d) = a + c + (b + d) := by omega

theorem clockConvolution (a b c d : Nat) :
    (a + b) * (c + d) = a*c + a*d + (b*c + b*d) := by
  rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]

theorem clockFounder (k n : Nat) : k^(n+1) = k^n * k := by rw [Nat.pow_succ]

theorem clockEndpoint (c t : Int) : c ≤ t ∧ t < c+62 ↔
    (0 ≤ t-c ∧ t-c < 5) ∨ (5 ≤ t-c ∧ t-c < 12) ∨
    (12 ≤ t-c ∧ t-c < 20) ∨ (20 ≤ t-c ∧ t-c < 42) ∨ (42 ≤ t-c ∧ t-c < 62) := by omega

theorem clockBlind (c t u : Int) (h : t ≤ c+4) (seen : u+4 < t) : u < c := by omega

theorem clockOnlyOne (c t u : Int) (h : t = c+5) (seen : u+4 < t) (changed : c ≤ u) :
    u = c := by omega

theorem clockOnset (a b t : Int) (h : 0 ≤ t+a) (g : t+b < 680) (k : a ≤ b) :
    0 ≤ t+b ∧ t+a < 680 := by omega

end TFCD

#print axioms TFCD.clockUpper
#print axioms TFCD.clockAny
#print axioms TFCD.clockExtreme
#print axioms TFCD.clockSaturated
#print axioms TFCD.clockTie
#print axioms TFCD.clockMoment
#print axioms TFCD.clockConvolution
#print axioms TFCD.clockFounder
#print axioms TFCD.clockEndpoint
#print axioms TFCD.clockBlind
#print axioms TFCD.clockOnlyOne
#print axioms TFCD.clockOnset
