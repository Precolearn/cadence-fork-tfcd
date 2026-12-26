import Std
namespace TFCD

def esDiff (first : Int) : List Int → Int
  | [] => 0
  | a :: xs => (a - first) + esDiff a xs

def esEnd (first : Int) : List Int → Int
  | [] => first
  | a :: xs => esEnd a xs

def esEffect (j t changed : Nat) (up down net : Int) : Prop :=
  j < 679 ∧ (changed = 0 ∨ (j < t ∧ t < 680)) ∧
  0 ≤ up ∧ 0 ≤ down ∧ up + down ≤ (changed : Int) ∧
  changed + j < 680 ∧ net = up - down

instance (j t c : Nat) (u d n : Int) : Decidable (esEffect j t c u d n) := by
  unfold esEffect
  infer_instance

theorem esTelescopes (a : Int) (xs : List Int) :
    esDiff a xs = esEnd a xs - a := by
  induction xs generalizing a with
  | nil => simp [esDiff, esEnd]
  | cons x xs ih => rw [esDiff, esEnd, ih]; omega

theorem esReverse (a b : Int) (xs ys : List Int)
    (l : esEnd a xs = b) (r : esEnd b ys = a) :
    esDiff a xs + esDiff b ys = 0 := by
  rw [esTelescopes, esTelescopes, l, r]
  omega

theorem esNoChange (a : Int) (xs : List Int) : esDiff a (a :: xs) = esDiff a xs := by
  simp [esDiff]

theorem esJoin (a : Int) (xs ys : List Int) :
    esDiff a (xs ++ ys) = esDiff a xs + esDiff (esEnd a xs) ys := by
  induction xs generalizing a with
  | nil => simp [esEnd, esDiff]
  | cons x xs ih => simp only [List.cons_append, esEnd, esDiff, ih]; omega

theorem esDeterministic {S D : Type} (step : S → Bool → S) (tail : S → D)
    (s : S) (p q : Bool) (h : p = q) : tail (step s p) = tail (step s q) := by rw [h]

theorem esCausality (a b : Nat → Bool) (j t : Nat)
    (same : ∀ k, k ≤ j → a k = b k) (diff : a t ≠ b t) : j < t := by
  by_cases h : j < t
  · exact h
  · exact False.elim (diff (same t (by omega)))

theorem esLimit (j t c : Nat) (u d g : Int) (p : esEffect j t c u d g) :
    -(c : Int) ≤ g ∧ g ≤ c := by unfold esEffect at p; omega

theorem esIdentity (j t : Nat) (u d g : Int) (p : esEffect j t 0 u d g) :
    u = 0 ∧ d = 0 ∧ g = 0 := by unfold esEffect at p; omega

theorem esLate (j t c : Nat) (u d g : Int) (p : esEffect j t c u d g)
    (z : c ≠ 0) : j < t ∧ c ≤ 679 - j := by unfold esEffect at p; omega

theorem esOpposite (u d : Int) : (u - d) + (d - u) = 0 := by omega

theorem esObserved : esDiff (-118) [35] = 153 ∧
    esDiff 35 [-112, -77, -118, -118] = -153 := by decide

end TFCD
#print axioms TFCD.esTelescopes
#print axioms TFCD.esReverse
#print axioms TFCD.esNoChange
#print axioms TFCD.esJoin
#print axioms TFCD.esDeterministic
#print axioms TFCD.esCausality
#print axioms TFCD.esLimit
#print axioms TFCD.esIdentity
#print axioms TFCD.esLate
#print axioms TFCD.esOpposite
#print axioms TFCD.esObserved
