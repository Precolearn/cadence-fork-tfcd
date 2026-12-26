import Std
namespace TFCD

def tableA (t : Nat) : Prop := t / 2 % 2 = 1

def tableAdmissible (normal contested : Nat) (fixed reversal : Int) :=
  normal ≥ 680 ∧ contested ≥ normal ∧ fixed ≥ 0 ∧ reversal ≥ 0

theorem tableEvenPair (t : Nat) : tableA t ↔ t%4 ≥ 2 := by
  unfold tableA
  omega

theorem tableHit (t : Nat) (h : tableA t) : t%4 = 2 ∨ t%4 = 3 := by
  unfold tableA at h
  omega

theorem tableOther (t : Nat) (h : ¬ tableA t) : t%4 ≤ 1 := by
  unfold tableA at h
  omega

theorem tableVeto (t n c : Nat) (f r : Int) (u : tableA t → c < n)
    (v : ¬ tableA t → r ≤ -760) : ¬ tableAdmissible n c f r := by
  unfold tableAdmissible
  by_cases k : tableA t
  · have := u k
    omega
  · have := v k
    omega

theorem tableFinite (n c : Nat) (f r : Int)
    (h : n < 680 ∨ c < n ∨ f < 0 ∨ r < 0) : ¬ tableAdmissible n c f r := by
  unfold tableAdmissible
  omega

theorem tableRejectAll (a b : Nat → Nat) (f r : Nat → Int)
    (onSide : ∀ t, t < 256 → tableA t → b t < a t)
    (offSide : ∀ t, t < 256 → ¬ tableA t → r t ≤ -760) :
    ¬ ∃ t, t < 256 ∧ tableAdmissible (a t) (b t) (f t) (r t) := by
  rintro ⟨t,h,q⟩
  exact tableVeto t _ _ _ _ (onSide t h) (offSide t h) q

theorem tableProjection (f g : Nat → Bool) (k : Nat) (seen : Nat → Prop)
    (p : seen k) (q : ∀ i, seen i → f i = g i) : f k = g k := q k p

def tableStep (act : Nat → Bool → Nat) (read : Nat → Nat)
    (f : Nat → Bool) (s : Nat) : Nat := act s (f (read s))

theorem tableLock (act : Nat → Bool → Nat) (read : Nat → Nat) (f g : Nat → Bool)
    (x y : Nat) (p : x = y) (q : f (read x) = g (read x)) :
    tableStep act read f x = tableStep act read g y := by
  subst y
  unfold tableStep
  rw [q]

theorem tablePath (x y : Nat → Nat) (act : Nat → Bool → Nat) (read : Nat → Nat)
    (f g : Nat → Bool) (z : x 0 = y 0)
    (u : ∀ t, x (t+1) = tableStep act read f (x t))
    (v : ∀ t, y (t+1) = tableStep act read g (y t))
    (n : Nat) (agree : ∀ i, i < n → f (read (x i)) = g (read (x i))) : x n = y n := by
  induction n with
  | zero => exact z
  | succ n ih =>
    rw [u,v]
    exact tableLock act read f g (x n) (y n) (ih (fun i hi => agree i (by omega))) (agree n (by omega))

theorem tableOne (a b : Nat) (h : a = 680) (q : b + 1 = a) : b = 679 := by omega

theorem tableNoPooling (x y : Int) (h : y < 0) (k : x+y ≥ 0) :
    x > 0 ∧ ¬ (x ≥ 0 ∧ y ≥ 0) := by omega

theorem tableUnder (x : Int) (h : x ≤ -760) : x < 0 := by omega

end TFCD

#print axioms TFCD.tableEvenPair
#print axioms TFCD.tableHit
#print axioms TFCD.tableOther
#print axioms TFCD.tableVeto
#print axioms TFCD.tableFinite
#print axioms TFCD.tableRejectAll
#print axioms TFCD.tableProjection
#print axioms TFCD.tableLock
#print axioms TFCD.tablePath
#print axioms TFCD.tableOne
#print axioms TFCD.tableNoPooling
#print axioms TFCD.tableUnder
