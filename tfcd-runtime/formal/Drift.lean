import Std

/- Rational Euclidean balls for the two reduced motor coordinates.
   Contraction and evaluation errors are inputs, not axioms or a verification
   of the floating point kernel. The deployment bound stays at 66/100. -/
namespace TFCD

abbrev Point := Rat × Rat
abbrev Map2 := Point → Point

def Close (x y : Point) (r : Rat) : Prop :=
  0 ≤ r ∧ (x.1-y.1)*(x.1-y.1) + (x.2-y.2)*(x.2-y.2) ≤ r*r

theorem sq (x : Rat) : 0 ≤ x*x := by
  rcases (Rat.le_total (a := 0) (b := x)) with h|h
  · exact Rat.mul_nonneg h h
  · have a : 0 ≤ -x := by grind
    have := Rat.mul_nonneg a a
    grind

theorem rootBound {x r : Rat} (hr : 0 ≤ r) (bound : x*x ≤ r*r) : x ≤ r := by
  apply Rat.not_lt.mp
  intro h
  have p : 0 < x := by grind
  have := Rat.mul_lt_mul_of_pos_left h p
  have := Rat.mul_le_mul_of_nonneg_right (Rat.le_of_lt h) hr
  grind

theorem dotBound (x y u v a b : Rat) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hx : x*x+y*y ≤ a*a) (hu : u*u+v*v ≤ b*b) : x*u+y*v ≤ a*b := by
  apply rootBound (Rat.mul_nonneg ha hb)
  have n : 0 ≤ u*u+v*v := by have := sq u; have := sq v; grind
  have l := Rat.mul_le_mul_of_nonneg_right hx n
  have m := Rat.mul_le_mul_of_nonneg_left hu (sq a)
  have d := sq (x*v-y*u)
  grind

theorem chain {x y z : Point} {a b : Rat}
    (f : Close x y a) (g : Close y z b) : Close x z (a+b) := by
  have d := dotBound (x.1-y.1) (x.2-y.2) (y.1-z.1) (y.2-z.2) a b f.1 g.1 f.2 g.2
  unfold Close at *
  grind

theorem weaken {x y : Point} {a b : Rat}
    (h : Close x y a) (hab : a ≤ b) : Close x y b := by
  have n := h.1
  have m : 0 ≤ b := by grind
  have := Rat.mul_le_mul_of_nonneg_left hab n
  have := Rat.mul_le_mul_of_nonneg_right hab m
  unfold Close at *
  grind

def Contracts (f : Map2) (c : Rat) : Prop :=
  0 ≤ c ∧ c ≤ 66/100 ∧ ∀ x y r, Close x y r → Close (f x) (f y) (c*r)

def Drifts (f : Nat → Map2) (d : Rat) : Prop :=
  ∀ t x, Close (f t x) (f (t+1) x) d

def lag (d : Rat) : Nat → Rat
  | 0 => 0
  | n+1 => lag d n + d

theorem stale {f : Nat → Map2} {d : Rat} (h : Drifts f d)
    (x : Point) (t n : Nat) : Close (f t x) (f (t+n) x) (lag d n) := by
  induction n with
  | zero => simp [Close, lag]; grind
  | succ n ih => exact chain ih (h (t+n) x)

def forward (c movement error : Rat) : Rat := (c * movement + error) / (1-c)

theorem forwardBound {e c movement error : Rat} (hc : c ≤ 66/100)
    (h : e ≤ c*(e+movement)+error) : e ≤ forward c movement error := by
  have pos : 0 < 1-c := by grind
  apply Rat.le_of_mul_le_mul_right _ pos
  unfold forward
  rw [Rat.div_mul_cancel (by grind)]
  grind

theorem oneStep {f : Nat → Map2} {c d e η : Rat} {x y z : Point}
    {t n : Nat} (hc : Contracts (f (t+n)) c) (hd : Drifts f d)
    (fixed : f (t+n) z = z) (current : Close x z e) (err : Close y (f t x) η) :
    Close y z (η + lag d n + c*e) := by
  have h := hc.2.2 x z e current
  rw [fixed] at h
  exact chain (chain err (stale hd x t n)) h

def bound (c budget init : Rat) : Nat → Rat
  | 0 => init
  | n+1 => c * bound c budget init n + budget

theorem tracking {f : Nat → Map2} {d c η shift budget init : Rat}
    (x z : Nat → Point) (issued age : Nat → Nat)
    (hc : ∀ i, Contracts (f i) c) (hd : Drifts f d)
    (fixed : ∀ i, f i (z i) = z i)
    (clock : ∀ i, issued i + age i = i)
    (cost : ∀ i, η + lag d (age i) + shift ≤ budget)
    (motion : ∀ i, Close (z i) (z (i+1)) shift)
    (err : ∀ i, Close (x (i+1)) (f (issued i) (x i)) η)
    (initial : Close (x 0) (z 0) init) (n : Nat) :
    Close (x n) (z n) (bound c budget init n) := by
  induction n with
  | zero => exact initial
  | succ i ih =>
    have fix : f (issued i + age i) (z i) = z i := by rw [clock i, fixed i]
    have step := oneStep (hc _) hd fix ih (err i)
    apply weaken (chain step (motion i))
    rw [bound]
    have := cost i
    grind

theorem geometric (c budget init : Rat) (hc : c ≤ 66/100) (n : Nat) :
    bound c budget init n = c^n * (init - budget/(1-c)) + budget/(1-c) := by
  have eq : budget/(1-c)*(1-c) = budget := Rat.div_mul_cancel (by grind)
  induction n with
  | zero => simp [bound]; grind
  | succ n ih =>
    rw [bound, ih, Rat.pow_succ]
    grind

def normSq (x y : Point) : Rat :=
  (x.1-y.1)*(x.1-y.1)+(x.2-y.2)*(x.2-y.2)

def SquaredContract (f : Map2) (c : Rat) : Prop :=
  0 ≤ c ∧ c ≤ 66/100 ∧ ∀ x y, normSq (f x) (f y) ≤ c*c*normSq x y

theorem fromSquared {f : Map2} {c : Rat} (h : SquaredContract f c) : Contracts f c := by
  refine ⟨h.1, h.2.1, ?_⟩
  intro x y r d
  refine ⟨Rat.mul_nonneg h.1 d.1, ?_⟩
  have u := h.2.2 x y
  have := Rat.mul_le_mul_of_nonneg_left d.2 (sq c)
  unfold normSq at u
  grind

theorem reverseTriangle {x y w : Point} {c : Rat} (hc : 0 ≤ c) (hs : c ≤ 66/100)
    (h : normSq w y ≤ c*c*normSq x y) :
    normSq x y * ((1-c)*(1-c)) ≤ normSq x w := by
  by_cases z : c = 0
  · subst c
    have a := sq (w.1-y.1)
    have b := sq (w.2-y.2)
    have e : w.1 = y.1 := by
      have := rootBound (x := w.1-y.1) (r := 0) (by decide) (by unfold normSq at h; grind)
      have := rootBound (x := y.1-w.1) (r := 0) (by decide) (by unfold normSq at h; grind)
      grind
    have f : w.2 = y.2 := by
      have := rootBound (x := w.2-y.2) (r := 0) (by decide) (by unfold normSq at h; grind)
      have := rootBound (x := y.2-w.2) (r := 0) (by decide) (by unfold normSq at h; grind)
      grind
    unfold normSq
    rw [e, f]
    grind
  have pos : 0 < c := by grind
  apply Rat.le_of_mul_le_mul_left _ pos
  have p : 0 ≤ 1-c := by grind
  have u := Rat.mul_le_mul_of_nonneg_left h p
  have a := sq (w.1-y.1-c*(x.1-y.1))
  have b := sq (w.2-y.2-c*(x.2-y.2))
  unfold normSq at *
  grind

theorem movingFixed {f g : Map2} {x y : Point} {c d : Rat}
    (hf : f x = x) (hg : g y = y) (hc : SquaredContract g c)
    (drift : Close (f x) (g x) d) : Close x y (d/(1-c)) := by
  have cap := hc.2.1
  have pos : 0 < 1-c := by grind
  have ident : d/(1-c)*(1-c)=d := Rat.div_mul_cancel (by grind)
  rw [hf] at drift
  have v := hc.2.2 x y
  rw [hg] at v
  have b := reverseTriangle hc.1 cap v
  constructor
  · apply Rat.le_of_mul_le_mul_right _ pos
    have := drift.1
    grind
  · apply Rat.le_of_mul_le_mul_right _ (Rat.mul_pos pos pos)
    have u : normSq x (g x) ≤ d*d := drift.2
    have t : d/(1-c)*(d/(1-c))*((1-c)*(1-c)) = d*d := by
      have e := congrArg (fun r : Rat => r*r) ident
      grind
    change normSq x y * _ ≤ _
    rw [t]
    exact Rat.le_trans b u

theorem ageTracking {f : Nat → Map2} {d c η budget init : Rat}
    (x z : Nat → Point) (issued age : Nat → Nat)
    (hc : ∀ i, SquaredContract (f i) c) (hd : Drifts f d)
    (fixed : ∀ i, f i (z i) = z i)
    (clock : ∀ i, issued i + age i = i)
    (cost : ∀ i, η + lag d (age i) + d/(1-c) ≤ budget)
    (err : ∀ i, Close (x (i+1)) (f (issued i) (x i)) η)
    (initial : Close (x 0) (z 0) init) (n : Nat) :
    Close (x n) (z n) (bound c budget init n) := by
  have motion : ∀ i, Close (z i) (z (i+1)) (d/(1-c)) :=
    fun i => movingFixed (fixed i) (fixed (i+1)) (hc (i+1)) (hd i (z i))
  exact tracking x z issued age (fun i => fromSquared (hc i)) hd fixed clock cost motion err initial n

#print axioms TFCD.ageTracking
#print axioms TFCD.movingFixed
#print axioms TFCD.fromSquared
#print axioms TFCD.tracking
#print axioms TFCD.geometric
#print axioms TFCD.forwardBound
end TFCD
