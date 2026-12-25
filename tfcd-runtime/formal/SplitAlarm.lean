import Std

namespace TFCD

-- Clear a common denominator on a finite binary tree.
-- Parameters: boundary, null mass, full alternative mass, first-alarm mass.
-- A trigger terminates its branch. Future starts may be dropped at a test
-- but their mass remains in the full mixture passed down the tree.
inductive AlarmTree (a : Nat) : Nat → Nat → Nat → Prop where
  | quiet (p q : Nat) : AlarmTree a p q 0
  | hit {p q best active : Nat}
      (fit : p ≤ best) (test : a * best ≤ active) (kept : active ≤ q) :
      AlarmTree a p q p
  | fork {p q p₀ p₁ q₀ q₁ h₀ h₁ : Nat}
      (balance : p₀ + p₁ = p) (budget : q₀ + q₁ ≤ q)
      (left : AlarmTree a p₀ q₀ h₀) (right : AlarmTree a p₁ q₁ h₁) :
      AlarmTree a p q (h₀ + h₁)

theorem saStopped {a p q h : Nat} (t : AlarmTree a p q h) :
    a * h ≤ q ∧ h ≤ p := by
  induction t with
  | quiet => simp
  | hit fit test kept =>
    exact ⟨Nat.le_trans (Nat.mul_le_mul_left _ fit) (Nat.le_trans test kept), Nat.le_refl _⟩
  | fork balance budget _ _ ih₀ ih₁ =>
    rw [Nat.mul_add]
    omega

theorem saLimited {p q h : Nat} (t : AlarmTree 2360 p q h) (mass : q ≤ 118 * p) :
    20 * h ≤ p := by
  have b := saStopped t
  omega

theorem saMedium {p q h : Nat} (t : AlarmTree 500 p q h) (mass : q ≤ 118 * p) :
    250 * h ≤ 59 * p := by
  have b := saStopped t
  omega

theorem saLoose : AlarmTree 20 1 118 1 :=
  AlarmTree.hit (best := 1) (active := 20) (by decide) (by decide) (by decide)

-- Given n in one group with k positives, predictive numerators for 0
-- and 1 sum to the denominator. A flipped suffix interchanges them.
theorem saBudget (n k : Nat) (ok : k ≤ n) :
    (n - k + 1) + (k + 1) = n + 2 ∧ (k + 1) + (n - k + 1) = n + 2 := by omega

def saCount (n k before yes : Int) : Int := n - k + 2 * yes - before

theorem saInside (n k b y : Int) (left : 0 ≤ y ∧ y ≤ b)
    (right : 0 ≤ k - y ∧ k - y ≤ n - b) :
    0 ≤ saCount n k b y ∧ saCount n k b y ≤ n := by
  unfold saCount
  omega

theorem saBefore (n k b y d : Int) :
    saCount n (k+d) b (y+d) = saCount n k b y + d := by
  unfold saCount
  omega

theorem saAfter (n k b y d : Int) :
    saCount n (k+d) b y = saCount n k b y - d := by
  unfold saCount
  omega

theorem saOpposite (n k b y : Int) :
    saCount n (n-k) b (b-y) = n - saCount n k b y := by
  unfold saCount
  omega

theorem saStarts (s n : Nat) (active : 1 ≤ s ∧ s < n) (prior : n < 120) :
    s ≤ 118 := by omega

theorem saDelay (s n : Nat) (change : s ≤ 77) (timely : n ≤ s + 42) :
    n < 120 := by omega

end TFCD
#print axioms TFCD.saStopped
#print axioms TFCD.saLimited
#print axioms TFCD.saMedium
#print axioms TFCD.saLoose
#print axioms TFCD.saBudget
#print axioms TFCD.saInside
#print axioms TFCD.saBefore
#print axioms TFCD.saAfter
#print axioms TFCD.saOpposite
#print axioms TFCD.saStarts
#print axioms TFCD.saDelay
