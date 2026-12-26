import Std

namespace TFCD

-- The latest possible single flip is at L. To imitate it with two flips,
-- the rival can align one coordinate at z and postpone the other by R.
def lpDistance (n L R z : Nat) := (z - L) + (n - (z + R))

theorem lpSplit (n L R z : Nat) (h : L ≤ z) :
    n - (L + R) ≤ lpDistance n L R z := by
  unfold lpDistance
  omega

theorem lpAligned (n L R : Nat) :
    lpDistance n L R L = n - (L + R) := by
  unfold lpDistance
  omega

theorem lpEvery (n L R : Nat) :
    (∀ z : Nat, L ≤ z → 3 ≤ lpDistance n L R z) ↔ L + R + 3 ≤ n := by
  constructor
  · intro h
    have v := h L (by omega)
    rw [lpAligned] at v
    omega
  · intro h z le
    have v := lpSplit n L R z le
    omega

theorem lpEarlier (n L R z : Nat) (h : z ≤ L) :
    n - (L + R) ≤ n - (z + R) := by omega

theorem lpErrorBudget (d : Nat) :
    (∃ a b : Nat, a ≤ 1 ∧ b ≤ 1 ∧ a+b = d) ↔ d ≤ 2 := by
  constructor
  · rintro ⟨a, b, ha, hb, eq⟩
    omega
  · intro h
    exact ⟨min d 1, d-1, by omega, by omega, by omega⟩

theorem lpDue (n L R : Nat) :
    n-L-R ≥ 3 ↔ L+R+6 ≤ n+3 := by omega

theorem lpSame (L : Nat) :
    5-L ≥ 3 ↔ L ≤ 2 := by omega

theorem lpApart (L : Nat) :
    5-L-L ≥ 3 ↔ L ≤ 1 := by omega

theorem lpJoint (L R : Nat) :
    L+6 ≤ L+R+6 ∧ L+R+6-(L+6) = R := by omega

theorem lpCost (R : Nat) : (87+(R+3))*2+6 = 186+2*R := by omega

theorem lpSpacing (q : Nat) :
    (1+4*(q-1) ≤ 91) ↔ q ≤ 23 := by omega

theorem lpOverlap (a b x : Nat) (cap : a+b ≤ 91+x) (ha : 68 ≤ a) (hb : 68 ≤ b) :
    45 ≤ x := by omega

theorem lpReady (L j : Nat) (h : 1 ≤ L) (due : j+4 ≤ 4) : j < L := by omega

def lpHit (x bit : Nat) := if x = 3 ∨ x = bit then 1 else 0
def lpCross (u v w y bit : Nat) :=
  lpHit u bit + lpHit v bit + lpHit w bit ≥ 3 ∧
  lpHit u bit + lpHit v bit + lpHit y (3-bit) ≥ 3 ∧
  lpHit u bit + lpHit w (3-bit) + lpHit y (3-bit) ≥ 3 ∧
  lpHit v (3-bit) + lpHit w (3-bit) + lpHit y (3-bit) ≥ 3
instance (a b c d e : Nat) : Decidable (lpCross a b c d e) := by unfold lpCross; infer_instance

end TFCD
#print axioms TFCD.lpSplit
#print axioms TFCD.lpAligned
#print axioms TFCD.lpEvery
#print axioms TFCD.lpEarlier
#print axioms TFCD.lpErrorBudget
#print axioms TFCD.lpDue
#print axioms TFCD.lpSame
#print axioms TFCD.lpApart
#print axioms TFCD.lpJoint
#print axioms TFCD.lpCost
#print axioms TFCD.lpSpacing
#print axioms TFCD.lpOverlap
#print axioms TFCD.lpReady
