import Std

namespace TFCD

-- Signed H-minus-CH loss numerator n, positive denominator d.
def weightPick (n : Int) : Bool := decide (0 < n)

theorem weightTie : weightPick 0 = false := by decide

theorem weightScale (n a : Int) (positive : 0 < a) :
    weightPick (a*n) = weightPick n := by
  unfold weightPick
  by_cases p : 0 < n
  · simp [p, Int.mul_pos positive p]
  · have q := Int.mul_nonpos_of_nonneg_of_nonpos (Int.le_of_lt positive) (Int.not_lt.mp p)
    simp [p, Int.not_lt.mpr q]

theorem weightFirst (d : Int) (hd : 0 < d) :
    weightPick 0 = false ∧ weightPick (0+d) = true := by
  simp [weightPick, hd]

-- Discount an absolute margin of at most one by a proper positive fraction.
theorem weightShrink (n d a b : Int) (pos : 0 < n) (lim : n ≤ d)
    (ha : 0 < a) (hb : a < b) :
    0 < a*n ∧ a*n < b*d := by
  have h := Int.mul_le_mul_of_nonneg_left lim (Int.le_of_lt ha)
  have k := Int.mul_lt_mul_of_pos_right hb (show 0 < d by omega)
  exact ⟨Int.mul_pos ha pos, by omega⟩

-- After an opposite label the sign changes. The next magnitude is still in (0,1].
theorem weightDown (n d : Int) (hn : 0 < n) (small : n < d) :
    weightPick n = true ∧ weightPick (n-d) = false ∧ 0 < -(n-d) ∧ -(n-d) ≤ d := by
  simp [weightPick]
  omega

theorem weightUp (n d : Int) (hn : n < 0) (small : -d < n) :
    weightPick n = false ∧ weightPick (n+d) = true ∧ 0 < n+d ∧ n+d ≤ d := by
  simp [weightPick]
  omega

def weightNext (n d : Int) (truth : Bool) := if truth then n+d else n-d

-- If the current choice is wrong on a shrunken margin, it stays wrong
-- when the label changes and the next time gap is arbitrary.
theorem weightAlternate (n d a : Int) (y : Bool)
    (lo : -d < n) (hi : n < d) (ha : 0 < a) (wrong : weightPick n ≠ y) :
    weightPick (a * weightNext n d y) ≠ !y := by
  rw [weightScale _ _ ha]
  cases y <;> simp [weightPick, weightNext] at * <;> omega

-- n at index j is the shrunken signed score just before choice j.
theorem weightAllWrong (n d a b : Nat → Int) (y : Nat → Bool)
    (first : n 0 = 0) (positive : 0 < d 0) (start : y 0 = true)
    (flip : ∀ j, y (j+1) = !y j)
    (num : ∀ j, n (j+1) = a j * weightNext (n j) (d j) (y j))
    (den : ∀ j, d (j+1) = b j * d j)
    (squeeze : ∀ j, 0 < a j ∧ a j < b j) (j : Nat) :
    -d j < n j ∧ n j < d j ∧ weightPick (n j) ≠ y j := by
  induction j with
  | zero =>
    rw [first, start, weightTie]
    constructor
    · omega
    · exact ⟨positive, by decide⟩
  | succ j ih =>
    obtain ⟨lo, hi, bad⟩ := ih
    obtain ⟨pos, lt⟩ := squeeze j
    rw [num, den, flip]
    refine ⟨?_, ?_, weightAlternate _ _ _ _ lo hi pos bad⟩
    · have h := Int.mul_lt_mul_of_pos_right lt (show 0 < d j by omega)
      have k : -d j ≤ weightNext (n j) (d j) (y j) := by
        unfold weightPick at bad
        cases hy : y j <;> simp [hy, weightNext] at * <;> omega
      have p := Int.mul_le_mul_of_nonneg_left k (Int.le_of_lt pos)
      rw [Int.mul_neg] at p
      omega
    · have h := Int.mul_lt_mul_of_pos_right lt (show 0 < d j by omega)
      have k : weightNext (n j) (d j) (y j) ≤ d j := by
        unfold weightPick at bad
        cases hy : y j <;> simp [hy, weightNext] at * <;> omega
      have p := Int.mul_le_mul_of_nonneg_left k (Int.le_of_lt pos)
      omega

theorem weightReset (n : Int) (p : 0 < n) :
    weightPick n ≠ weightPick 0 := by simp [weightPick,p]

-- On 2*k alternations, the two constant choices each lose k.
theorem weightExcess (k : Nat) : 2*k - k = k := by omega

end TFCD
#print axioms TFCD.weightTie
#print axioms TFCD.weightScale
#print axioms TFCD.weightFirst
#print axioms TFCD.weightShrink
#print axioms TFCD.weightDown
#print axioms TFCD.weightUp
#print axioms TFCD.weightAlternate
#print axioms TFCD.weightReset
#print axioms TFCD.weightExcess
#print axioms TFCD.weightAllWrong
