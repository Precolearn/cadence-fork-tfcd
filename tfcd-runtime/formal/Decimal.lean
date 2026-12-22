import Std

namespace TFCD

-- Decimal input is an integer numerator and a strictly positive power of ten.
def roundUpEven (q r s : Nat) :=
  if 2*r > s ∨ (2*r = s ∧ q % 2 = 1) then q+1 else q

theorem nearChoice (q r s : Nat) :
    (roundUpEven q r s = q ∧ 2*r ≤ s) ∨
    (roundUpEven q r s = q+1 ∧ s ≤ 2*r) := by
  unfold roundUpEven
  split <;> omega

theorem nearestGrid (top s : Nat) (positive : 0 < s) :
    let rounded := roundUpEven (top/s) (top%s) s
    2*top ≤ 2*(rounded*s)+s ∧ 2*(rounded*s) ≤ 2*top+s := by
  dsimp only
  have rs := Nat.mod_lt top positive
  have eq := Nat.mod_add_div top s
  rw [Nat.mul_comm s (top/s)] at eq
  rcases nearChoice (top/s) (top%s) s with ⟨choice, _⟩ | ⟨choice, _⟩
  · rw [choice]
    omega
  · rw [choice, Nat.succ_mul (top / s) s]
    omega

theorem tiesEven (q r s : Nat) (half : 2*r = s) :
    roundUpEven q r s % 2 = 0 := by
  unfold roundUpEven
  split <;> omega

theorem decimalSafe (n s : Nat) (scale : s ≤ 100000000) (bound : n ≤ 156*s) :
    n*128 < 2^64 ∧ 2*s < 2^64 ∧ n*10+9 < 2^64 := by omega

theorem terminalBound (top s : Nat) (positive : 0 < s) (bound : top ≤ 19968*s) :
    roundUpEven (top/s) (top%s) s ≤ 19968 := by
  have qbound : top / s < 19969 := (Nat.div_lt_iff_lt_mul positive).2 (by omega)
  have rest := Nat.mod_add_div top s
  have possible : top / s = 19968 → top%s = 0 := by
    intro h
    rw [h,Nat.mul_comm s 19968] at rest
    omega
  unfold roundUpEven
  split <;> omega

-- The inequality certifies that crossing a half-step requires a nontrivial
-- perturbation. It assumes the stated error bound, not a floating-point model.
theorem keepSide (actual twice scale : Int) (below : twice < scale)
    (close : actual ≤ 2 * twice + 1) : actual < 2*scale := by omega

theorem upperSide (actual twice scale : Int) (above : scale < twice)
    (close : 2 * twice - 1 ≤ actual) : 2*scale < actual := by omega

theorem strictPrefix (n d : Nat) (le : n ≤ 156 * d) (next : d ≤ 10000000) (digit : d > 0) :
    n*10+9 < 2^64 ∧ d*10 ≤ 100000000 ∧ d*10 > 0 := by omega

end TFCD

#print axioms TFCD.nearChoice
#print axioms TFCD.nearestGrid
#print axioms TFCD.tiesEven
#print axioms TFCD.decimalSafe
#print axioms TFCD.terminalBound
#print axioms TFCD.keepSide
#print axioms TFCD.upperSide
#print axioms TFCD.strictPrefix
