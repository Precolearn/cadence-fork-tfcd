import Std

namespace TFCD

-- With u outstanding loans, counting each as a loss is exact in the worst case.
def frCredit (b w l u : Int) := b+w-l-u

theorem frTrue (b w l u k : Int) (hk : 0 ≤ k) (safe : 0 ≤ frCredit b w l u) :
    -b ≤ w-l-u+2*k := by unfold frCredit at safe; omega

theorem frSpend (b w l u : Int) :
    0 ≤ frCredit b w l (u+1) ↔ 1 ≤ frCredit b w l u := by unfold frCredit; omega

theorem frWin (b w l u : Int) :
    frCredit b (w+1) l u = frCredit b w l (u+1) + 2 := by unfold frCredit; omega

theorem frLoss (b w l u : Int) :
    frCredit b w (l+1) u = frCredit b w l (u+1) := by unfold frCredit; omega

theorem frZero (w l u : Int) (h : frCredit 1 w l u = 0) :
    w-l-(u+1) = -2 := by unfold frCredit at h; omega

-- First shot. k is the count of correct first attempts, n of attempts.
theorem frIdentity (h n k w l : Int) :
    h+k+w-l-(n-k) = h+(2*k-n)+w-l := by omega

theorem frHold (w l u : Int)
    (ok : 0 ≤ frCredit 0 (w+1) l u) (hu : 0 ≤ u) :
    0 ≤ 1+w-l := by unfold frCredit at *; omega

theorem frStop : frCredit 1 0 1 0 = 0 ∧ frCredit 1 0 0 1 = 0 := by decide

theorem frExtra (w l u : Int) : frCredit 1 w l u = frCredit 0 w l u + 1 := by
  unfold frCredit
  omega

theorem frFee (fixes asked lost : Nat) (cap : asked ≤ 3)
    (cost : 0 < fixes → fixes+1 ≤ asked) (valid : fixes ≤ lost) :
    fixes ≤ min 2 lost := by omega

theorem frMatched (h n k w l : Int) :
    (h+2*k-n+w-l) - (h+2*k-n) = w-l := by omega

theorem frShortest (a b : Int) (ha : a ≥ 0) (hb : b ≥ a + 5) : b ≥ 5 := by omega

end TFCD
#print axioms TFCD.frTrue
#print axioms TFCD.frSpend
#print axioms TFCD.frWin
#print axioms TFCD.frLoss
#print axioms TFCD.frZero
#print axioms TFCD.frIdentity
#print axioms TFCD.frHold
#print axioms TFCD.frStop
#print axioms TFCD.frExtra
#print axioms TFCD.frFee
#print axioms TFCD.frMatched
#print axioms TFCD.frShortest
