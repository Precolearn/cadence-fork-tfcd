import Std

namespace TFCD

-- d double positives, s singles, u unknown or negative, k remaining bad receipts.
def personalBound (d s u k : Int) : Int :=
  d + s - u - 2 * min s k

-- x actual wins among the u and e false positives among the s.
def personalScore (d s u x e : Int) : Int :=
  d + s - u + 2 * x - 2 * e

theorem personalSound (d s u k x e : Int)
    (hx : 0 ≤ x) (he : e ≤ s) (hf : e ≤ k) :
    personalBound d s u k ≤ personalScore d s u x e := by
  unfold personalBound personalScore
  omega

theorem personalAttained (d s u k : Int) (hs : 0 ≤ s) (hk : 0 ≤ k) :
    ∃ e, 0 ≤ e ∧ e ≤ k ∧ e ≤ s ∧ personalBound d s u k = personalScore d s u 0 e := by
  refine ⟨min s k, ?_⟩
  unfold personalBound personalScore
  omega

theorem personalFree (d s u k : Int) :
    personalBound d s (u+1) k = personalBound d s u k - 1 := by
  unfold personalBound
  omega

theorem personalSingle (d s u k : Int)
    (hs : 0 ≤ s) (hk : 0 ≤ k) (one : k ≤ 1) :
    personalBound d (s+1) u k =
      personalBound d s u k + (if s = 0 ∧ k = 1 then -1 else 1) := by
  unfold personalBound
  split <;> omega

theorem personalLate (d s u k : Int) :
    personalBound d s u k ≤ personalBound d (s+1) (u-1) k := by
  unfold personalBound
  omega

theorem personalLatePair (d s u k : Int)
    (hs : 0 ≤ s) (hk : k ≤ 1) :
    personalBound d s u k + 1 ≤ personalBound d (s+2) (u-1) k := by
  unfold personalBound
  omega

theorem personalAgree (d s u k : Int) :
    personalBound (d+1) s u k = personalBound d s u k + 1 := by
  unfold personalBound
  omega

theorem personalExposed (d s u k : Int) (hs : 0 ≤ s) (hk : 0 ≤ k) :
    personalBound d s u k ≤ personalBound d s u 0 := by
  unfold personalBound
  omega

-- A global worst-case score and a local one may spend the same fault on different people.
theorem personalBoth (d s u k x e allowance : Int)
    (hx : 0 ≤ x) (he : e ≤ s) (hf : e ≤ k)
    (ok : -allowance ≤ personalBound d s u k) :
    -allowance ≤ personalScore d s u x e :=
  Int.le_trans ok (personalSound d s u k x e hx he hf)

theorem personalShared (a b : Int) (ha : 0 < a) (hb : 0 < b) :
    personalBound 0 a 0 1 + personalBound 0 b 0 1 =
    personalBound 0 (a+b) 0 1 - 2 := by
  unfold personalBound
  omega

end TFCD
#print axioms TFCD.personalSound
#print axioms TFCD.personalAttained
#print axioms TFCD.personalFree
#print axioms TFCD.personalSingle
#print axioms TFCD.personalLate
#print axioms TFCD.personalLatePair
#print axioms TFCD.personalAgree
#print axioms TFCD.personalExposed
#print axioms TFCD.personalBoth
#print axioms TFCD.personalShared
