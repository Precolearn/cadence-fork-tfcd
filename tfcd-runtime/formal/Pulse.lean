import Std

namespace TFCD

private theorem squareNat (x : Int) : 0 ≤ x*x := by
  rcases Int.le_total 0 x with pos | neg
  · exact Int.mul_nonneg pos pos
  · have h : 0 ≤ -x := by omega
    have := Int.mul_nonneg h h
    grind

theorem pulseCoordinate (a b x : Int) :
    (a-b)*(a-b) ≤ 2*((x-a)*(x-a)+(x-b)*(x-b)) := by
  have := squareNat (2*x-a-b)
  grind

variable {ι : Type}

def distanceSq (a b : ι → Int) : List ι → Int
  | [] => 0
  | i :: tail => (a i-b i)*(a i-b i)+distanceSq a b tail

theorem pulseDistance (a b x : ι → Int) (coords : List ι) :
    distanceSq a b coords ≤ 2*(distanceSq x a coords+distanceSq x b coords) := by
  induction coords with
  | nil => simp [distanceSq]
  | cons i tail ih =>
    simp only [distanceSq]
    have := pulseCoordinate (a i) (b i) (x i)
    omega

/-- a witnesses the hinted class. b can be any other class prototype. -/
theorem pulseSkip (a b x : ι → Int) (coords : List ι) (best sep : Int)
    (lower : sep ≤ distanceSq a b coords)
    (witness : best ≤ distanceSq x a coords) (h : 0 ≤ best)
    (near : distanceSq x a coords ≤ 294912)
    (gap : 6*distanceSq x a coords < sep) :
    best ≤ 294912 ∧ best < distanceSq x b coords ∧ 5*best ≤ 3*distanceSq x b coords := by
  have := pulseDistance a b x coords
  omega

theorem pulseRange {d : Int} (lo : 0 ≤ d) (hi : d ≤ 36*2560*2560) :
    0 ≤ 6*d ∧ 6*d < 2147483647 := by omega

#print axioms TFCD.pulseCoordinate
#print axioms TFCD.pulseDistance
#print axioms TFCD.pulseSkip
#print axioms TFCD.pulseRange
end TFCD
