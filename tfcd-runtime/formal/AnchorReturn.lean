import Std
namespace TFCD

-- Each flag clears the excursion. Over a single orientation, the level
-- is the cumulative loss difference minus its running minimum.
def arWalk (score : Int) : List Int → Int
  | [] => score
  | x::xs => arWalk (max 0 (score+x)) xs

def arPath (s low : Int) : List Int → Int
  | [] => s-low
  | x::xs => arPath (s+x) (min low (s+x)) xs

theorem arEquivalent (s low : Int) (xs : List Int) :
    arWalk (s-low) xs = arPath s low xs := by
  induction xs generalizing s low with
  | nil => rfl
  | cons x xs ih =>
    rw [arWalk, arPath]
    rw [show max 0 (s-low+x) = s+x - min low (s+x) by omega]
    exact ih _ _

theorem arPositive (a d : Int) : 0 ≤ max 0 (a+d) := by omega

theorem arNoJump (a d k : Int) (prior : a < k) (step : d ≤ 1)
    (pos : 0 < k) : max 0 (a+d) ≤ k := by omega

theorem arDelay (j t : Nat) (atTick : j+1 ≤ t) : j < t := by omega

theorem arToggle (a : Bool) : (!( !a )) = a := by cases a <;> decide

theorem arRefund (gain : Int) (canSpend : -1 < gain)
    (delta : Int) (valid : -1 ≤ delta) : -1 ≤ gain + delta := by omega

-- If the conditional error fraction is bad/total, multiplying on a
-- mistake by two and halving on a hit has conditional mean at most one.
theorem arFactor (bad total : Nat) (h : 3*bad ≤ total) :
    4*bad + (total-bad) ≤ 2*total := by omega

theorem arBudget : 20*620 < (2:Nat)^14 := by decide

theorem arFastNotCertified : (2:Nat)^8 < 20*620 := by decide

theorem arRepeat : arWalk 0 [1,1,-1,-1,-1,1,1] = 2 := by decide

end TFCD
#print axioms TFCD.arEquivalent
#print axioms TFCD.arPositive
#print axioms TFCD.arNoJump
#print axioms TFCD.arDelay
#print axioms TFCD.arToggle
#print axioms TFCD.arRefund
#print axioms TFCD.arFactor
#print axioms TFCD.arBudget
#print axioms TFCD.arFastNotCertified
#print axioms TFCD.arRepeat
