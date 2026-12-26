import Std
namespace TFCD

def orbitStep (v : List Nat) (n : Nat) : List Nat :=
  ((v ++ [0]).zipWith (· + ·) (0 :: v.map (n * ·)))

def orbitWays : List Nat :=
  [2,2,2,2,2,2,1,1,1].foldl orbitStep [1]

theorem orbitCount : 3^6 * 2^3 = 5832 := by decide
theorem orbitRadius : orbitWays = [1,15,99,377,912,1452,1520,1008,384,64] := by decide
theorem orbitAll : orbitWays.sum = 5832 ∧ 30*9*3*2*5832 = 9447840 := by decide
theorem orbitMass (keep shift : Nat) : keep + shift + shift = keep + 2*shift := by omega

def orbitContrast (p q : Int) : Int := 5832*p - q
theorem orbitZero (x : Int) : orbitContrast x (5832*x) = 0 := by simp [orbitContrast]
theorem orbitSum (x y a b : Int) :
    orbitContrast (x+y) (a+b) = orbitContrast x a + orbitContrast y b := by
  unfold orbitContrast
  omega
theorem orbitAnchor (x a : Int) : orbitContrast x a > 0 ↔ a < 5832*x := by
  unfold orbitContrast
  omega
theorem orbitPair (d e u : Int) : d + e - 2*u = (d-u)+(e-u) := by omega
theorem orbitNoLift (d e u : Int) (h : d + e ≤ 0) (k : d+e > 2*u) : u < 0 := by omega
theorem orbitThree (a b c : Int) (h : a > 0 ∧ b > 0 ∧ c > 0) : a+b+c>0 := by omega
theorem orbitWin (w l t : Nat) (h : w+l+t=5832) (u : 0<t) : w+l < 5832 := by omega
theorem orbitFloor (a b : Int) (h : a ≥ -1) (u : b ≥ -1) : a+b ≥ -2 := by omega

end TFCD

#print axioms TFCD.orbitCount
#print axioms TFCD.orbitRadius
#print axioms TFCD.orbitAll
#print axioms TFCD.orbitMass
#print axioms TFCD.orbitZero
#print axioms TFCD.orbitSum
#print axioms TFCD.orbitAnchor
#print axioms TFCD.orbitPair
#print axioms TFCD.orbitNoLift
#print axioms TFCD.orbitThree
#print axioms TFCD.orbitWin
#print axioms TFCD.orbitFloor
