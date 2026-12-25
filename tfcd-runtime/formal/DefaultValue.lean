import Std

namespace TFCD

-- H and C count successful receipts already delivered, k counts all loans.
def dvChosen (h c k : Int) : Int :=
  10*h + 200*c - 190*k - (if 0 < c then 200 else if 0 < h then 10 else 0)

def dvOpposite (h c k : Int) : Int :=
  10*h + 390*c - 190*k - (if 0 < c then 390 else if 0 < h then 10 else 0)

theorem dvConstant (n : Int) : 7*n ≥ 133 ↔ 19 ≤ n := by omega

theorem dvFirst (h : Int) : 190 ≤ dvChosen h 0 0 ↔ 20 ≤ h := by
  unfold dvChosen
  omega

theorem dvWaiting (h c k : Int) :
    dvChosen h c (k+1) = dvChosen h c k - 190 := by
  unfold dvChosen
  omega

theorem dvReturn (h c k : Int) (nonneg : 0 ≤ c) :
    dvChosen h c k ≤ dvChosen h (c+1) k := by
  unfold dvChosen
  omega

theorem dvLocal (h c k : Int) (nonneg : 0 ≤ h) :
    dvChosen h c k ≤ dvChosen (h+1) c k := by
  unfold dvChosen
  omega

-- Losing a reported success costs 10 or 200. Missing reports can all be zero.
theorem dvLower (h c k dh dc : Int)
    (hbound : 0 ≤ dh ∧ dh ≤ h) (cbound : 0 ≤ dc ∧ dc ≤ c) (fault : dh+dc ≤ 1) :
    dvChosen h c k ≤ 10*(h-dh) + 200*(c-dc) - 190*k := by
  unfold dvChosen
  omega

theorem dvSharp (h c k : Int) (nh : 0 ≤ h) (nc : 0 ≤ c) :
    ∃ dh dc : Int, 0 ≤ dh ∧ dh ≤ h ∧ 0 ≤ dc ∧ dc ≤ c ∧ dh+dc ≤ 1 ∧
      dvChosen h c k = 10*(h-dh) + 200*(c-dc) - 190*k := by
  by_cases j : 0 < c
  · refine ⟨0,1,?_⟩
    unfold dvChosen
    omega
  by_cases l : 0 < h
  · refine ⟨1,0,?_⟩
    unfold dvChosen
    omega
  refine ⟨0,0,?_⟩
  unfold dvChosen
  omega

theorem dvPartial (h c k b : Int) (possible : b ≤ k) :
    10*h + 200*c - 190*k ≤ 200*(h+c) - 190*(h+b) := by omega

theorem dvDifference (h c k : Int) :
    dvOpposite h c k - dvChosen h c k = 190*(if 0 < c then c-1 else c) := by
  unfold dvOpposite dvChosen
  omega

theorem dvBinary (h b s : Int) (old : 0 ≤ h ∧ h ≤ 19)
    (hit : b = 0 ∨ b = 1) (now : s = 0 ∨ s = 1) :
    (20*(h+s) < 19*(h+b)) ↔ (h ≤ 18 ∧ b = 1 ∧ s = 0) := by omega

theorem dvDisagree : dvChosen 39 2 4 = -170 ∧ dvOpposite 39 2 4 = 20 := by decide +kernel

end TFCD
#print axioms TFCD.dvConstant
#print axioms TFCD.dvFirst
#print axioms TFCD.dvWaiting
#print axioms TFCD.dvReturn
#print axioms TFCD.dvLocal
#print axioms TFCD.dvLower
#print axioms TFCD.dvSharp
#print axioms TFCD.dvPartial
#print axioms TFCD.dvDifference
#print axioms TFCD.dvBinary
#print axioms TFCD.dvDisagree
