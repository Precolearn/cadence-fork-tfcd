import Std

namespace TFCD

-- Each pair holds the best attainable lower endpoint with the shown bit, then with its flip.
def rangeSum : List (Int × Int) → Int
  | [] => 0
  | (a, _) :: rest => a + rangeSum rest

def rangeDrop : List (Int × Int) → Int
  | [] => 0
  | (a, b) :: rest => max (a - b) (rangeDrop rest)

def rangeFloor (xs : List (Int × Int)) : Int := rangeSum xs - rangeDrop xs

inductive RangeChoice : List (Int × Int) → Int → Prop
  | empty : RangeChoice [] 0
  | keep {xs : List (Int × Int)} {v : Int} (a b : Int) (prev : RangeChoice xs v) :
    RangeChoice ((a,b) :: xs) (a+v)
  | swap (a b : Int) (xs : List (Int × Int)) :
    RangeChoice ((a,b) :: xs) (b+rangeSum xs)

theorem rangeStep (a b : Int) (xs : List (Int × Int)) :
    rangeFloor ((a,b)::xs) = min (a + rangeFloor xs) (b + rangeSum xs) := by
  simp only [rangeFloor, rangeSum, rangeDrop]
  omega

theorem rangeBound {v : Int} {xs : List (Int × Int)} (ok : RangeChoice xs v) :
    rangeFloor xs ≤ v := by
  induction ok with
  | empty => decide
  | keep a b _ ih => rw [rangeStep]; omega
  | swap a b xs => rw [rangeStep]; omega

theorem rangeWitness (xs : List (Int × Int)) : RangeChoice xs (rangeFloor xs) := by
  induction xs with
  | nil => exact RangeChoice.empty
  | cons head xs ih =>
    obtain ⟨a,b⟩ := head
    rw [rangeStep]
    by_cases better : a + rangeFloor xs ≤ b + rangeSum xs
    · rw [show min (a + rangeFloor xs) (b + rangeSum xs) = a + rangeFloor xs by omega]
      exact RangeChoice.keep a b ih
    · rw [show min (a + rangeFloor xs) (b + rangeSum xs) = b + rangeSum xs by omega]
      exact RangeChoice.swap a b xs

theorem rangeSame (xs : List (Int × Int)) : RangeChoice xs (rangeSum xs) := by
  induction xs with
  | nil => exact RangeChoice.empty
  | cons head xs ih => rcases head with ⟨a,b⟩; exact RangeChoice.keep a b ih

theorem rangeUpper {xs : List (Int × Int)} {v : Int} (neg : RangeChoice xs (-v)) :
    v ≤ -rangeFloor xs := by
  have := rangeBound neg
  omega

-- With no required success, "C failed" is consistent with every observed H outcome.
theorem rangeCold (xs : List (Int × Int)) (never : ∀ p ∈ xs, p.1 ≤ 0) :
    rangeFloor xs ≤ 0 := by
  have total : rangeSum xs ≤ 0 := by
    induction xs with
    | nil => decide
    | cons p tail ih =>
      rcases p with ⟨a,b⟩
      have first : a ≤ 0 := never (a,b) (by simp)
      have rest := ih (fun v h => never v (List.mem_cons_of_mem _ h))
      rw [rangeSum]
      omega
  have := rangeBound (rangeSame xs)
  omega

theorem rangeStart (w l : Nat) :
    (0 < (w : Int) - l - 2) ↔ l + 3 ≤ w := by omega

theorem rangeSelfLoss :
    rangeFloor [(1,-1),(1,-1),(1,-1)] = 1 ∧
    rangeFloor [(1,-1),(1,-1),(0,-1)] = 0 := by decide

theorem rangeIdentity (paid current independent : Int) :
    paid - independent = (paid - current) + (current - independent) := by omega

theorem rangeOtherWins (paid : Bool) :
    (if paid then (1 : Int) else 0) - 1 ≤ 0 := by cases paid <;> decide

end TFCD

#print axioms TFCD.rangeStep
#print axioms TFCD.rangeBound
#print axioms TFCD.rangeWitness
#print axioms TFCD.rangeSame
#print axioms TFCD.rangeUpper
#print axioms TFCD.rangeCold
#print axioms TFCD.rangeStart
#print axioms TFCD.rangeSelfLoss
#print axioms TFCD.rangeIdentity
#print axioms TFCD.rangeOtherWins
