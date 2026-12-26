import Std

namespace TFCD

-- Each row has a cheapest and a most expensive completion compatible
-- with the trusted observations. These may coincide.
def tcComplete : List (Nat × Nat) → List Bool → Nat
  | [], _ => 0
  | (a,_)::xs, [] => a + tcComplete xs []
  | (a,b)::xs, v::vs => (if v then b else a) + tcComplete xs vs

def tcMin : List (Nat × Nat) → Nat
  | [] => 0
  | (a,b)::xs => min a b + tcMin xs

def tcMax : List (Nat × Nat) → Nat
  | [] => 0
  | (a,b)::xs => max a b + tcMax xs

theorem tcRange (xs : List (Nat × Nat)) (bits : List Bool) :
    tcMin xs ≤ tcComplete xs bits ∧ tcComplete xs bits ≤ tcMax xs := by
  induction xs generalizing bits with
  | nil => simp [tcComplete,tcMin,tcMax]
  | cons q xs ih =>
    rcases q with ⟨a,b⟩
    cases bits with
    | nil =>
      have k := ih []
      simp only [tcComplete,tcMin,tcMax]
      omega
    | cons v vs =>
      have k := ih vs
      cases v <;> simp [tcComplete,tcMin,tcMax] <;> omega

theorem tcTight (xs : List (Nat × Nat)) :
    (∃ r, tcComplete xs r = tcMin xs) ∧ (∃ r, tcComplete xs r = tcMax xs) := by
  induction xs with
  | nil => exact ⟨⟨[],rfl⟩,⟨[],rfl⟩⟩
  | cons q xs ih =>
    rcases q with ⟨a,b⟩
    obtain ⟨⟨u,x⟩,⟨v,y⟩⟩ := ih
    refine ⟨⟨decide (b < a)::u, ?_⟩, ⟨decide (a < b)::v, ?_⟩⟩
    · simp [tcComplete,tcMin,x]
      split <;> omega
    · simp [tcComplete,tcMax,y]
      split <;> omega

theorem tcPermit (xs : List (Nat × Nat)) (k : Nat) :
    tcMax xs ≤ k ↔ ∀ r, tcComplete xs r ≤ k := by
  constructor
  · intro h r
    exact Nat.le_trans (tcRange xs r).2 h
  · intro h
    obtain ⟨r,eq⟩ := (tcTight xs).2
    exact eq ▸ h r

theorem tcReject (xs : List (Nat × Nat)) (k : Nat) :
    tcMin xs > k ↔ ∀ r, tcComplete xs r > k := by
  constructor
  · intro h r
    exact Nat.lt_of_lt_of_le h (tcRange xs r).1
  · intro h
    obtain ⟨r,eq⟩ := (tcTight xs).1
    exact eq ▸ h r

theorem tcTriple (splits reversed falseAll : Nat) (h : reversed ≤ splits) :
    splits + reversed + 3*falseAll ≤ 2 ↔
      falseAll = 0 ∧ (splits ≤ 1 ∨ (splits = 2 ∧ reversed = 0)) := by omega

theorem tcPair (conflicts sameBad singleBad : Nat) :
    conflicts + 2*sameBad + singleBad ≤ 1 ↔
    sameBad = 0 ∧ conflicts + singleBad ≤ 1 := by omega

theorem tcGap (falseAll : Nat) : 3*falseAll ≠ 1 ∧ 3*falseAll ≠ 2 := by omega

theorem tcDisagreement (minor : Nat) (h : minor ≤ 1) :
    1 + minor ≤ 2 ∧ 2 + minor ≤ 2 ↔ minor = 0 := by omega

theorem tcAudit (q m : Nat) :
    20*m ≥ 19*q ↔ m ≥ q - q/20 := by omega

theorem tcAudit99 (q m : Nat) :
    100*m ≥ 99*q ↔ m ≥ q - q/100 := by omega

theorem tcBalance (x y : Nat) (h : x + 1 < y) :
    x * y < (x+1)*(y-1) := by
  rw [Nat.add_mul,Nat.mul_sub]
  simp
  have z : x ≤ x*y := Nat.le_mul_of_pos_right x (by omega)
  omega

theorem tcExchange (missBoth first second hitBoth : Nat) :
    (missBoth+first)+(second+hitBoth) = (missBoth+second)+(first+hitBoth) := by omega

theorem tcDisclosure (seen actual : Nat) (legal : seen ≤ 1) (hidden : actual = 2) :
    seen+1 ≤ 2 ∧ actual+1 > 2 := by omega

end TFCD
#print axioms TFCD.tcRange
#print axioms TFCD.tcTight
#print axioms TFCD.tcPermit
#print axioms TFCD.tcReject
#print axioms TFCD.tcTriple
#print axioms TFCD.tcPair
#print axioms TFCD.tcGap
#print axioms TFCD.tcDisagreement
#print axioms TFCD.tcAudit
#print axioms TFCD.tcAudit99
#print axioms TFCD.tcBalance
#print axioms TFCD.tcExchange
#print axioms TFCD.tcDisclosure
