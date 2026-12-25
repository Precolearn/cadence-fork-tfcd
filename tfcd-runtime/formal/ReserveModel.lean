import Std

namespace TFCD

-- Zero allowance on a common line. Squaring is valid for these nonnegative terms.
def reserveSquare (n k : Nat) := k * (n + 1) ≤ n * n

theorem reserveGate (n k : Nat) (h : 0 < k) :
    reserveSquare n k ↔ k < n := by
  unfold reserveSquare
  rw [Nat.mul_add, Nat.mul_one]
  constructor
  · intro pay
    by_cases e : n ≤ k
    · have p := Nat.mul_le_mul_right n e
      omega
    · omega
  · intro enough
    have p := Nat.mul_le_mul_right n (show k + 1 ≤ n by omega)
    rw [Nat.add_mul, Nat.one_mul] at p
    omega

theorem reserveLine (n : Nat) :
    reserveSquare n 16 ↔ 17 ≤ n := by
  exact reserveGate n 16 (by decide)

theorem reserveSeparate (n : Nat) :
    reserveSquare n 144 ↔ 145 ≤ n := by
  exact reserveGate n 144 (by decide)

-- In quarter points the unobserved independent coordinate may have value zero.
def reserveNext (n : Nat) (choose : Bool) (unknown : Nat) :=
  n + if choose then unknown else 1

theorem reserveUnseen (n : Nat) (f : Nat → Bool) :
    (∀ y : Nat, y = 0 ∨ y = 2 → n + 1 ≤ reserveNext n (f n) y) ↔ f n = false := by
  unfold reserveNext
  constructor
  · intro safe
    have poor := safe 0 (Or.inl rfl)
    cases e : f n <;> simp [e] at *
  · intro stays y _
    simp [stays]

-- At most 199 past C failures, after 60 C wins and 20 H failures.
-- Squared C estimate strictly exceeds the full zero-allowance joint radius squared.
theorem reserveStale (q : Nat) (top : q ≤ 260) :
    q * (q + 21) < 21 * (60 * 60) := by
  have b := Nat.mul_le_mul top (Nat.add_le_add_right top 21)
  omega

theorem reserveStrict (n : Int) :
    40 - n < 0 ↔ 41 ≤ n := by omega

theorem reserveFive (n : Int) :
    800 - 19*n < 0 ↔ 43 ≤ n := by omega

def reserveInfer (action ok : Bool) : Bool :=
  if ok then action else !action

theorem reserveInferCorrect (a truth : Bool) :
    reserveInfer a (a == truth) = truth := by
  cases a <;> cases truth <;> decide

theorem reserveOneStep (a before now : Bool) :
    reserveInfer a (a == before) ≠ now ↔ before ≠ now := by
  rw [reserveInferCorrect]

theorem reserveOneFault (a before now : Bool) :
    reserveInfer a (!(a == before)) ≠ now ↔ before = now := by
  cases a <;> cases before <;> cases now <;> decide

end TFCD
#print axioms TFCD.reserveGate
#print axioms TFCD.reserveLine
#print axioms TFCD.reserveSeparate
#print axioms TFCD.reserveUnseen
#print axioms TFCD.reserveStale
#print axioms TFCD.reserveStrict
#print axioms TFCD.reserveFive
#print axioms TFCD.reserveInferCorrect
#print axioms TFCD.reserveOneStep
#print axioms TFCD.reserveOneFault
