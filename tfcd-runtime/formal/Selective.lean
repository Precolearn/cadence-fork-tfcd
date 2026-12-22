import Std

namespace TFCD

def wrongBit (estimate actual : Bool) : Nat := if estimate = actual then 0 else 1

variable {State Visible : Type}

-- The learner can be adaptive. Its state and the delivered data determine
-- the next state and guess. Only the scorer sees the missing bit.
def selectiveErrors (step : State → Visible → State × Bool) (s : State) :
    List (Visible × Bool) → Nat
  | [] => 0
  | (seen,hidden) :: tail =>
      wrongBit (step s seen).2 hidden + selectiveErrors step (step s seen).1 tail

theorem selectiveUnseen (step : State → Visible → State × Bool) (s : State)
    (tape : List (Visible × Bool)) :
    selectiveErrors step s tape +
      selectiveErrors step s (tape.map fun x => (x.1,!x.2)) = tape.length := by
  induction tape generalizing s with
  | nil => rfl
  | cons head tail ih =>
    obtain ⟨a,h⟩ := head
    have t := ih (step s a).1
    have pair : wrongBit (step s a).2 h + wrongBit (step s a).2 (!h) = 1 := by
      cases (step s a).2 <;> cases h <;> decide
    simp only [selectiveErrors, List.map_cons, List.length_cons]
    omega

theorem selectiveParity (a b : Bool) :
    Bool.xor (Bool.xor a b) (Bool.xor a b) = false ∧
      Bool.xor (Bool.xor a b) (!(Bool.xor a b)) = true := by
  cases a <;> cases b <;> decide

-- In one completed allocation block each of the three sites is skipped once.
theorem selectiveBudget (a b c i : Fin 3) (ab : a ≠ b) (bc : b ≠ c) (ac : a ≠ c) :
    (if a = i then 1 else 0) + (if b = i then 1 else 0) +
      (if c = i then 1 else 0) = (1:Nat) := by
  split <;> split <;> split <;> omega

theorem selectiveChange (before after : Fin 3 → Bool) (p : Fin 3)
    (x y : Bool) (one : before p = x) (two : after p = y) (difference : x ≠ y) :
    before ≠ after := by
  intro same
  exact difference (one.symm.trans ((congrFun same p).trans two))

end TFCD

#print axioms TFCD.selectiveUnseen
#print axioms TFCD.selectiveParity
#print axioms TFCD.selectiveBudget
#print axioms TFCD.selectiveChange
