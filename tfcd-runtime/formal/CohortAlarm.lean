import Std
namespace TFCD

-- One global direction cannot simultaneously match two opposite regimes.
theorem caConflict (a b g : Bool) (h : a ≠ b) :
    g ≠ a ∨ g ≠ b := by
  cases a <;> cases b <;> cases g <;> simp_all

theorem caMajority (unchanged changed : Nat) (h : changed ≤ unchanged) :
    min unchanged changed = changed := by omega

theorem caMasked (x localGain : Int) (h : x < 0) (pool : 0 < x + localGain) :
    0 < localGain ∧ -x < localGain := by omega

theorem caPartition (n : Nat) : n/2 + (n-n/2) = n := by omega

theorem caCounterexample (n : Nat) :
    ∃ a b : Int, 0 ≤ a+b ∧ a < -(n:Int) := by
  exact ⟨-(n:Int)-1,(n:Int)+1,by omega⟩

theorem caEvery (sum : Int) (n : Nat)
    (gains : List Int)
    (cnt : gains.length = n) (h : gains.sum = sum)
    (safe : ∀ v ∈ gains, -1 ≤ v) : -(n : Int) ≤ sum := by
  subst n
  subst sum
  induction gains with
  | nil => simp
  | cons x xs ih =>
    have one := safe x (by simp)
    have rest := ih (fun v hv => safe v (by simp [hv]))
    simp only [List.sum_cons,List.length_cons]
    omega

theorem caLoan (b d : Int) (ok : -1 < b) (loss : -1 ≤ d) : -1 ≤ b+d := by omega

theorem caRemain (x : Int) (ok : -1 ≤ x) (stop : x < 0) : x = -1 := by omega

theorem caOnlyOne (h a actual : Bool) (op : a ≠ h) :
    (h == actual) = (!(a == actual)) := by
  cases h <;> cases a <;> cases actual <;> simp_all

theorem caCannotTell (history : List Bool) (g : List Bool → Bool) :
    (g history ≠ false) ∨ (g history ≠ true) := by
  cases g history <;> simp

end TFCD
#print axioms TFCD.caConflict
#print axioms TFCD.caMajority
#print axioms TFCD.caMasked
#print axioms TFCD.caPartition
#print axioms TFCD.caCounterexample
#print axioms TFCD.caEvery
#print axioms TFCD.caLoan
#print axioms TFCD.caRemain
#print axioms TFCD.caOnlyOne
#print axioms TFCD.caCannotTell
