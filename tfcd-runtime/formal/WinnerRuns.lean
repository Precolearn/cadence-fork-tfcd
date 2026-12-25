import Std

namespace TFCD

-- Indices count disagreements on the same clock, endpoints inclusive.
theorem runsSeen (r e d i j : Int) (active : r + d + 1 ≤ i) (stop : i ≤ e)
    (ready : i - d ≤ j) (earlier : j < i) :
    r ≤ j-1 ∧ j ≤ e := by omega

theorem runsTail (e d i j : Int) (hold : e + d < i) (ready : i - d ≤ j) :
    e < j := by omega

-- A flipped report f is among the last two ready reports only in this interval.
theorem runsFault (i j f d : Int) (ready : i - d ≤ j) (earlier : j < i)
    (affected : f = j ∨ f = j-1) : f+1 ≤ i ∧ i ≤ f+d+1 := by omega

theorem runsWidth (i j f d : Int) (a : f+1 ≤ i) (b : j ≤ f+d+1) :
    j-i+1 ≤ d+1 := by omega

theorem runsDense (i f d : Int) (affected : f = i-d ∨ f = i-d-1) :
    i = f+d ∨ i = f+d+1 := by omega

theorem runsCold (a b : Nat) (wrong : a+b ≤ 1) : ¬ (a = 1 ∧ b = 1) := by omega

theorem runsLast (len d wins losses : Int) (enough : 2*d ≤ len)
    (head : len-d ≤ wins) (tail : losses ≤ d) :
    0 ≤ wins-losses := by omega

-- Cost per completed run, including up to d trailing H losses.
theorem runsBuffer (len d wins losses : Int) (enough : 3*d+2 ≤ len)
    (head : len-d-1 ≤ wins) (tail : losses ≤ d) :
    d+1 ≤ wins-losses := by omega

theorem runsDenseBuffer (len d wins losses : Int) (enough : 2*d+3 ≤ len)
    (head : len-d-1 ≤ wins) (tail : losses ≤ d) :
    2 ≤ wins-losses := by omega

theorem runsSafe (original actual budget affected : Int) (reserve : budget ≤ original)
    (width : affected ≤ budget) (damage : original - actual ≤ affected) :
    0 ≤ actual := by omega

theorem runsPossible (minimum actual : Int) (safe : 0 ≤ minimum) (covered : minimum ≤ actual) :
    0 ≤ actual := by omega

-- Two possible next labels remain. Minimum includes the immediate loss.
theorem runsNoStart (gain : Int) (zero : gain = 0) : gain - 1 < 0 := by omega

def runsExample (length head loss fault : Int) := length - head - loss - fault

theorem runsSharp (d : Int) :
    runsExample (3*d+1) (d+1) d (d+1) = -1 ∧
    runsExample (2*d+2) (d+1) d 2 = -1 ∧
    runsExample (2*d-1) d d 0 = -1 := by
  unfold runsExample
  omega

def runsAdmit (value : Option Int) : Bool :=
  match value with
  | none => false
  | some score => decide (0 ≤ score)

theorem runsAdmitted (v : Option Int) (taken : runsAdmit v = true) :
    ∃ n, v = some n ∧ 0 ≤ n := by
  cases v with
  | none => simp [runsAdmit] at taken
  | some n => exact ⟨n, rfl, of_decide_eq_true taken⟩

end TFCD
#print axioms TFCD.runsSeen
#print axioms TFCD.runsTail
#print axioms TFCD.runsFault
#print axioms TFCD.runsWidth
#print axioms TFCD.runsDense
#print axioms TFCD.runsCold
#print axioms TFCD.runsLast
#print axioms TFCD.runsBuffer
#print axioms TFCD.runsDenseBuffer
#print axioms TFCD.runsSafe
#print axioms TFCD.runsPossible
#print axioms TFCD.runsNoStart
#print axioms TFCD.runsSharp

#print axioms TFCD.runsAdmitted
