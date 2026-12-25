import Std

namespace TFCD

-- Prefix and suffix contain i and w wins in k and r disagreements.
def frHarm (t r i w : Nat) : Prop := t ≤ i ∧ 2*w < r

-- Couple all possible total win counts with one random ordering of the
-- positions. As we turn more positions into wins, both counts increase.
-- The attaining population has t + floor((r-1)/2) wins.
theorem frPeak (t r i w j v : Nat)
    (atPeak : 2*t + r - 2 ≤ 2*(j+v) ∧ 2*(j+v) < 2*t+r)
    (coupled : (i ≤ j ∧ w ≤ v) ∨ (j ≤ i ∧ v ≤ w))
    (bad : frHarm t r i w) : frHarm t r j v := by
  unfold frHarm at *
  omega

theorem frSharp (t r j v : Nat) (ok : 0 < r)
    (peak : j+v=t+(r-1)/2) : frHarm t r j v ↔ t ≤ j := by
  unfold frHarm
  omega

theorem frIndex (t r : Nat) (ok : 0 < r) :
    2*t + r - 2 ≤ 2*(t+(r-1)/2) ∧ 2*(t+(r-1)/2) < 2*t+r := by omega

def frSeen (i j : Nat) : Nat := i + if 0 < j then 1 else 0

theorem frAlter (i j u : Nat) (feasible : u ≤ i+j) :
    u ≤ frSeen i j ↔ u ≤ i+1 := by
  unfold frSeen
  split <;> omega

theorem frRelative (i j a b : Nat) (l : i ≤ a) (r : j ≤ b) :
    a-i < b-j ↔ a+j < b+i := by omega

theorem frUnseen (k : Nat) (seen : 0 < k ∧ k ≤ 20) :
    frSeen (k-1) 1 = k ∧ 20*2 > k+1 := by
  unfold frSeen
  rw [if_pos (by decide : 0 < (1:Nat))]
  omega

theorem frCombine (budget m : Nat) (bad : List Nat)
    (valid : ∀ v ∈ bad, 20*m*v ≤ budget) :
    20*m*bad.sum ≤ bad.length*budget := by
  induction bad with
  | nil => simp
  | cons x xs ih =>
    have one := valid x (List.mem_cons_self)
    have rest := ih (fun v h => valid v (List.mem_cons_of_mem x h))
    rw [List.sum_cons, Nat.mul_add, List.length_cons, Nat.succ_mul xs.length budget]
    omega

theorem frUnion (budget m events : Nat) (bad : List Nat)
    (nonempty : 0 < m) (length : bad.length = m)
    (valid : ∀ v ∈ bad, 20*m*v ≤ budget) (cover : events ≤ bad.sum) :
    20*events ≤ budget := by
  have a := frCombine budget m bad valid
  rw [length, Nat.mul_comm 20 m, Nat.mul_assoc] at a
  have b := Nat.le_of_mul_le_mul_left a nonempty
  omega

-- This branch keeps all H wins at the front; it need not be a random order.
theorem frArrangement (wins losses : Nat) (enough : 3 ≤ wins)
    (few : wins ≤ 20 ∧ 1 ≤ losses ∧ losses ≤ 20) :
    -- Place all wins and enough ties first, then all losses in the suffix.
    20 - wins ≤ 40 - wins - losses ∧ 2*wins > wins+2 ∧ 0 < losses := by omega

end TFCD
#print axioms TFCD.frPeak
#print axioms TFCD.frSharp
#print axioms TFCD.frIndex
#print axioms TFCD.frAlter
#print axioms TFCD.frRelative
#print axioms TFCD.frUnseen
#print axioms TFCD.frCombine
#print axioms TFCD.frUnion
#print axioms TFCD.frArrangement
