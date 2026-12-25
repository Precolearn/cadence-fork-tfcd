import Std

namespace TFCD

def rightCount (x : Nat → Bool) : Nat → Nat
  | 0 => 0
  | n+1 => rightCount x n + if x n then 1 else 0

def blockScore (x : Nat → Bool) (t : Nat) : Nat :=
  rightCount x (t+20) - rightCount x t

def bothHit (x : Nat → Bool) (s d : Nat) : Prop :=
  ∃ i j, s ≤ i ∧ s ≤ j ∧ i+20 ≤ s+d ∧ j+20 ≤ s+d ∧
    19 ≤ blockScore x i ∧ blockScore x j ≤ 1

theorem prefixRange (x : Nat → Bool) (i j : Nat) (h : i ≤ j) :
    rightCount x i ≤ rightCount x j ∧ rightCount x j + i ≤ rightCount x i + j := by
  induction j with
  | zero => have : i = 0 := by omega
            subst i
            simp
  | succ j ih =>
    by_cases eq : i = j + 1
    · subst i
      simp
    · have hi := ih (by omega)
      simp only [rightCount]
      split <;> omega

theorem complementCount (x : Nat → Bool) (n : Nat) :
    rightCount x n + rightCount (fun k => !(x k)) n = n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [rightCount]
    by_cases hit : x n = true <;> simp [hit] <;> omega

theorem sameEnd (x : Nat → Bool) (t : Nat) :
    blockScore x t + blockScore (fun k => !(x k)) t = 20 := by
  have hi := complementCount x (t+20)
  have lo := complementCount x t
  have h := prefixRange x t (t+20) (by omega)
  have g := prefixRange (fun k => !(x k)) t (t+20) (by omega)
  unfold blockScore
  omega

theorem oppositeGap (x : Nat → Bool) (i j : Nat)
    (high : 19 ≤ blockScore x i) (low : blockScore x j ≤ 1) :
    i+18 ≤ j ∨ j+18 ≤ i := by
  unfold blockScore at high low
  by_cases h : i ≤ j
  · have a := prefixRange x i j h
    have b := prefixRange x (i+20) (j+20) (by omega)
    omega
  · have a := prefixRange x j i (by omega)
    have b := prefixRange x (j+20) (i+20) (by omega)
    omega

theorem earliestTwin (x : Nat → Bool) (s d : Nat) (ok : bothHit x s d) : 38 ≤ d := by
  obtain ⟨i,j,_,_,_,_,h,k⟩ := ok
  have := oppositeGap x i j h k
  omega

theorem twinOffsets (x : Nat → Bool) (s t : Nat) (close : t ≤ s+7)
    (a : bothHit x s 42) (b : bothHit x t 42) : t ≤ s+4 := by
  obtain ⟨i,j,_,_,_,_,h,k⟩ := a
  obtain ⟨p,q,_,_,_,_,r,v⟩ := b
  have h1 := oppositeGap x i j h k
  have h2 := oppositeGap x p j r k
  have h3 := oppositeGap x i q h v
  omega

theorem sixOffsetsImpossible (x : Nat → Bool) (a b c d e f : Nat)
    (ab : a < b) (bc : b < c) (cd : c < d) (de : d < e) (ef : e < f) (last : f ≤ 7)
    (left : bothHit x a 42) (right : bothHit x f 42) : False := by
  have := twinOffsets x a f (by omega) left right
  omega

theorem firstTwinExample : bothHit (fun i => decide (i < 19)) 0 38 := by
  exact ⟨0,18,by decide +kernel⟩

theorem fiveOffsetsExample (s : Nat) (valid : s ≤ 4) :
    bothHit (fun i => decide (i < 23)) s 42 := by
  refine ⟨s,22,Nat.le_refl s,by omega,by omega,by omega,?_,by decide +kernel⟩
  have small : s=0 ∨ s=1 ∨ s=2 ∨ s=3 ∨ s=4 := by omega
  rcases small with h | h | h | h | h <;> subst s <;> decide +kernel

end TFCD

#print axioms TFCD.prefixRange
#print axioms TFCD.complementCount
#print axioms TFCD.sameEnd
#print axioms TFCD.oppositeGap
#print axioms TFCD.earliestTwin
#print axioms TFCD.twinOffsets
#print axioms TFCD.sixOffsetsImpossible
#print axioms TFCD.firstTwinExample
#print axioms TFCD.fiveOffsetsExample
