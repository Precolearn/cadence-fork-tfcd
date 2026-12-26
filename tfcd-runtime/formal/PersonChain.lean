import Std
namespace TFCD

def pc8Low (prior posted reserved : Int) := prior + posted - reserved

theorem pc8Issue (x w r : Int) :
    -1 ≤ pc8Low x w (r + 1) ↔ 0 ≤ pc8Low x w r := by
  unfold pc8Low; omega

theorem pc8Four (x y g p u v : Int) :
    (-1 ≤ pc8Low 0 g (u+1) ∧ -1 ≤ pc8Low 0 p (v+1) ∧
      -1 ≤ pc8Low x g (u+1) ∧ -1 ≤ pc8Low y p (v+1)) ↔
    (0 ≤ g-u ∧ 0 ≤ p-v ∧ 0 ≤ x+g-u ∧ 0 ≤ y+p-v) := by
  unfold pc8Low; omega

theorem pc8Win (x w r : Int) :
    pc8Low x (w+1) r = pc8Low x w (r+1) + 2 := by
  unfold pc8Low; omega

theorem pc8Loss (x w r : Int) :
    pc8Low x (w-1) r = pc8Low x w (r+1) := by
  unfold pc8Low; omega

theorem pc8Finish (x w u v : Int) (h : 0 ≤ u) :
    pc8Low x w (u+v) ≤ x+w+u-v := by unfold pc8Low; omega

theorem pc8Seal (x w : Int) : pc8Low (x+w) 0 0 = pc8Low x w 0 := by
  unfold pc8Low; omega

theorem pc8Absorb (w r : Int) (h : w = r) :
    pc8Low (-1) w (r+1) < -1 := by unfold pc8Low; omega

theorem pc8Reset (n : Nat) (h : 2 ≤ n) :
    -(n : Int) < -1 := by omega

theorem pc8Example : pc8Low 0 0 1 = -1 ∧ pc8Low (-1) 0 1 = -2 := by decide

theorem pc8Majority (wins n : Nat) (h : wins ≤ n) :
    2*wins > n ↔ n-wins < wins := by omega

theorem pc8Strict (w n : Int) :
    4*(w+1)>3*(n+2) ↔ 4*w-3*n>2 := by omega

theorem pc8Mature (t : Nat) (h : t ≤ 675) : t+4 < 680 := by omega

theorem pc8Whole (a b : Int) (h : a ≥ -1) (k : b ≥ -1) :
    -2 ≤ a+b := by omega

theorem pc8Aggregate : (-1 : Int) + (-1) < -1 := by decide

theorem pc8SafeChain (x : Int) (d : List Int) (h : -1 ≤ x)
    (valid : ∀ i : Nat, i < d.length → 0 ≤ x + (d.take i).sum + d[i]! + 1) :
    -1 ≤ x+d.sum := by
  induction d generalizing x with
  | nil => simpa using h
  | cons a xs ih =>
    have first := valid 0 (by simp)
    simp at first
    have safe : -1 ≤ x+a := by omega
    have step : ∀ i : Nat, i < xs.length → 0 ≤ x+a+(xs.take i).sum+xs[i]!+1 := by
      intro i hi
      have k := valid (i+1) (by simpa using hi)
      simpa [← Int.add_assoc] using k
    simpa [← Int.add_assoc] using ih (x+a) safe step

end TFCD

#print axioms TFCD.pc8Issue
#print axioms TFCD.pc8Four
#print axioms TFCD.pc8Win
#print axioms TFCD.pc8Loss
#print axioms TFCD.pc8Finish
#print axioms TFCD.pc8Seal
#print axioms TFCD.pc8Absorb
#print axioms TFCD.pc8Reset
#print axioms TFCD.pc8Example
#print axioms TFCD.pc8Majority
#print axioms TFCD.pc8Strict
#print axioms TFCD.pc8Mature
#print axioms TFCD.pc8Whole
#print axioms TFCD.pc8Aggregate
#print axioms TFCD.pc8SafeChain
