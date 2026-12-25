import Std

namespace TFCD

-- h counts H successes on H actions, c counts C successes on C actions.
def realizedBook (start a h n c : Int) :=
  20 * start + a * h - (20-a) * n + (40-a) * c

def realizedLoss (a h c : Int) :=
  if 0 < c then 40-a else if 0 < h then a else 0

theorem realizedSplit (start a h n c : Int) :
    realizedBook start a h n c =
      20*start + 20*(h+c) - (20-a)*(h + (n-c)) := by
  unfold realizedBook
  simp only [Int.mul_sub, Int.sub_mul, Int.mul_add]
  omega

theorem realizedH (r a h n c : Int) (slack : 0 ≤ a) :
    realizedBook r a h n c ≤ realizedBook r a (h+1) n c := by
  unfold realizedBook
  rw [Int.mul_add a h 1, Int.mul_one]
  omega

theorem realizedTake (r a h n c : Int) (ok : 20-a ≤ realizedBook r a h n c) :
    0 ≤ realizedBook r a h (n+1) c := by
  unfold realizedBook at *
  rw [Int.mul_add (20-a) n 1, Int.mul_one]
  omega

theorem realizedRobust (r a h n c : Int)
    (nonneg : 0 ≤ a) (size : a ≤ 20) :
    let b := realizedBook r a h n c - realizedLoss a h c
    b ≤ realizedBook r a h n c ∧
    (0 < h → b ≤ realizedBook r a (h-1) n c) ∧
    (0 < c → b ≤ realizedBook r a h n (c-1)) := by
  dsimp [realizedBook, realizedLoss]
  rw [Int.mul_sub a h 1, Int.mul_sub (40-a) c 1, Int.mul_one, Int.mul_one]
  split <;> try split
  all_goals omega

theorem realizedTight (r a h n c : Int) :
    let b := realizedBook r a h n c - realizedLoss a h c
    b = realizedBook r a h n c ∨
    (0 < h ∧ b = realizedBook r a (h-1) n c) ∨
    (0 < c ∧ b = realizedBook r a h n (c-1)) := by
  dsimp [realizedBook, realizedLoss]
  rw [Int.mul_sub a h 1, Int.mul_sub (40-a) c 1, Int.mul_one, Int.mul_one]
  split <;> try split
  all_goals omega

theorem realizedFirst (h : Int) :
    19 ≤ realizedBook 0 1 h 0 0 - realizedLoss 1 h 0 ↔ 20 ≤ h := by
  simp [realizedBook, realizedLoss]
  split <;> omega

theorem realizedZero (h : Int) :
    realizedBook 0 0 h 0 0 - realizedLoss 0 h 0 < 20 := by
  simp [realizedBook, realizedLoss]

theorem realizedGap (n h : Int) :
    0 ≤ realizedBook 0 1 h n 0 ↔ 19 * n ≤ h := by
  simp [realizedBook]

theorem realizedDelay (r a h n c p q : Int) (ah : 0 ≤ a) (ac : a ≤ 20)
    (u : 0 ≤ p) (v : 0 ≤ q) :
    realizedBook r a h n c ≤ realizedBook r a (h+p) n (c+q) := by
  have gain := Int.mul_nonneg ah u
  have extra := Int.mul_nonneg (show 0 ≤ 40-a by omega) v
  unfold realizedBook
  rw [Int.mul_add a h p, Int.mul_add (40-a) c q]
  omega

end TFCD
#print axioms TFCD.realizedSplit
#print axioms TFCD.realizedH
#print axioms TFCD.realizedTake
#print axioms TFCD.realizedRobust
#print axioms TFCD.realizedTight
#print axioms TFCD.realizedFirst
#print axioms TFCD.realizedZero
#print axioms TFCD.realizedGap
#print axioms TFCD.realizedDelay
