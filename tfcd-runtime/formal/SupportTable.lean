import Std
namespace TFCD

def mtMask (k tag : Nat) (capital : Int) : Bool :=
  decide (capital ≥ 0) && Nat.testBit k (tag + if capital = 0 then 4 else 0)

def mtAdvance (k tag : Nat) (capital gain : Int) (want : Bool) : Int :=
  if want && mtMask k tag capital then capital + gain else capital

theorem mtStop (k t : Nat) (v : Int) (w : Bool) : mtAdvance k t (-1) v w = -1 := by
  simp [mtAdvance, mtMask]

theorem mtSafe (k t : Nat) (b v : Int) (w : Bool) (hb : -1 ≤ b) (hv : -1 ≤ v) :
    -1 ≤ mtAdvance k t b v w := by
  by_cases h : b = -1
  · subst b; rw [mtStop]; omega
  · unfold mtAdvance; split <;> omega

theorem mtSkip (k t : Nat) (b v : Int) : mtAdvance k t b v false = b := by
  simp [mtAdvance]

theorem mtFirst (k t : Nat) : mtMask k t 0 = Nat.testBit k (t+4) := by
  simp [mtMask]

theorem mtLater (k t : Nat) (b : Int) (p : 0 < b) :
    mtMask k t b = Nat.testBit k t := by
  have q : b ≠ 0 := by omega
  have h : b ≥ 0 := by omega
  simp [mtMask,h,q]

theorem mtBoth (t : Nat) (h : t < 4) : mtMask 134 t 0 = decide (t = 3) := by
  have c : t = 0 ∨ t = 1 ∨ t = 2 ∨ t = 3 := by omega
  rcases c with c|c|c|c <;> subst t <;> decide

theorem mtOne (t : Nat) (b : Int) (p : 0 < b) (h : t < 4) :
    mtMask 134 t b = decide (t = 1 ∨ t = 2) := by
  rw [mtLater 134 t b p]
  have c : t = 0 ∨ t = 1 ∨ t = 2 ∨ t = 3 := by omega
  rcases c with c|c|c|c <;> subst t <;> decide

def mtWalk (s d : Int) : Int := max (-1) (min 1 (s+d))

theorem mtStay (s d : Int) : -1 ≤ mtWalk s d ∧ mtWalk s d ≤ 1 := by
  unfold mtWalk; omega

theorem mtStartK (n d : Int) (h : 0 ≤ n ∧ n ≤ 1) (v : -1 ≤ d ∧ d ≤ 1) :
    mtWalk (n-1) d = max 0 (n+d) - 1 := by unfold mtWalk; omega
theorem mtStartA (n d : Int) (h : 0 ≤ n ∧ n ≤ 1) (v : -1 ≤ d ∧ d ≤ 1) :
    mtWalk (1-n) d = 1 - max 0 (n-d) := by unfold mtWalk; omega

theorem mtTakeA (n d : Int) :
    mtWalk (n-1) d = 1 ↔ 2 ≤ n+d := by unfold mtWalk; omega
theorem mtTakeK (n d : Int) :
    mtWalk (1-n) d = -1 ↔ 2 ≤ n-d := by unfold mtWalk; omega

theorem mtLoss : mtAdvance 134 3 0 (-1) true = -1 := by decide
end TFCD

#print axioms TFCD.mtStop
#print axioms TFCD.mtSafe
#print axioms TFCD.mtSkip
#print axioms TFCD.mtFirst
#print axioms TFCD.mtLater
#print axioms TFCD.mtBoth
#print axioms TFCD.mtOne
#print axioms TFCD.mtStay
#print axioms TFCD.mtStartK
#print axioms TFCD.mtStartA
#print axioms TFCD.mtTakeA
#print axioms TFCD.mtTakeK
#print axioms TFCD.mtLoss
