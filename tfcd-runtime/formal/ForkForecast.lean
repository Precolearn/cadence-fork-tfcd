import Std
namespace TFCD

def fxNet (hits queries : Int) := 4*hits - queries

theorem fxDecompose (a b c d : Int) :
    c-a = (b-a)+(d-a)+(c-b-d+a) := by omega

theorem fxPrice (h q k : Int) :
    fxNet (h+k) (q+4*k) = fxNet h q := by unfold fxNet; omega

theorem fxTie (h q : Int) : 0 < fxNet h q ↔ q < 4*h := by
  unfold fxNet; omega

theorem fxFloor (h : Int) (a : h < -1) : ¬ (-1 ≤ h) := by omega

theorem fxTime (i t : Nat) :
    i+4 < t ↔ i+5 ≤ t := by omega

theorem fxWindow (i t : Nat) (a : 12 ≤ t) :
    (t-12 ≤ i ∧ i ≤ t-5) ↔ (t-8 ≤ i+4 ∧ i+4 < t) := by omega

theorem fxRisk (e : Nat) : 10*e > 42 ↔ 5 ≤ e := by omega

theorem fxForecast {α β : Type} (predict : α → β) (s t : α) (h : s = t) :
    predict s = predict t := by rw [h]

theorem fxTwins (guess a b : Bool) (h : a ≠ b) :
    guess ≠ a ∨ guess ≠ b := by
  cases a <;> cases b <;> cases guess <;> simp_all

def fxLoss (n d : Nat) := n*n+(d-n)*(d-n)

theorem fxTwinLoss (n : Fin 17) : 128 ≤ fxLoss n.val 16 := by
  revert n
  decide

theorem fxAbstain : fxNet 0 0 = 0 := by decide

theorem fxCounterexample :
    (8-7)*(8-7) + 5*5 < (8-4)*(8-4) + 4*4 ∧
    7 > 4 ∧ 5 > 4 ∧ fxNet 1 0 + fxNet (-2) 0 < fxNet 0 0 := by decide

theorem fxExtra (u r : Nat) (h : u + r < 248) : u+1+r ≤ 248 := by omega

theorem fxSplit (n : Nat) (h : n%2 = 1) : ¬ n%2 = 0 := by omega

end TFCD

#print axioms TFCD.fxDecompose
#print axioms TFCD.fxPrice
#print axioms TFCD.fxTie
#print axioms TFCD.fxFloor
#print axioms TFCD.fxTime
#print axioms TFCD.fxWindow
#print axioms TFCD.fxRisk
#print axioms TFCD.fxForecast
#print axioms TFCD.fxTwins
#print axioms TFCD.fxTwinLoss
#print axioms TFCD.fxAbstain
#print axioms TFCD.fxCounterexample
#print axioms TFCD.fxExtra
#print axioms TFCD.fxSplit
