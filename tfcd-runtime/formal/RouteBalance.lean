import Std
namespace TFCD

-- An alternative in a binary disagreement gains exactly when H misses.
theorem rbOther (h a y : Bool) (d : h ≠ a) :
    (a == y) = (!(h == y)) := by
  cases h <;> cases a <;> cases y <;> simp_all

theorem rbAgreement (x h : Bool) : (h == x) = (!(h == !x)) := by
  cases h <;> cases x <;> decide

theorem rbDown (k : Nat) : (90*k)/100 = k-(k+9)/10 := by omega

theorem rbWide (k : Nat) : (98*k)/100 = k-(k+49)/50 := by omega

theorem rbRange (w n : Nat) (h : w ≤ n) (f : Nat) (hf : f ≤ 1) :
    (98*w)/100+f*1000 ≤ (98*n)/100+1000 := by omega

theorem rbUpper (w n : Nat) (h : w ≤ n) (f : Nat) (hf : f ≤ 1) :
    (90*w)/100+f*1000 ≤ (90*n)/100+1000 := by omega

theorem rbDebit (b : Int) (u : -1 < b) (v : Int) (h : -1 ≤ v) :
    -1 ≤ b+v := by omega

theorem rbGate (w n : Nat) (u : 13*n < 20*w) : 11*n < 20*w := by omega

theorem rbLocked (x : Int) (lo : -1 ≤ x) (stop : x < 0) : x = -1 := by omega

theorem rbEpisode (b : Nat) :
    ∃ d : Int, d < -(b:Int) ∧ -1 ≤ (b:Int)+d := by
  exact ⟨-(b:Int)-1,by omega⟩

theorem rbCeil (k : Nat) (h : k ≤ 50000) : 98*k/100+1000 ≤ 50000 := by omega

theorem rbLocal (k : Nat) (h : k ≤ 10000) : 90*k/100+1000 ≤ 10000 := by omega

end TFCD
#print axioms TFCD.rbOther
#print axioms TFCD.rbAgreement
#print axioms TFCD.rbDown
#print axioms TFCD.rbWide
#print axioms TFCD.rbRange
#print axioms TFCD.rbUpper
#print axioms TFCD.rbDebit
#print axioms TFCD.rbGate
#print axioms TFCD.rbLocked
#print axioms TFCD.rbEpisode
#print axioms TFCD.rbCeil
#print axioms TFCD.rbLocal
