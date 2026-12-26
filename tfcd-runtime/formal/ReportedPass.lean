import Std
namespace TFCD

def rpJoint (p r : Nat) : Nat := 10*p*p + r*p*(100-p)
def rpSignal (n k w u : Nat) : Prop := w + (n-k)*u ≥ 100*n*u
instance rpDecidable (n k w u : Nat) : Decidable (rpSignal n k w u) := by unfold rpSignal; infer_instance

theorem rpTop (p : Nat) (h : p ≤ 100) : rpJoint p 10 = 1000*p := by
  unfold rpJoint
  rw [← Nat.mul_add, Nat.add_sub_of_le h]
  simp [Nat.mul_comm, Nat.mul_assoc]

theorem rpBottom (p : Nat) : rpJoint p 0 = 10*p*p := by simp [rpJoint]

theorem rpBetween (p r : Nat) (a : p ≤ 100) (h : r ≤ 10) :
    10*p*p ≤ rpJoint p r ∧ rpJoint p r ≤ 1000*p := by
  constructor
  · exact Nat.le_add_right _ _
  · rw [← rpTop p a]
    exact Nat.add_le_add_left (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ h)) _

theorem rpBound (actual q : Nat) (h : actual ≤ q) :
    actual * (100000 / q) ≤ 100000 := by
  have a := Nat.mul_le_mul_right (100000/q) h
  exact Nat.le_trans a (Nat.mul_div_le 100000 q)

theorem rpOne (actual q : Nat) (h : actual ≤ q) (b : q ≤ 100000) :
    actual * (1+100000/q) + (100000-actual) ≤ 200000 := by
  have a := rpBound actual q h
  rw [Nat.mul_add, Nat.mul_one]
  omega

theorem rpMixture (n k w u : Nat) (h : k ≤ n) :
    rpSignal n k w u ↔ w ≥ (99*n+k)*u := by
  unfold rpSignal
  rw [Nat.add_mul, Nat.sub_mul, Nat.mul_assoc, Nat.mul_assoc]
  have z := Nat.mul_le_mul_right u h
  omega

theorem rpSkip (n k u w : Nat) (no : w < (99*n+k)*u) :
    w+u < (99*n+(k+1))*(2*u) := by
  rw [← Nat.add_assoc, Nat.mul_left_comm, Nat.add_mul, Nat.one_mul]
  omega

theorem rpFullCondition (r a : Bool) (h : r = true) :
    (r && !a) = !a := by simp [h]

theorem rpTwins (F : List Bool → Nat) (a b : List Bool) (h : a = b) :
    F a = F b := congrArg F h

theorem rpArrival (t e : Nat) : t+4 < e ↔ t+5 ≤ e := by omega

theorem rpReceipt (t n : Nat) (a : n ≤ t) : t+5-n+1 ≤ 32 ↔ t-n ≤ 26 := by omega

theorem rpCoverage (u v w z : Nat) (h : z ≤ w) :
    4*z ≥ 3*(u+v+w) → w ≥ 3*(u+v) := by omega

theorem rpImpossible (k : Nat) (h : k ≤ 363) : 4*k < 3*1584 := by omega

theorem rpFresh (n : Nat) : (4*n)%4 = 0 := by simp

end TFCD

#print axioms TFCD.rpTop
#print axioms TFCD.rpBottom
#print axioms TFCD.rpBetween
#print axioms TFCD.rpBound
#print axioms TFCD.rpOne
#print axioms TFCD.rpMixture
#print axioms TFCD.rpSkip
#print axioms TFCD.rpFullCondition
#print axioms TFCD.rpTwins
#print axioms TFCD.rpArrival
#print axioms TFCD.rpReceipt
#print axioms TFCD.rpCoverage
#print axioms TFCD.rpImpossible
#print axioms TFCD.rpFresh
