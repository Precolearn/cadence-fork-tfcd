import Std
namespace TFCD

def outageDiff (ring read motor : Int) := ring + read + motor

theorem outageMin (r a u m b v : Int) (p : r ≥ a) (q : u ≥ m) (w : v ≥ b) :
    outageDiff r u v ≥ a + m + b := by
  unfold outageDiff
  omega

theorem outageMax (r a u m b v : Int) (p : r ≤ a) (q : u ≤ m) (w : v ≤ b) :
    outageDiff r u v ≤ a + m + b := by
  unfold outageDiff
  omega

theorem outageSafe (r u v : Int) (p : r ≥ 852) (q : u ≥ 943) (w : v ≥ -1) :
    outageDiff r u v ≥ 1794 := by
  unfold outageDiff
  omega

theorem outageLow (r u v : Int) (p : r ≤ -1018) (q : u ≤ 955) (w : v ≤ 0) :
    outageDiff r u v ≤ -63 := by
  unfold outageDiff
  omega

theorem outageStill (r u v : Int) (p : outageDiff r u v < 0) (q : u > 0) :
    outageDiff r 0 v < outageDiff r u v ∧ outageDiff r 0 v < 0 := by
  unfold outageDiff at *
  omega

theorem outageExchange (u r s v : Int) :
    outageDiff r u v - outageDiff s u v = r-s := by
  unfold outageDiff
  omega

theorem outageVoter (a b c d : Int) :
    (a + b + c) - (d + a + b) = c-d := by omega

theorem outageStrict (x a b c : Int) (h : x > a) (i : a > b) (j : b > c) :
    ¬ (c ≥ b ∨ c ≥ a ∨ c ≥ x) := by omega

theorem outageNoWrap (i size capacity : Nat) (h : i < size) (k : size < capacity) :
    i % capacity = i := Nat.mod_eq_of_lt (by omega)

theorem outageAddress (slot t : Nat) (h : slot = t + 4) :
    slot + 1 = t + 5 := by omega

theorem outageMove (t a b : Nat) (h : t = 161) (p : a = t+9) (r : b = t+8) :
    a = 170 ∧ b = 169 := by omega

theorem outageAll (s l h : Nat) (keep : Nat → Nat) (p : s ≥ l ∧ s ≤ h)
    (k : ∀ x, l ≤ x → x ≤ h → keep x < 680) : ¬ keep s ≥ 680 := by
  have ht := k s p.1 p.2
  omega

end TFCD

#print axioms TFCD.outageMin
#print axioms TFCD.outageMax
#print axioms TFCD.outageSafe
#print axioms TFCD.outageLow
#print axioms TFCD.outageStill
#print axioms TFCD.outageExchange
#print axioms TFCD.outageVoter
#print axioms TFCD.outageStrict
#print axioms TFCD.outageNoWrap
#print axioms TFCD.outageAddress
#print axioms TFCD.outageMove
#print axioms TFCD.outageAll
