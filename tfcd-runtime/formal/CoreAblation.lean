import Std
namespace TFCD

-- Only delivery, publication and the original measurement timestamp matter.
theorem caClock (t j : Nat) (visible : j+6 ≤ t)
    (leased : (t-j)*1000000 + 10 ≤ 8000000) : t = j+6 ∨ t = j+7 := by omega

theorem caFresh (j t : Nat) (h : t = j+6 ∨ t = j+7) :
    j+6 ≤ t ∧ (t-j)*1000000 + 10 ≤ 8000000 := by omega

theorem caFirst (t j : Nat) (receivedAfter : j+4 < t) : j+5 ≤ t := by omega

theorem caWindow (forced errors hits : Nat)
    (forcedMiss : 2 ≤ forced) (ceiling : forced ≤ errors) (total : errors + hits = 20) :
    hits < 19 := by omega

def caAll (xs : List Nat) : Bool := xs.all (fun n => decide (n ≥ 2))

theorem caFails (xs : List Nat) (pass : caAll xs = true) (n hits err : Nat)
    (w : n ∈ xs) (e : n ≤ err) (total : hits+err=20) : hits < 19 := by
  unfold caAll at pass
  have h := List.all_eq_true.mp pass n w
  exact caWindow n err hits (of_decide_eq_true h) e (by omega)

-- Two disjoint windows are necessary from the deadline through step 62.
theorem caFix (a b u v : Nat) (first : a ≤ u+1) (last : b ≤ v+1) :
    (a-1)+(b-1) ≤ u+v := by omega

-- Envelope in units of 1e-8 with one extra unit per transition.
theorem caFast (a b c d : Nat) (initial : a ≤ 259000001)
    (p : 100*b ≤ 35*a + 65*96000000 + 100)
    (q : 100*c ≤ 35*b + 65*96000000 + 100)
    (r : 100*d ≤ 35*c + 65*96000000 + 100) : d < 110000000 := by omega

-- An unverified win can be one false positive. In that case the next
-- loss cannot be funded while preserving a per-path floor of -1.
theorem caOnlyOnce (first second : Int) (a : first = -1) (b : second = -1) :
    first + second < -1 := by omega

theorem caMiss (paid witness truth : Bool) (one : paid = truth ∨ witness = truth)
    (agrees : paid = witness) : paid = truth := by
  cases one with
  | inl h => exact h
  | inr h => exact agrees.trans h

theorem caSingle (a y : Bool) : (if a = y then a else !a) = y := by
  cases a <;> cases y <;> decide

theorem caConserve (cap left asked : Nat) (h : left + 2*asked = cap) (enough : 2 ≤ left) :
    (left-2) + 2*(asked+1) = cap := by omega

theorem caNoCredit (stable shadow actual : Int) (same : actual = stable) :
    actual-stable = 0 ∧ actual+shadow-stable = shadow := by omega

theorem caRows (splits : Nat) (h : splits ≤ 240) :
    2 * (2160*(680+48) + splits*3*42) ≤ 3205440 := by omega

end TFCD

#print axioms TFCD.caClock
#print axioms TFCD.caFresh
#print axioms TFCD.caFirst
#print axioms TFCD.caWindow
#print axioms TFCD.caFails
#print axioms TFCD.caFix
#print axioms TFCD.caFast
#print axioms TFCD.caOnlyOnce
#print axioms TFCD.caMiss
#print axioms TFCD.caSingle
#print axioms TFCD.caConserve
#print axioms TFCD.caNoCredit
#print axioms TFCD.caRows
