import Std
namespace TFCD

def caSum (a b c d : Int) : Int := (b - a) + (d - a) + (c - b - d + a)
theorem caResponse (a b c d : Int) : caSum a b c d = c - a := by
  unfold caSum; omega

theorem caStatic (a b s : Int) : b - a = (s - a) + (b - s) := by omega
theorem caInteraction (a b c d : Int) : c - b - d + a = (c - b) - (d - a) := by omega
theorem caNull (a b c d : Int) (h : d = a) : c - b - d + a = c - b := by omega

def caVisible (j t : Nat) : Bool := decide (j + 4 < t ∧ t ≤ j + 12)
theorem caRange (j t : Nat) : caVisible j t = true ↔ j + 5 ≤ t ∧ t ≤ j + 12 := by
  simp [caVisible]; omega

theorem caFirst (j : Nat) : caVisible j (j+4) = false ∧ caVisible j (j+5) = true := by
  simp [caVisible]

theorem caAfter (j t : Nat) (late : j + 12 < t) : caVisible j t = false := by
  simp [caVisible]; omega

theorem caBurst (j t : Nat) (lo : j + 4 < t) (hi : t ≤ j + 6) :
    t = j + 5 ∨ t = j + 6 := by omega

theorem caCausal (mode reply output query : Nat) (known : mode + 4 = reply)
    (impact : reply < output) (later : output + 4 < query) : mode + 10 ≤ query := by omega

def caPick (localMode j l : Bool) : Bool := if localMode then l else j
theorem caAgree (flag j : Bool) : caPick flag j j = j := by simp [caPick]
theorem caEither (flag j l : Bool) : caPick flag j l ≠ j ↔ flag = true ∧ j ≠ l := by
  cases flag <;> cases j <;> cases l <;> decide
theorem caNotIdentified : caPick true false false = caPick false false false ∧
    caPick true true false ≠ caPick false true false := by decide

end TFCD

#print axioms TFCD.caResponse
#print axioms TFCD.caStatic
#print axioms TFCD.caInteraction
#print axioms TFCD.caNull
#print axioms TFCD.caRange
#print axioms TFCD.caFirst
#print axioms TFCD.caAfter
#print axioms TFCD.caBurst
#print axioms TFCD.caCausal
#print axioms TFCD.caAgree
#print axioms TFCD.caEither
#print axioms TFCD.caNotIdentified
