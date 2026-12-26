import Std
namespace TFCD

def swGate (yes no reward conflict ready : Bool) :=
  conflict && ready && (if reward then yes else no)

theorem swFull (r c t : Bool) :
    swGate true true r c t = (c && t) := by cases r <;> simp [swGate]

theorem swNeg (r c t : Bool) :
    swGate false true r c t = (!r && c && t) := by
  cases r <;> cases c <;> cases t <;> decide

theorem swPos (r c t : Bool) :
    swGate true false r c t = (r && c && t) := by
  cases r <;> cases c <;> cases t <;> decide

theorem swDisjoint (r c t : Bool) :
    (swGate false true r c t && swGate true false r c t) = false := by
  cases r <;> cases c <;> cases t <;> decide

theorem swCover (r c t : Bool) :
    (swGate false true r c t || swGate true false r c t) =
      swGate true true r c t := by
  cases r <;> cases c <;> cases t <;> decide

theorem swDiff (r c t : Bool) :
    swGate true true r c t ≠ swGate false true r c t ↔ r ∧ c ∧ t := by
  cases r <;> cases c <;> cases t <;> decide

theorem swFailure (c t : Bool) :
    swGate true true false c t = swGate false true false c t := by rfl

def swOffset (i p k : Nat) := 8 + (11*i + 5*p + 7*k)%17

theorem swRange (i p k : Nat) :
    8 ≤ swOffset i p k ∧ swOffset i p k ≤ 24 := by
  unfold swOffset; omega

theorem swApart (x y i p k : Nat) (h : x + 120 ≤ y) :
    x + swOffset i p k + 62 ≤ y + swOffset i p (k+1) := by
  have h1 := swRange i p k
  have h2 := swRange i p (k+1)
  omega

theorem swLast (i p : Nat) : 560 + swOffset i p 3 + 62 ≤ 680 := by
  have := swRange i p 3
  omega

theorem swRepair (a b c : Int) : c-a = c-b+(b-a) := by omega

end TFCD

#print axioms TFCD.swFull
#print axioms TFCD.swNeg
#print axioms TFCD.swPos
#print axioms TFCD.swDisjoint
#print axioms TFCD.swCover
#print axioms TFCD.swDiff
#print axioms TFCD.swFailure
#print axioms TFCD.swRange
#print axioms TFCD.swApart
#print axioms TFCD.swLast
#print axioms TFCD.swRepair
