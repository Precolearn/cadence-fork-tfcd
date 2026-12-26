import Std
namespace TFCD

-- If f = u / d in units of 1/10000, the next denominator is 100*d.
def ilNext (u d : Nat) (conflict unsure : Bool) : Nat :=
  35*u + (if conflict then 1059500*d else 0) + (if unsure then 624000*d else 0)

abbrev ilOpen (slow fast threshold : Nat) (conflict : Bool) :=
  conflict = true ∧ (slow < 300 ∨ fast ≥ threshold)

theorem ilPure (u d : Nat) (h : u≤9600*d) (q : Bool) :
    ilNext u d false q ≤ 9600*(100*d) := by
  cases q <;> simp [ilNext] <;> omega

theorem ilConflict (u d : Nat) (q : Bool) :
    ilNext u d true q ≥ 10595*(100*d) := by
  cases q <;> simp [ilNext] <;> omega

theorem ilBracket : 9600 < 10100 ∧ 10100 < 10595 ∧ 10595 < 11000 := by decide

theorem ilDifference (u d : Nat) (hd : d>0) (h : u≤9600*d) (q : Bool) :
    ilNext u d false q < 10100*(100*d) ∧ ilNext u d true q ≥ 10100*(100*d) := by
  have h1 := ilPure u d h q
  have h2 := ilConflict u d q
  omega

theorem ilBand (s f : Nat) (c : Bool) :
    (ilOpen s f 10100 c ∧ ¬ilOpen s f 11000 c) ↔
      (c=true ∧ s≥300 ∧ f≥10100 ∧ f<11000) := by
  cases c <;> simp [ilOpen] <;> omega

theorem ilSlow (s f t : Nat) (h : s<300) : ilOpen s f t true := by
  simp [ilOpen,h]

theorem ilNew (f : Nat) : ilNext f 1 true false ≥ 10100*100 := by
  simp [ilNext]

theorem ilOld : ilNext 0 1 true false < 11000*100 := by decide

theorem ilTwo : ilNext (ilNext 0 1 true false) 100 true false > 11000*10000 := by decide

theorem ilOverlap : ilNext (ilNext 0 1 true true) 100 false true >
    ilNext 0 100 true false := by decide

theorem ilRounding : 2*10095 < 9600+10595 ∧ 9600+10595 < 2*10105 := by decide

theorem ilDelayed (j now : Nat) :
    j+4 < now ↔ j+5 ≤ now := by omega

end TFCD
#print axioms TFCD.ilPure
#print axioms TFCD.ilConflict
#print axioms TFCD.ilBracket
#print axioms TFCD.ilDifference
#print axioms TFCD.ilBand
#print axioms TFCD.ilSlow
#print axioms TFCD.ilNew
#print axioms TFCD.ilOld
#print axioms TFCD.ilTwo
#print axioms TFCD.ilOverlap
#print axioms TFCD.ilRounding
#print axioms TFCD.ilDelayed
