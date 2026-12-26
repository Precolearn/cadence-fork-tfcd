import Std

namespace TFCD

-- The first flag says that at most one action can succeed and the
-- second that at least one must. The second outcome is unobserved.
def ioAllowed (exhaustive exclusive actual other : Bool) : Bool :=
  (!exhaustive || actual || other) && (!exclusive || !actual || !other)

def ioUse (exhaustive exclusive same actual : Bool) : Bool :=
  same || (exhaustive && !actual) || (exclusive && actual)

def ioReward (same actual other : Bool) : Bool := if same then actual else other

theorem ioActual (a b : Bool) : ioReward true a b = a := by rfl

theorem ioDistinct (a b : Bool) : ioReward false a b = b := by rfl

theorem ioExist (p q a : Bool) : ioAllowed p q a (!a) = true := by
  cases a <;> simp [ioAllowed]

theorem ioConsistent (p q s a b : Bool) (ok : ioAllowed p q a b)
    (seen : ioUse p q s a) :
    ioReward s a b = (if s then a else !a) := by
  cases p <;> cases q <;> cases s <;> cases a <;> cases b <;>
    simp [ioAllowed, ioUse, ioReward] at *

theorem ioUnknown (p q s a : Bool) (none : ioUse p q s a = false) :
    ioAllowed p q a true ∧ ioAllowed p q a false ∧
    ioReward s a true ≠ ioReward s a false := by
  cases p <;> cases q <;> cases s <;> cases a <;>
    simp [ioAllowed, ioUse, ioReward] at *

theorem ioIff (p q s a : Bool) :
    ioUse p q s a ↔ ∀ b c, ioAllowed p q a b → ioAllowed p q a c →
      ioReward s a b = ioReward s a c := by
  constructor
  · intro use b c h k
    exact (ioConsistent p q s a b h use).trans (ioConsistent p q s a c k use).symm
  · intro fixed
    cases h : ioUse p q s a
    · obtain ⟨x,y,z⟩ := ioUnknown p q s a h
      exact False.elim (z (fixed true false x y))
    · rfl

theorem ioCopied (a b : Bool) (one : ioAllowed true true a b) :
    ioReward false a b ≠ a := by
  cases a <;> cases b <;> simp [ioAllowed,ioReward] at *

theorem ioBoth (a : Bool) :
    ioAllowed false false a a ∧ ioAllowed false false a (!a) := by
  simp [ioAllowed]

theorem ioConflict (a b truth : Bool) (h : a ≠ b) :
    (a = truth ∧ b ≠ truth) ∨ (a ≠ truth ∧ b = truth) := by
  cases a <;> cases b <;> cases truth <;> simp_all

theorem ioMatch (a b truth : Bool) (h : a = b) (one : a = truth ∨ b = truth) :
    a = truth := by simp_all

theorem ioArrival (t j : Int) (received : t = j+4) (early : t < 680) :
    j < 676 ∧ j < t ∧ t < j+5 := by omega

end TFCD
#print axioms TFCD.ioActual
#print axioms TFCD.ioDistinct
#print axioms TFCD.ioExist
#print axioms TFCD.ioConsistent
#print axioms TFCD.ioUnknown
#print axioms TFCD.ioIff
#print axioms TFCD.ioCopied
#print axioms TFCD.ioBoth
#print axioms TFCD.ioConflict
#print axioms TFCD.ioMatch
#print axioms TFCD.ioArrival
