import Std

namespace TFCD

-- With at most one wrong ballot, h positive votes out of n may be
-- consistent with either truth. The first robust decision must separate them.
def esConsistent (n h : Int) (c : Bool) : Prop :=
  0 ≤ h ∧ h ≤ n ∧ (if c then n-h else h) ≤ 1

def esCanDecide (n h : Int) : Prop :=
  0 ≤ h ∧ h ≤ n ∧ ∃ answer : Bool, ∀ c, esConsistent n h c → answer = c

theorem esSeparate (n h : Int) (obs : 0 ≤ h ∧ h ≤ n) :
    esCanDecide n h ↔ h ≥ 2 ∨ n-h ≥ 2 := by
  unfold esCanDecide esConsistent
  constructor
  · intro ⟨_, _, answer, valid⟩
    apply Classical.byContradiction
    intro contra
    have t := valid true (by simp <;> omega)
    have f := valid false (by simp <;> omega)
    simp [t] at f
  · intro p
    refine ⟨obs.1, obs.2, ?_⟩
    by_cases high : h ≥ 2
    · exact ⟨true,by intro c ok; cases c <;> simp_all <;> omega⟩
    · exact ⟨false,by intro c ok; cases c <;> simp_all <;> omega⟩

theorem esShort (n h : Int) (obs : 0 ≤ h ∧ h ≤ n) (early : n < 2) :
    ¬ esCanDecide n h := by
  rw [esSeparate n h obs]
  omega

theorem esTie : esConsistent 2 1 false ∧ esConsistent 2 1 true ∧ ¬ esCanDecide 2 1 := by
  rw [esSeparate 2 1 (by omega)]
  simp [esConsistent]

theorem esMajority (h : Int) (c : Bool) (obs : esConsistent 3 h c) :
    (h ≥ 2 ↔ c = true) := by
  cases c <;> simp [esConsistent] at * <;> omega

theorem esOdds (first remaining total g : Int)
    (miss : first ≤ 0) (future : remaining ≤ total-1)
    (target : g ≤ first+remaining) : g ≤ total-1 := by omega

theorem esForced (capacity goal hits rest : Int)
    (critical : capacity-goal < hits) (no : rest ≤ capacity-hits) :
    rest < goal := by omega

def esExtra (cost y : Int) : Int := max 0 (cost + 2*(1-y) - 3)

theorem esCharge (cost y : Int) :
    3 + esExtra cost y = max 3 (cost+2*(1-y)) := by
  unfold esExtra
  omega

theorem esPositive (cost y : Int) (h : 3 ≤ cost ∧ 0 ≤ y ∧ y ≤ 1) :
    esExtra cost y = cost-1-2*y := by
  unfold esExtra
  omega

theorem esPaired (g late early : Int) (h : g ≤ early+late ∧ late < g) :
    0 < early ∧ g-late ≤ early := by omega

theorem esMonotone (a b i j : Int) (h : i ≤ a ∧ j ≤ b) :
    i+j ≤ a+b := by omega

theorem esRefine (a b i j : Int) :
    min a i + min b j ≤ min (a+b) (i+j) := by omega

end TFCD
#print axioms TFCD.esSeparate
#print axioms TFCD.esShort
#print axioms TFCD.esTie
#print axioms TFCD.esMajority
#print axioms TFCD.esOdds
#print axioms TFCD.esForced
#print axioms TFCD.esCharge
#print axioms TFCD.esPositive
#print axioms TFCD.esPaired
#print axioms TFCD.esMonotone
#print axioms TFCD.esRefine
