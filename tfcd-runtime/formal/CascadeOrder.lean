import Std
namespace TFCD

-- h and d are cumulative differences to the local fallback and to the backup.
-- p and q are signed one-round gains of first and backup relative to the fallback.
def coGain (h d p q : Int) : Int :=
  if h < 0 then 0 else if d < 0 then q else p

theorem coLocal (h d p q : Int) (hh : -1 ≤ h) (hp : -1 ≤ p) (hq : -1 ≤ q) :
    -1 ≤ h + coGain h d p q := by
  unfold coGain
  split <;> first | omega | (split <;> omega)

theorem coBackup (h d p q : Int) (hh : 0 ≤ h) (hd : -1 ≤ d) (hp : -1 ≤ p-q) :
    -1 ≤ d + coGain h d p q - q := by
  unfold coGain
  split <;> first | omega | (split <;> omega)

theorem coFrozen (d p q : Int) :
    (-1) + coGain (-1) d p q = -1 := by simp [coGain]

theorem coHand (h p q : Int) (hh : 0 ≤ h) :
    (-1) + coGain h (-1) p q - q = -1 := by
  simp [coGain, show ¬ h < 0 by omega]

theorem coTie (h d p : Int) (hh : 0 ≤ h) : coGain h d p p = p := by
  simp [coGain, show ¬ h < 0 by omega]

theorem coFirst (h d p q : Int) (hh : 0 ≤ h) (hd : 0 ≤ d) :
    coGain h d p q = p := by simp [coGain, show ¬ h < 0 by omega, show ¬ d < 0 by omega]

theorem coCross (h d p q : Int) (hh : 0 ≤ h) (hd : 0 ≤ d) (hp : -1 ≤ p-q) :
    d + coGain h d p q - q < 0 ↔ d = 0 ∧ p - q = -1 := by
  rw [coFirst h d p q hh hd]
  omega

-- The backup agrees with H at step one, then wins while H loses.
theorem coSimultaneous : coGain 0 0 (-1) 0 = -1 := by decide
theorem coMissed (n : Nat) :
    (-(1:Int) - n) + coGain (-1) (-(1:Int) - n) 0 1 - 1 = -1 - (↑(n+1) : Int) := by
  simp only [coGain, show (-1:Int) < 0 by decide, if_true]
  omega

theorem coOrder : coGain 0 0 (-1) 0 ≠ coGain 0 0 0 (-1) := by decide
theorem coGains (a b h : Int) (ha : 0 ≤ a) (ua : a ≤ 1)
    (hb : 0 ≤ b) (ub : b ≤ 1) : -1 ≤ (a-h)-(b-h) ∧ (a-h)-(b-h) ≤ 1 := by omega

end TFCD

#print axioms TFCD.coLocal
#print axioms TFCD.coBackup
#print axioms TFCD.coFrozen
#print axioms TFCD.coHand
#print axioms TFCD.coTie
#print axioms TFCD.coFirst
#print axioms TFCD.coCross
#print axioms TFCD.coSimultaneous
#print axioms TFCD.coMissed
#print axioms TFCD.coOrder
#print axioms TFCD.coGains
