import Std
namespace TFCD

-- e compares receiver R with fallback H, d compares issued E with R.
-- c bounds the number of future disagreements, not the number already seen.
abbrev dfSafe (e d c : Int) : Prop :=
  d ≥ 0 ∨ (d = -1 ∧ e ≥ c)

abbrev dfTry (e d b c : Int) : Prop :=
  d > 0 ∨ (d = 0 ∧ e+b ≥ c)

theorem dfFloors (e d c : Int) (he : e ≥ -1) (hc : c ≥ 0) (v : dfSafe e d c) :
    d ≥ -1 ∧ d+e ≥ -1 := by
  unfold dfSafe at v
  omega

theorem dfFollow (e d c c' u : Int) (v : dfSafe e d c)
    (h : c'+(-u) ≤ c) : dfSafe (e+u) d c' := by
  unfold dfSafe at *
  omega

-- On a disagreement E=P, the binary winner is either R or P.
theorem dfEither (e d b c : Int) :
    dfTry e d b c ↔ (dfSafe (e+b) (d-1) c ∧ dfSafe (e-b) (d+1) c) := by
  unfold dfTry dfSafe
  omega

theorem dfPost (e b : Int) (h : e ≥ -1) (z : 0 ≤ b) (o : b ≤ 1)
    (live : b=1 → e≥0) : e-b ≥ -1 ∧ e+b ≥ -1 := by omega

theorem dfFirst (e b c : Int) : dfTry e 0 b c ↔ e+b ≥ c := by
  unfold dfTry
  omega

theorem dfDisabled : dfTry 0 0 0 0 ∧ ¬dfTry (-1) 0 0 0 := by decide

theorem dfPair : dfTry 2 0 0 2 ∧ ¬dfTry 2 0 0 3 := by decide

theorem dfObligation (d : Int) (h : d = -1) : d-1 < -1 := by omega

-- Following R on e+1 consecutive adverse disagreements reaches the stopping point.
theorem dfExhaust (e c : Int) (h : 0 ≤ e) (u : e < c) :
    0 < e+1 ∧ e+1 ≤ c ∧ e-(e+1) = -1 ∧ (-1)+(e-(e+1)) < -1 := by omega

theorem dfTrap : ¬dfSafe 0 (-1) 1 ∧ dfSafe 0 (-1) 0 := by decide

theorem dfRelax (e d : Int) (he : e ≥ -1) (hd : d ≥ -1) : d+e ≥ -2 := by omega

theorem dfSharp : (-1 : Int) ≥ -1 ∧ (-1 : Int)+(-1) = -2 := by decide

theorem dfUnknown (e d c : Int) (u : c ≥ e+2) (v : d=0) (b : Int) (hb : b ≤ 1) :
    ¬dfTry e d b c := by
  unfold dfTry
  omega

end TFCD
#print axioms TFCD.dfFloors
#print axioms TFCD.dfFollow
#print axioms TFCD.dfEither
#print axioms TFCD.dfPost
#print axioms TFCD.dfFirst
#print axioms TFCD.dfDisabled
#print axioms TFCD.dfPair
#print axioms TFCD.dfObligation
#print axioms TFCD.dfExhaust
#print axioms TFCD.dfTrap
#print axioms TFCD.dfRelax
#print axioms TFCD.dfSharp
#print axioms TFCD.dfUnknown
