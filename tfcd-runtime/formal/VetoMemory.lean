namespace TFCD

-- The marker is scoped to one recipient and one replay.
def vetoNext (previous same accepted : Bool) : Bool :=
  previous || (same && !accepted)

def vetoFree (funded marked : Bool) : Bool := funded && !marked

theorem vetoOff (adequate : Bool) : vetoFree adequate false = adequate := by
  cases adequate <;> decide

theorem vetoRequired (adequate : Bool) : vetoFree adequate true = false := by
  cases adequate <;> decide

theorem vetoSame (old : Bool) : vetoNext old true false = true := by
  cases old <;> decide

theorem vetoOther (old selected : Bool) : vetoNext old false selected = old := by
  cases old <;> cases selected <;> decide

theorem vetoStays (same selected : Bool) : vetoNext true same selected = true := by
  cases same <;> cases selected <;> decide

theorem vetoAccepted (same old : Bool) : vetoNext old same true = old := by
  cases old <;> cases same <;> decide

-- Raw point value before reserving two units for a possible false positive.
def vetoFloor (v : Int) (exposed single : Bool) : Int :=
  v - (if !exposed && single then 2 else 0)

theorem vetoYes (v : Int) (exposed single : Bool) :
    vetoFloor v exposed single - 1 ≤ vetoFloor (v+1) exposed true := by
  cases exposed <;> cases single <;> simp [vetoFloor] <;> omega

theorem vetoNo (v a : Int) (ok : a ≤ v - 1) : a ≤ v := by omega

theorem vetoPrepaid (v a : Int) (exposed single : Bool)
    (room : a ≤ vetoFloor v exposed single - 1) :
    a ≤ vetoFloor (v+1) exposed true :=
  Int.le_trans room (vetoYes v exposed single)

theorem vetoCurrent (shared own : Int) (exposed globalSingle localSingle : Bool)
    (total : 0 ≤ vetoFloor shared exposed globalSingle - 1)
    (personal : -1 ≤ vetoFloor own exposed localSingle - 1) :
    0 ≤ vetoFloor (shared+1) exposed true ∧ -1 ≤ vetoFloor (own+1) exposed true :=
  ⟨vetoPrepaid _ _ _ _ total, vetoPrepaid _ _ _ _ personal⟩

end TFCD
#print axioms TFCD.vetoOff
#print axioms TFCD.vetoRequired
#print axioms TFCD.vetoSame
#print axioms TFCD.vetoOther
#print axioms TFCD.vetoStays
#print axioms TFCD.vetoAccepted
#print axioms TFCD.vetoYes
#print axioms TFCD.vetoNo
#print axioms TFCD.vetoPrepaid
#print axioms TFCD.vetoCurrent
