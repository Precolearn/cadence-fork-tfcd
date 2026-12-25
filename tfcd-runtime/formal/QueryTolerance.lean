import Std

namespace TFCD

/-- On a group where local is perfect, the adversary may invert the one paid answer
    on a fixed disagreement. Other disagreements cannot offset that loss. -/
theorem singleVeto (borrow query : Nat) (other : Int)
    (noUpside : other ≤ 0)
    (safe : 0 ≤ other - (borrow : Int) - (query : Int)) :
    borrow = 0 ∧ query = 0 := by
  omega

/-- Each other successful disagreement adds at most one unit of the common scale.
    Unsuccessful ones can only lower the gain. -/
theorem queryGainCap (scale : Nat) (rows : List (Bool × Int))
    (bounded : ∀ p ∈ rows, p.2 ≤ if p.1 then (scale : Int) else 0) :
    (rows.map Prod.snd).sum ≤ ((rows.filter Prod.fst).length : Int) * (scale : Int) := by
  induction rows with
  | nil => simp
  | cons p tail ih =>
    obtain ⟨ok,v⟩ := p
    have a := bounded (ok,v) (by simp)
    have b := ih (by
      intro q h
      exact bounded q (List.mem_cons_of_mem _ h))
    cases ok <;> simp [Int.add_mul] at a ⊢ <;> omega

/-- Even allowing perfect information away from the excluded key is inadequate. -/
theorem singleShortfall (scale otherHits target : Nat) (gain : Int)
    (positive : 0 < scale) (gap : otherHits < target)
    (upper : gain ≤ (otherHits : Int) * (scale : Int)) :
    gain < (target : Int) * (scale : Int) := by
  have h : otherHits * scale < target * scale := Nat.mul_lt_mul_of_pos_right gap positive
  have k : (otherHits : Int) * (scale : Int) < (target : Int) * (scale : Int) := by
    simpa using (Int.ofNat_lt.mpr h)
  exact Int.lt_of_le_of_lt upper k

end TFCD

#print axioms TFCD.singleVeto
#print axioms TFCD.queryGainCap
#print axioms TFCD.singleShortfall
