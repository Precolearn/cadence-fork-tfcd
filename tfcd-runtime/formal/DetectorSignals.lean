import Std
namespace TFCD

-- Source identity may include a tick, immutable vector and due date.
def dsRows {α : Type} (x : List α) (truth act : α → Bool) : List (α × Bool) :=
  x.map fun p => (p, act p != (act p != truth p))

theorem dsDecode (a y : Bool) : (a != (a != y)) = y := by
  cases a <;> cases y <;> decide

theorem dsObserved {α : Type} (x : List α) (truth act : α → Bool) :
    dsRows x truth act = x.map (fun p => (p, truth p)) := by
  simp only [dsRows, dsDecode]

-- Any deterministic mapping of the ordered paid prefix, including a
-- recursive detector and its complete trace, therefore gives the same result.
theorem dsInvariant {α β : Type} (seen : List α) (truth left right : α → Bool)
    (detector : List (α × Bool) → β) :
    detector (dsRows seen truth left) = detector (dsRows seen truth right) := by
  rw [dsObserved, dsObserved]

theorem dsOpposite (a b y : Bool) (h : a ≠ b) :
    (a != y) ≠ (b != y) := by
  cases a <;> cases b <;> cases y <;> simp_all

theorem dsFault (a b f : Bool) (h : a ≠ b) :
    (a != f) ≠ (b != f) := dsOpposite a b f h

theorem dsMaturity (t j : Nat) : j+4 < t ↔ j+5 ≤ t := by omega

theorem dsHidden (full readable long : Nat)
    (valid : readable ≤ full) (limit : full+long ≤ 24) :
    readable+(full-readable)+long ≤ 24 := by omega

theorem dsOneStore (full keep : Nat) (h : 1 ≤ keep ∧ keep ≤ full/2) (cap : full ≤ 24) :
    keep-1 ≤ 11 := by omega

theorem dsThree (a b c : Bool) :
    (if a != b then 1 else 0) + (if b != c then 1 else 0) + (if a != c then 1 else 0)
     = if a == b && b == c then (0 : Nat) else 2 := by
  cases a <;> cases b <;> cases c <;> decide

theorem dsSubstantial (wins losses : Nat) (h : wins+losses < 62) :
    (wins : Int) - losses < 62 := by omega

theorem dsVeto (up down : Nat) (h : up+62 < down) : (up : Int) - down < -62 := by omega

theorem dsRepeated (full short : Nat) (h : 10 ≤ full ∧ full ≤ 24)
    (shrink : short = full / 2) : 5 ≤ short ∧ short ≤ 12 := by omega

end TFCD

#print axioms TFCD.dsDecode
#print axioms TFCD.dsObserved
#print axioms TFCD.dsInvariant
#print axioms TFCD.dsOpposite
#print axioms TFCD.dsFault
#print axioms TFCD.dsMaturity
#print axioms TFCD.dsHidden
#print axioms TFCD.dsOneStore
#print axioms TFCD.dsThree
#print axioms TFCD.dsSubstantial
#print axioms TFCD.dsVeto
#print axioms TFCD.dsRepeated
