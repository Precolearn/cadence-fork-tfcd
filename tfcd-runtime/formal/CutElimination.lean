import Std
namespace TFCD

def cutPass (v : Int × Int) : Prop := 0 ≤ v.1 ∧ 0 ≤ v.2
instance (v : Int × Int) : Decidable (cutPass v) := by unfold cutPass; infer_instance

def cutLive (start : Int → Prop) (score : Nat → Int → Int × Int) (n : Nat) (x : Int) : Prop :=
  start x ∧ ∀ j, j < n → cutPass (score j x)

theorem cutPrefix (init : Int → Prop) (s : Nat → Int → Int × Int) (n : Nat) (x : Int) :
    cutLive init s (n+1) x ↔ cutLive init s n x ∧ cutPass (s n x) := by
  constructor
  · rintro ⟨seed, h⟩
    exact ⟨⟨seed, fun j hj => h j (by omega)⟩, h n (by omega)⟩
  · rintro ⟨⟨seed, h⟩, hn⟩
    refine ⟨seed, fun j hj => ?_⟩
    by_cases he : j = n
    · exact he.symm ▸ hn
    exact h j (by omega)

theorem cutNeverRevive (init : Int → Prop) (s : Nat → Int → Int × Int) (m n : Nat)
    (x : Int) (h : m ≤ n) (excluded : ¬ cutLive init s m x) : ¬ cutLive init s n x := by
  rintro ⟨seed, all⟩
  exact excluded ⟨seed, fun i hi => all i (by omega)⟩

theorem cutStop (init : Int → Prop) (s : Nat → Int → Int × Int) (m n : Nat)
    (h : m ≤ n) (none : ∀ x, ¬ cutLive init s m x) : ∀ x, ¬ cutLive init s n x :=
  fun x => cutNeverRevive init s m n x h (none x)

theorem cutVeto (init : Int → Prop) (s : Nat → Int → Int × Int) (i n : Nat)
    (x : Int) (h : i < n) (fail : ¬ cutPass (s i x)) : ¬ cutLive init s n x :=
  fun hx => fail (hx.2 i h)

theorem cutOnlyFinal (init : Int → Prop) (s : Nat → Int → Int × Int) (n : Nat) (x : Int)
    (h : cutLive init s n x) (bad : ¬ cutLive init s (n+1) x) : ¬ cutPass (s n x) :=
  fun hx => bad ((cutPrefix init s n x).mpr ⟨h,hx⟩)

theorem cutIntersection (a b lo hi x : Int) :
    (a ≤ x ∧ x < b) ∧ (lo ≤ x ∧ x < hi) ↔ max a lo ≤ x ∧ x < min b hi := by omega

theorem cutNoRescue (a b : Int) (h : min a b < 0) : ¬ cutPass (a,b) := by
  simp [cutPass]
  omega

theorem cutEdge (a b c d : Int) : a+b + (c-a) + (d-b) = c+d := by omega

theorem cutSwap (a b c d : Int) : a+b + (c-a) + (d-b) = a+b + (d-b) + (c-a) := by omega

theorem cutMasking (x : Int) (h : x > 0) : cutPass (-x+x,0) ∧ ¬ cutPass (-x,0) := by
  simp [cutPass]
  omega

theorem cutEndpoints (a b x : Int) (h : a ≤ x) (hb : x < b) : a ≤ x ∧ x ≤ b-1 := by omega

theorem cutNoCross (a b x : Int) : ¬ (a ≤ x ∧ x < b ∧ b ≤ x) := by omega

end TFCD

#print axioms TFCD.cutPrefix
#print axioms TFCD.cutNeverRevive
#print axioms TFCD.cutStop
#print axioms TFCD.cutVeto
#print axioms TFCD.cutOnlyFinal
#print axioms TFCD.cutIntersection
#print axioms TFCD.cutNoRescue
#print axioms TFCD.cutEdge
#print axioms TFCD.cutSwap
#print axioms TFCD.cutMasking
#print axioms TFCD.cutEndpoints
#print axioms TFCD.cutNoCross
