import Std

namespace TFCD

-- x is the ordinary tape. alt i x is its single correction at position i.
def pvNeeded {α β : Type} (F : α → β) (alt : Nat → α → α) (x : α) (i : Nat) : Prop :=
    F (alt i x) ≠ F x

def pvCert {α β : Type} (F : α → β) (alt : Nat → α → α) (x : α)
    (asked : Nat → Prop) : Prop :=
    ∃ result, result = F x ∧ ∀ i, ¬ asked i → result = F (alt i x)

theorem pvExact {α β : Type} (F : α → β) (alt : Nat → α → α) (x : α) (q : Nat → Prop) :
    pvCert F alt x q ↔ ∀ i, pvNeeded F alt x i → q i := by
  constructor
  · rintro ⟨result, hr, hc⟩ i hi
    apply Classical.byContradiction
    intro no
    exact hi ((hc i no).symm.trans hr)
  · intro h
    refine ⟨F x, rfl, ?_⟩
    intro i no
    apply Classical.byContradiction
    intro bad
    exact no (h i (Ne.symm bad))

theorem pvMinimal {α β : Type} (F : α → β) (alt : Nat → α → α) (x : α) :
    pvCert F alt x (pvNeeded F alt x) := by
  apply (pvExact F alt x _).mpr
  exact fun _ h => h

theorem pvSymmetric {α β : Type} (F : α → β) (alt : Nat → α → α) (x : α)
    (i : Nat) (flip : alt i (alt i x) = x) :
    pvNeeded F alt x i ↔ pvNeeded F alt (alt i x) i := by
  unfold pvNeeded
  rw [flip]
  exact ne_comm

theorem pvEarlier {α β : Type} (F : α → Nat → β) (alt : Nat → α → α)
    (x : α) (i t : Nat) (past : ∀ j, j < i+5 → F (alt i x) j = F x j)
    (change : F (alt i x) t ≠ F x t) : i+5 ≤ t := by
  apply Classical.byContradiction
  intro early
  exact change (past t (by omega))

theorem pvFirst {α : Type} (a b : Nat → α) (t : Nat)
    (previous : ∀ j, j < t → a j = b j) (now : a t ≠ b t) (u : Nat) :
    (∃ j, j ≤ u ∧ a j ≠ b j) ↔ t ≤ u := by
  constructor
  · rintro ⟨j,hj,diff⟩
    apply Classical.byContradiction
    intro h
    exact diff (previous j (by omega))
  · exact fun h => ⟨t,h,now⟩

theorem pvResume {α : Type} (a b : Nat → α) (t : Nat)
    (previous : ∀ j, j < t → a j = b j) (u : Nat) :
    (if u < t then a u else b u) = b u := by
  split
  · exact previous u (by assumption)
  · rfl

theorem pvAgreed (a b : Nat) (fault : a+b ≤ 1) (same : a=b) : a=b ∧ b=0 := by omega

theorem pvThird (a b c d : Nat) (fault : a+b+c+d ≤ 1) (split : a≠b) :
    a+b=1 ∧ c=0 ∧ d=0 := by omega

def pvWorst (size : Nat) := if size=0 then 0 else size+1

theorem pvRank (cost rank : Nat) (first : 1 ≤ rank) (last : rank ≤ cost) :
    rank+1 ≤ pvWorst cost := by unfold pvWorst; split <;> omega

theorem pvBound (cost n : Nat) (h : cost+5 ≤ n) :
    pvWorst cost ≤ n-4 := by unfold pvWorst; split <;> omega

theorem pvLast (cost : Nat) (h : 0 < cost) : pvWorst cost = cost+1 := by
  unfold pvWorst
  split <;> omega

theorem pvBare (q n : Nat) (h : q+1 ≤ n) : q ≤ n-1 := by omega

end TFCD
#print axioms TFCD.pvExact
#print axioms TFCD.pvMinimal
#print axioms TFCD.pvSymmetric
#print axioms TFCD.pvEarlier
#print axioms TFCD.pvFirst
#print axioms TFCD.pvResume
#print axioms TFCD.pvAgreed
#print axioms TFCD.pvThird
#print axioms TFCD.pvRank
#print axioms TFCD.pvBound
#print axioms TFCD.pvLast
#print axioms TFCD.pvBare
