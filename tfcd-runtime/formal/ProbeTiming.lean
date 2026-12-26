import Std

namespace TFCD

-- Read from the tail. The first two coordinates count visits to each region.
-- The next two are the minima of A-prefix+B-suffix and B-prefix+A-suffix.
def ptCross : List (Nat × Nat) → Nat × Nat × Nat × Nat
  | [] => (0,0,0,0)
  | (x,y) :: rest =>
    let (a,b,l,r) := ptCross rest
    (x+a,y+b,min (y+b) (x+l),min (x+a) (y+r))

def ptMargin (w : List (Nat × Nat)) : Nat :=
  let (_,_,l,r) := ptCross w
  min l r

def ptSide : List (Nat × Nat) → Nat → Nat
  | [], _ => 0
  | (_,y) :: tail, 0 => y + ptSide tail 0
  | (x,_) :: tail, n+1 => x + ptSide tail n

theorem ptTail (w : List (Nat × Nat)) : (ptCross w).2.1 = ptSide w 0 := by
  induction w with
  | nil => rfl
  | cons p tail ih =>
    rcases p with ⟨x,y⟩
    simp [ptCross, ptSide, ih]

theorem ptMin (w : List (Nat × Nat)) (n : Nat) :
    (ptCross w).2.2.1 ≤ ptSide w n := by
  induction w generalizing n with
  | nil => simp [ptCross, ptSide]
  | cons p tail ih =>
    rcases p with ⟨x,y⟩
    cases n with
    | zero =>
      simp only [ptCross, ptSide, ptTail]
      omega
    | succ m =>
      simp only [ptCross, ptSide]
      exact Nat.le_trans (Nat.min_le_right _ _) (by simpa only [Nat.add_le_add_iff_left] using ih m)

theorem ptExists (w : List (Nat × Nat)) :
    ∃ n, n ≤ w.length ∧ (ptCross w).2.2.1 = ptSide w n := by
  induction w with
  | nil => exact ⟨0, by simp, rfl⟩
  | cons p tail ih =>
    rcases p with ⟨x,y⟩
    rcases ih with ⟨n, lim, eq⟩
    by_cases pick : y + ptSide tail 0 ≤ x + ptSide tail n
    · exact ⟨0, by simp, by simp only [ptCross,ptSide,ptTail,eq]; omega⟩
    · exact ⟨n+1, by simp [lim], by simp only [ptCross,ptSide,ptTail,eq]; omega⟩

theorem ptSwap (w : List (Nat × Nat)) :
    ptCross (w.map Prod.swap) =
    ((ptCross w).2.1,(ptCross w).1,(ptCross w).2.2.2,(ptCross w).2.2.1) := by
  induction w with
  | nil => rfl
  | cons p tail ih =>
    rcases p with ⟨x,y⟩
    simp [ptCross,ih]

theorem ptIff (w : List (Nat × Nat)) :
    3 ≤ ptMargin w ↔ (∀ n, 3 ≤ ptSide w n) ∧ (∀ n, 3 ≤ ptSide (w.map Prod.swap) n) := by
  change (3 ≤ min (ptCross w).2.2.1 (ptCross w).2.2.2) ↔ _
  constructor
  · intro h
    constructor
    · intro n
      exact Nat.le_trans (Nat.le_trans h (Nat.min_le_left _ _)) (ptMin w n)
    · intro n
      have v := ptMin (w.map Prod.swap) n
      rw [ptSwap] at v
      exact Nat.le_trans (Nat.le_trans h (Nat.min_le_right _ _)) v
  · rintro ⟨l,r⟩
    obtain ⟨i,_,hi⟩ := ptExists w
    obtain ⟨j,_,hj⟩ := ptExists (w.map Prod.swap)
    rw [ptSwap] at hj
    change (ptCross w).2.2.2 = _ at hj
    rw [hi,hj]
    exact Nat.le_min.mpr ⟨l i,r j⟩

-- The first three receipts determine an old bit despite one damaged clock.
theorem ptMajority (yes faults : Nat) (actual : Bool) (e : faults ≤ 1)
    (h : (if actual then 3-yes else yes) ≤ faults) :
    2 ≤ yes ↔ actual = true := by
  cases actual <;> simp at * <;> omega

theorem ptSeparate (a b delta : Nat) (left : a ≤ 1) (right : b ≤ 1)
    (apart : 3 ≤ delta) : ¬ delta ≤ a+b := by omega

theorem ptSplitErrors (d : Nat) (small : d ≤ 2) :
    ∃ x y : Nat, x ≤ 1 ∧ y ≤ 1 ∧ x+y = d := by
  exact ⟨min d 1,d-min d 1,by omega,by omega,by omega⟩

-- Every admissible five-clock block has >=3 pairs, or 2 pairs and 3 singles.
theorem ptBlock (p s idle : Nat) (size : p+s+idle = 5)
    (shape : 3 ≤ p ∨ (p=2 ∧ s=3)) :
    2 ≤ p ∧ 6 ≤ 2*p+s ∧ 9 ≤ 3*p+s ∧ (0 < idle → 3 ≤ p) := by omega

theorem ptGap (weight outside pair single : Nat)
    (covered : 18*9 ≤ outside) (account : weight = outside + 3*pair + single)
    (short : weight < 164) : pair = 0 ∧ single < 2 := by omega

theorem ptCost (q p : Nat) (blocks : 18*2 ≤ p)
    (density : 18*6 + 6 ≤ q) (missing : q + p < 170 → 18*3 ≤ p) :
    36 ≤ p ∧ 114 ≤ q ∧ (p < 54 → 170 - p ≤ q) := by omega

theorem ptWitness (b : Nat) (limit : b < 18) :
    let p := 3*b + 2*(18-b)
    let q := 6 + 6*b + 7*(18-b) + 2
    p = 36+b ∧ q+p = 170 := by
  dsimp
  omega

end TFCD

#print axioms TFCD.ptTail
#print axioms TFCD.ptMin
#print axioms TFCD.ptExists
#print axioms TFCD.ptSwap
#print axioms TFCD.ptIff
#print axioms TFCD.ptMajority
#print axioms TFCD.ptSeparate
#print axioms TFCD.ptSplitErrors
#print axioms TFCD.ptBlock
#print axioms TFCD.ptGap
#print axioms TFCD.ptCost
#print axioms TFCD.ptWitness
