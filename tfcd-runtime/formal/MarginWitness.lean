import Std
namespace TFCD

abbrev MWBox := Nat × Nat × Nat × Nat
def mwIn (r : MWBox) (m f : Nat) : Prop :=
  r.1 ≤ m ∧ m ≤ r.2.1 ∧ r.2.2.1 ≤ f ∧ f ≤ r.2.2.2
def mwApart (r s : MWBox) : Bool :=
  decide (r.2.1 < s.1 ∨ s.2.1 < r.1 ∨ r.2.2.2 < s.2.2.1 ∨ s.2.2.2 < r.2.2.1)

-- Nonnegative integer ranks. A nonpositive signed vote cannot exceed the
-- minimum threshold, so only the upper test needs a positive rank.
def mwBranch (v a m f : Nat) : Nat :=
  if v ≤ m then 0 else if f ≤ a then 2 else 1

theorem mwNotConflict (v a m f : Nat) (h : v ≤ m) :
    mwBranch v a m f = 0 := by simp [mwBranch,h]
theorem mwPrevent (v a m f : Nat) (h : m < v) (w : a < f) :
    mwBranch v a m f = 1 := by simp [mwBranch,Nat.not_le.mpr h,Nat.not_le.mpr w]
theorem mwPass (v a m f : Nat) (h : m < v) (w : f ≤ a) :
    mwBranch v a m f = 2 := by simp [mwBranch,Nat.not_le.mpr h,w]
theorem mwPinned (v a m f n g : Nat)
    (one : v ≤ m ↔ v ≤ n) (two : m < v → (f ≤ a ↔ g ≤ a)) :
    mwBranch v a m f = mwBranch v a n g := by
  by_cases h : v ≤ m
  · simp [mwBranch,h,one.mp h]
  · have k := mt one.mpr h
    simp [mwBranch,h,k,two (Nat.lt_of_not_ge h)]
theorem mwUpper (v m : Nat) (h : 0 < v) : m < v ↔ m ≤ v-1 := by omega
theorem mwLower (a f : Nat) : a < f ↔ a+1 ≤ f := by omega

-- A step may include its outputs in the state. The hypothesis only
-- requires comparison on the trajectory reached by the first program.
def mwLocked {S E : Type} (p q : S → E → S) (s : S) : List E → Prop
  | [] => True
  | e::tail => p s e = q s e ∧ mwLocked p q (p s e) tail

theorem mwRun {S E : Type} (p q : S → E → S) (s : S) (events : List E)
    (h : mwLocked p q s events) : events.foldl p s = events.foldl q s := by
  induction events generalizing s with
  | nil => rfl
  | cons e tail ih =>
    simp only [mwLocked] at h
    simp only [List.foldl_cons]
    rw [← h.1]
    exact ih (p s e) h.2

theorem mwDisjoint (r s : MWBox) (m f : Nat)
    (h : mwApart r s) (one : mwIn r m f) (two : mwIn s m f) : False := by
  simp [mwApart] at h
  unfold mwIn at one two
  omega
theorem mwAll (rs ss : List MWBox) (m f : Nat)
    (test : rs.all (fun r => ss.all (mwApart r)))
    (one : ∃ r ∈ rs, mwIn r m f) (two : ∃ s ∈ ss, mwIn s m f) : False := by
  obtain ⟨r,hr,a⟩ := one
  obtain ⟨s,hs,b⟩ := two
  simp only [List.all_eq_true] at test
  exact mwDisjoint r s m f (test r hr s hs) a b

-- These constants are also checked at run time against the generated records.
def mwBounds : List MWBox := [
  (4596373779694328218, 4607182418800017408, 4607227454796291113, 4607632778762754458),
  (4596373779694328218, 4605044537470323330, 4607227454796291113, 4607450382977845984),
  (4596373779694328218, 4607182418800017408, 4607450382977845985, 4607632778762754458),
  (4605044537470323331, 4605724635955762127, 4607227454796291113, 4607450382977845952),
  (4605724635955762128, 4607182418800017408, 4607227454796291113, 4607450382977845952),
  (4604681655530672468, 4607182418800017408, 4607450382977845953, 4607450382977845958),
  (4604681655530672468, 4607182418800017408, 4607450382977845959, 4607450382977845984)]

theorem mwCoverage (m f : Nat) (inside : mwIn (4596373779694328218, 4607182418800017408, 4607227454796291113, 4607632778762754458) m f) :
    mwIn (4596373779694328218, 4605044537470323330, 4607227454796291113, 4607450382977845984) m f ∨
    mwIn (4596373779694328218, 4607182418800017408, 4607450382977845985, 4607632778762754458) m f ∨
    mwIn (4605044537470323331, 4605724635955762127, 4607227454796291113, 4607450382977845952) m f ∨
    mwIn (4605724635955762128, 4607182418800017408, 4607227454796291113, 4607450382977845952) m f ∨
    mwIn (4604681655530672468, 4607182418800017408, 4607450382977845953, 4607450382977845958) m f ∨
    mwIn (4604681655530672468, 4607182418800017408, 4607450382977845959, 4607450382977845984) m f := by
  simp only [mwIn] at *
  omega

theorem mwThin : 4607450382977845984 - 4607450382977845953 + 1 = (32 : Nat) := by decide
theorem mwFail (m f : Nat) (r s : List MWBox)
    (inside : mwIn (4596373779694328218, 4607182418800017408, 4607227454796291113, 4607632778762754458) m f)
    (test : r.all (fun a => s.all (mwApart a)))
    (immediate : mwIn (4596373779694328218, 4605044537470323330, 4607227454796291113, 4607450382977845984) m f →
        (∃ a ∈ r, mwIn a m f) ∧ (∃ b ∈ s, mwIn b m f))
    (delayed : ¬ (mwIn (4596373779694328218, 4607182418800017408, 4607450382977845985, 4607632778762754458) m f ∨
                  mwIn (4605044537470323331, 4605724635955762127, 4607227454796291113, 4607450382977845952) m f ∨
                  mwIn (4605724635955762128, 4607182418800017408, 4607227454796291113, 4607450382977845952) m f ∨
                  mwIn (4604681655530672468, 4607182418800017408, 4607450382977845953, 4607450382977845958) m f ∨
                  mwIn (4604681655530672468, 4607182418800017408, 4607450382977845959, 4607450382977845984) m f)) : False := by
  have t := immediate ((mwCoverage m f inside).resolve_right delayed)
  exact mwAll r s m f test t.1 t.2

end TFCD
#print axioms TFCD.mwNotConflict
#print axioms TFCD.mwPrevent
#print axioms TFCD.mwPass
#print axioms TFCD.mwPinned
#print axioms TFCD.mwUpper
#print axioms TFCD.mwLower
#print axioms TFCD.mwRun
#print axioms TFCD.mwDisjoint
#print axioms TFCD.mwAll
#print axioms TFCD.mwCoverage
#print axioms TFCD.mwThin
#print axioms TFCD.mwFail
