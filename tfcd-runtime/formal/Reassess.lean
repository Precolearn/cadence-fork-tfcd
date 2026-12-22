import Std

namespace TFCD

-- True indicates that the reported outcome disagrees with this trajectory.
abbrev Signal := Nat → Bool
def fits (a t : Nat) : Prop := a ≤ t ∧ t < a + 3
def bounded (f : Signal) (n : Nat) : Prop :=
  ∃ a b : Nat, ∀ t : Nat, t < n → f t = true → fits a t ∨ fits b t

def separated (f : Signal) (n : Nat) : Prop :=
  ∃ a b c : Nat, a + 3 ≤ b ∧ b + 3 ≤ c ∧ c < n ∧ f a ∧ f b ∧ f c

theorem incompatible (f : Signal) (n : Nat) (h : bounded f n) : ¬separated f n := by
  obtain ⟨a,b,cover⟩ := h
  rintro ⟨x,y,z,hx,hy,hz,fx,fy,fz⟩
  have u := cover x (by omega) fx
  have v := cover y (by omega) fy
  have w := cover z hz fz
  unfold fits at u v w
  omega

inductive Memory
  | clear | first (a : Nat) | second (a b : Nat) | lost

open Memory

def extend (s : Memory) (n : Nat) (x : Bool) : Memory :=
  if x then
    match s with
    | clear => first n
    | first a => if n < a + 3 then s else second a n
    | second _ b => if n < b + 3 then s else lost
    | lost => lost
  else s

def sound (f : Signal) (n : Nat) : Memory → Prop
  | clear => ∀ t, t < n → f t = false
  | first a => a < n ∧ f a ∧ ∀ t, t < n → f t = true → fits a t
  | second a b => a + 3 ≤ b ∧ b < n ∧ f a ∧ f b ∧
                  ∀ t, t < n → f t = true → fits a t ∨ fits b t
  | lost => separated f n

theorem preserved (f : Signal) (n : Nat) (s : Memory) (h : sound f n s) :
    sound f (n+1) (extend s n (f n)) := by
  have casesAt (t : Nat) (le : t < n+1) : t < n ∨ t = n := by omega
  have later (bad : separated f n) : separated f (n+1) := by
    obtain ⟨a,b,c,ha,hb,hc,rest⟩ := bad
    exact ⟨a,b,c,ha,hb,by omega,rest⟩
  cases bit : f n with
  | false =>
    have smaller (t : Nat) (le : t < n+1) (e : f t = true) : t < n := by
      rcases casesAt t le with m | rfl
      · exact m
      · simp [bit] at e
    simp only [extend, Bool.false_eq_true, if_false]
    cases s with
    | clear =>
      intro t lt
      rcases casesAt t lt with m | rfl
      · exact h t m
      · exact bit
    | first a =>
      obtain ⟨l,v,cover⟩ := h
      exact ⟨by omega,v,fun t le e => cover t (smaller t le e) e⟩
    | second a b =>
      obtain ⟨p,l,v,w,cover⟩ := h
      exact ⟨p,by omega,v,w,fun t le e => cover t (smaller t le e) e⟩
    | lost => exact later h
  | true =>
    cases s with
    | clear =>
      refine ⟨by omega,bit,?_⟩
      intro t le e
      rcases casesAt t le with m | rfl
      · simp [h t m] at e
      · unfold fits; omega
    | first a =>
      obtain ⟨l,v,cover⟩ := h
      simp only [extend, if_true]
      split
      · refine ⟨by omega,v,?_⟩
        intro t le e
        rcases casesAt t le with m | rfl
        · exact cover t m e
        · unfold fits; omega
      · refine ⟨by omega,by omega,v,bit,?_⟩
        intro t le e
        rcases casesAt t le with m | rfl
        · exact Or.inl (cover t m e)
        · right; unfold fits; omega
    | second a b =>
      obtain ⟨p,l,v,w,cover⟩ := h
      simp only [extend, if_true]
      split
      · refine ⟨p,by omega,v,w,?_⟩
        intro t le e
        rcases casesAt t le with m | rfl
        · exact cover t m e
        · right; unfold fits; omega
      · exact ⟨a,b,n,p,by omega,by omega,v,w,bit⟩
    | lost => exact later h

-- The seven surviving phases are clean, two/one/zero free steps after
-- the first mismatch, and two/one/zero after the second window opens.
def phase (n : Nat) : Memory → Nat
  | clear => 0
  | first a => if n ≤ a+1 then 1 else if n = a+2 then 2 else 3
  | second _ b => if n ≤ b+1 then 4 else if n = b+2 then 5 else 6
  | lost => 7

def step (p : Nat) (x : Bool) : Nat :=
  match p with
  | 0 => if x then 1 else 0
  | 1 => 2
  | 2 => 3
  | 3 => if x then 4 else 3
  | 4 => 5
  | 5 => 6
  | 6 => if x then 7 else 6
  | _ => 7

theorem project (f : Signal) (n : Nat) (s : Memory) (h : sound f n s) :
    step (phase n s) (f n) = phase (n+1) (extend s n (f n)) := by
  cases s with
  | clear => cases bit : f n <;> simp [phase,extend,step]
  | lost => cases bit : f n <;> rfl
  | first a =>
    obtain ⟨lt,_⟩ := h
    have pos : n = a+1 ∨ n = a+2 ∨ n ≥ a+3 := by omega
    rcases pos with rfl|rfl|e
    · cases bit : f (a+1) <;> simp [extend,phase,step]
    · cases bit : f (a+2) <;> simp [extend,phase,step]
    · have old : phase n (first a) = 3 := by simp only [phase]; split <;> (first | omega | split <;> omega)
      have past : ¬n < a+3 := by omega
      rw [old]
      cases bit : f n
      · change 3 = phase (n+1) (first a)
        simp only [phase]; split <;> (first | omega | split <;> omega)
      · simp [extend,step,past,phase]
  | second a b =>
    obtain ⟨_,lt,_⟩ := h
    have pos : n = b+1 ∨ n = b+2 ∨ n ≥ b+3 := by omega
    rcases pos with rfl|rfl|e
    · cases bit : f (b+1) <;> simp [extend,phase,step]
    · cases bit : f (b+2) <;> simp [extend,phase,step]
    · have old : phase n (second a b) = 6 := by simp only [phase]; split <;> (first | omega | split <;> omega)
      have past : ¬n < b+3 := by omega
      rw [old]
      cases bit : f n
      · change 6 = phase (n+1) (second a b)
        simp only [phase]; split <;> (first | omega | split <;> omega)
      · simp [extend,step,past,phase]

def scan (f : Signal) : Nat → Nat
  | 0 => 0
  | n+1 => step (scan f n) (f n)

theorem witness (f : Signal) (n : Nat) :
    ∃ s, sound f n s ∧ scan f n = phase n s := by
  induction n with
  | zero => exact ⟨clear,by simp [sound],rfl⟩
  | succ n ih =>
    obtain ⟨s,h,eq⟩ := ih
    exact ⟨extend s n (f n),preserved f n s h,by rw [scan,eq,project f n s h]⟩

theorem exactCoverage (f : Signal) (n : Nat) : scan f n ≠ 7 ↔ bounded f n := by
  obtain ⟨s,h,eq⟩ := witness f n
  rw [eq]
  cases s with
  | clear =>
    exact ⟨fun _ => ⟨0,0,fun t le e => by simp [h t le] at e⟩,fun _ => by change 0 ≠ 7; decide⟩
  | first a =>
    obtain ⟨_,_,cover⟩ := h
    exact ⟨fun _ => ⟨a,a,fun t le e => Or.inl (cover t le e)⟩,
           fun _ => by simp only [phase]; split <;> (first | decide | split <;> decide)⟩
  | second a b =>
    obtain ⟨_,_,_,_,cover⟩ := h
    exact ⟨fun _ => ⟨a,b,cover⟩,fun _ => by simp only [phase]; split <;> (first | decide | split <;> decide)⟩
  | lost =>
    exact ⟨fun impossible => False.elim (impossible rfl),
           fun ok => False.elim (incompatible f n ok h)⟩

theorem reliable {Path : Type} (real : Path) (permitted : Path → Prop)
    (errors : Path → Signal) (n : Nat) (direction : Path → Bool) (reply : Bool)
    (legal : permitted real) (noise : bounded (errors real) n)
    (agree : ∀ p, permitted p → scan (errors p) n ≠ 7 → direction p = reply) :
    direction real = reply :=
  agree real legal ((exactCoverage _ _).mpr noise)

theorem postChange (x y : Bool) : ¬(x = y ∧ (!x) = y) := by
  cases x <;> cases y <;> decide

end TFCD

#print axioms TFCD.incompatible
#print axioms TFCD.preserved
#print axioms TFCD.project
#print axioms TFCD.witness
#print axioms TFCD.exactCoverage
#print axioms TFCD.reliable
#print axioms TFCD.postChange
