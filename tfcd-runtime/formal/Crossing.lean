import Std

namespace TFCD

variable {X K M : Type}

-- Each entry is a requested button and the complete predicted observation after it.
def fits (f : M → X → K → X) (world : M) (allow : M → K → Prop) :
    X → List (K × X) → Prop
  | _, [] => True
  | x, (k,y) :: tail => allow world k ∧ f world x k = y ∧ fits f world allow y tail

def follow [DecidableEq X] (g : X → K → X) : X → List (K × X) → List (K × X)
  | _, [] => []
  | x, (k,y) :: tail =>
      let z := g x k
      (k,z) :: if z = y then follow g z tail else []

def guarded [DecidableEq X] (g : X → K → X) (goal actual : X) (plan : List (K × X)) :=
  if actual = goal then follow g actual plan else []

theorem mismatchAtStart [DecidableEq X] (g : X → K → X) {goal actual : X}
    (different : actual ≠ goal) (plan : List (K × X)) : guarded g goal actual plan = [] := by
  simp [guarded, different]

theorem limitedWalk [DecidableEq X] (g : X → K → X) (x : X) (plan : List (K × X)) :
    (follow g x plan).length ≤ plan.length := by
  induction plan generalizing x with
  | nil => simp [follow]
  | cons pair tail ih =>
    rcases pair with ⟨k,y⟩
    simp only [follow, List.length_cons, Nat.succ_le_succ_iff]
    split
    · exact ih _
    · simp

theorem boundedByQuota [DecidableEq X] (g : X → K → X) (goal actual : X)
    {n : Nat} {plan : List (K × X)} (small : plan.length ≤ n) :
    (guarded g goal actual plan).length ≤ n := by
  unfold guarded
  split
  · exact Nat.le_trans (limitedWalk _ _ _) small
  · simp

theorem verifiedWalk [DecidableEq X] {f : M → X → K → X} {world : M}
    {allow : M → K → Prop} {x : X} {plan : List (K × X)}
    (valid : fits f world allow x plan) :
    follow (f world) x plan = plan ∧ ∀ p ∈ plan, allow world p.1 := by
  induction plan generalizing x with
  | nil => simp [follow]
  | cons pair tail ih =>
    rcases pair with ⟨k,y⟩
    simp only [fits] at valid
    obtain ⟨permit, equal, rest⟩ := valid
    obtain ⟨done, ok⟩ := ih rest
    constructor
    · simp [follow, equal, done]
    · intro p member
      rcases List.mem_cons.mp member with rfl | later
      · exact permit
      · exact ok p later

theorem commonEffect [DecidableEq X] {f : M → X → K → X} {allow : M → K → Prop}
    {x : X} {plan : List (K × X)} {possible : M → Prop} {world : M}
    (contains : possible world) (accepted : ∀ m, possible m → fits f m allow x plan) :
    guarded (f world) x x plan = plan ∧ ∀ p ∈ plan, allow world p.1 := by
  simpa only [guarded, if_pos rfl] using verifiedWalk (accepted world contains)

def agrees (g : X → K → X) : X → List (K × X) → X → Prop
  | x, [], t => x = t
  | x, (k,y)::tail, t => g x k = y ∧ agrees g y tail t

-- Includes the failed observation in the receipt. No action from the suffix occurs.
theorem stopAtFirstError [DecidableEq X] {g : X → K → X} {x a y : X} {k : K}
    {before : List (K × X)} (correct : agrees g x before a) (failed : g a k ≠ y)
    (after : List (K × X)) :
    follow g x (before ++ (k,y) :: after) = before ++ [(k,g a k)] := by
  induction before generalizing x with
  | nil =>
    simp only [agrees] at correct
    subst x
    simp [follow, failed]
  | cons pair tail ih =>
    rcases pair with ⟨j,b⟩
    simp only [agrees] at correct
    simp [follow, correct.1, ih correct.2]

-- Renaming the concrete states by a one-to-one map preserves the pattern.
def sameShape {Y : Type} {n : Nat} (x : Fin n → X) (y : Fin n → Y) : Prop :=
  ∀ i j, x i = x j ↔ y i = y j

theorem oneToOneTransfer {Y : Type} {n : Nat} (x : Fin n → X) (h : X → Y)
    (inj : ∀ u v, h u = h v → u = v) : sameShape x (fun i => h (x i)) := by
  intro i j
  exact ⟨congrArg h, inj _ _⟩

theorem sharedEnd {g : X → K → X} {x a b : X} {p q : List (K × X)}
    (first : agrees g x p a) (last : agrees g a q b) :
    agrees g x (p ++ q) b := by
  induction p generalizing x with
  | nil =>
    simp only [agrees] at first
    subst x
    exact last
  | cons pair tail ih =>
    rcases pair with ⟨k,y⟩
    simp only [agrees] at first
    exact ⟨first.1, ih first.2⟩

-- Test the two parity tables for each of the three choices of output.
def setGate (out inverse s : Nat) : Nat :=
  let a := s%2
  let b := (s/2)%2
  let c := (s/4)%2
  if out = 0 then (b+c+inverse)%2 + 2*b + 4*c
  else if out = 1 then a + 2*((a+c+inverse)%2) + 4*c
  else a + 2*b + 4*((a+b+inverse)%2)

def flipGate (out inverse s k : Nat) : Nat :=
  let t := s ^^^ (2^k)
  if k = out then t else setGate out inverse t

def simulate (out inverse s : Nat) (p : List (Nat × Nat)) : List Nat :=
  let first := setGate out inverse s
  first :: (guarded (flipGate out inverse) s first p).map Prod.snd

end TFCD

#print axioms TFCD.mismatchAtStart
#print axioms TFCD.limitedWalk
#print axioms TFCD.boundedByQuota
#print axioms TFCD.verifiedWalk
#print axioms TFCD.commonEffect
#print axioms TFCD.stopAtFirstError
#print axioms TFCD.oneToOneTransfer
#print axioms TFCD.sharedEnd
