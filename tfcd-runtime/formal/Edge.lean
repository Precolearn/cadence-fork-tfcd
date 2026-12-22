import Std

namespace TFCD

/-- A pending state uses the sentinel 255 until first confirmed.
    A cut consumes the sample and clears any previous stable value. -/
def localStep (stable seen x : Nat) (cut : Bool) : Nat × Bool :=
  if cut then (255, false)
  else if seen = x ∧ stable ≠ x then (x, true)
  else (stable, false)

def publishCause (n : Nat) (cut changed : Bool) : Nat :=
  if cut then 1 else if changed then 2 else if n + 1 = 12 then 3 else 0

theorem localMeaning (stable seen x : Nat) (cut : Bool) :
    (localStep stable seen x cut).2 = true ↔
    cut = false ∧ seen = x ∧ stable ≠ x := by
  cases cut <;> simp [localStep] <;> split <;> simp_all

theorem localAfterGap (a b x : Nat) (valid : x < 8) :
    localStep (localStep a b x true).1 x x false = (x,true) := by
  simp [localStep, show 255 ≠ x by omega]

theorem localBuffered (n : Nat) (cut changed : Bool) (limit : n < 12)
    (waited : publishCause n cut changed = 0) :
    cut = false ∧ changed = false ∧ n + 1 < 12 := by
  unfold publishCause at waited
  cases cut <;> cases changed <;> simp_all <;> omega

theorem localTrigger (n : Nat) (s u x : Nat) (c : Bool)
    (change : (localStep s u x c).2 = true) :
    publishCause n c (localStep s u x c).2 = 2 := by
  have h := (localMeaning s u x c).mp change
  rw [change, h.1]
  rfl

theorem packetLength (n : Nat) (limit : n ≤ 12) :
    40 ≤ 36 + n * 13 + 4 ∧ 36 + n * 13 + 4 ≤ 196 := by omega

theorem uniquePacketLength (m n : Nat) :
    36 + m * 13 + 4 = 36 + n * 13 + 4 ↔ m = n := by omega

theorem wireBytes (n k : Nat) (some : 0 < n) (bound : k ≤ n + 1) :
    8 + n * 13 + k * 40 < 8 + n * 700 := by omega

theorem orderedFold {α β : Type} (f : α → β → α) (a : α) (groups : List (List β)) :
    groups.foldl (fun acc xs => xs.foldl f acc) a = groups.flatten.foldl f a := by
  induction groups generalizing a with
  | nil => rfl
  | cons head tail ih =>
    simp only [List.foldl_cons, List.flatten_cons, List.foldl_append]
    exact ih _

end TFCD

#print axioms TFCD.localMeaning
#print axioms TFCD.localAfterGap
#print axioms TFCD.localBuffered
#print axioms TFCD.localTrigger
#print axioms TFCD.packetLength
#print axioms TFCD.uniquePacketLength
#print axioms TFCD.wireBytes
#print axioms TFCD.orderedFold
