import Std

namespace TFCD

-- Absolute bounds for the signed intermediates in sensor/src/lib.rs.
-- A site whose bit is set stops adding, so its bounds do not grow.
private theorem squareBound (x : Int) {b : Nat} (h : x.natAbs ≤ b) :
    (x*x).natAbs ≤ b*b := by
  rw [Int.natAbs_mul]
  exact Nat.mul_le_mul h h

theorem imuAccumulate (n : Nat) (a b c p x y z : Int)
    (ha : a.natAbs ≤ n * 19968) (hb : b.natAbs ≤ n * 19968)
    (hc : c.natAbs ≤ n * 19968) (hp : p.natAbs ≤ n * 1196163072)
    (hx : x.natAbs ≤ 19968) (hy : y.natAbs ≤ 19968) (hz : z.natAbs ≤ 19968) :
    (a+x).natAbs ≤ (n+1)*19968 ∧ (b+y).natAbs ≤ (n+1)*19968 ∧
    (c+z).natAbs ≤ (n+1)*19968 ∧ (p+(x*x+y*y+z*z)).natAbs ≤ (n+1)*1196163072 := by
  have := Int.natAbs_add_le a x
  have := Int.natAbs_add_le b y
  have := Int.natAbs_add_le c z
  have := squareBound x hx
  have := squareBound y hy
  have := squareBound z hz
  have := Int.natAbs_add_le (x*x) (y*y)
  have := Int.natAbs_add_le (x*x+y*y) (z*z)
  have := Int.natAbs_add_le p (x*x+y*y+z*z)
  omega

theorem imuSafe (n : Nat) (a b c p : Int) (limit : n ≤ 25)
    (ha : a.natAbs ≤ n * 19968) (hb : b.natAbs ≤ n * 19968)
    (hc : c.natAbs ≤ n * 19968) (hp : p.natAbs ≤ n * 1196163072) :
    (n*p).natAbs < 2^63 ∧ (n*p-a*a).natAbs < 2^63 ∧
    (n*p-a*a-b*b).natAbs < 2^63 ∧ (n*p-a*a-b*b-c*c).natAbs < 2^63 ∧
    n*25*128*128 < 2^63 := by
  have na := squareBound a (b := 499200) (by omega)
  have nb := squareBound b (b := 499200) (by omega)
  have nc := squareBound c (b := 499200) (by omega)
  have np : (n*p).natAbs ≤ 25*29904076800 := by
    rw [Int.natAbs_mul]
    apply Nat.mul_le_mul <;> omega
  have := Int.natAbs_sub_le (n*p) (a*a)
  have := Int.natAbs_sub_le (n*p-a*a) (b*b)
  have := Int.natAbs_sub_le (n*p-a*a-b*b) (c*c)
  omega

-- No cut can make a packet complete sooner. left counts the initial
-- partial window. cuts includes discarded frames from that window.
theorem imuComplete (left used cuts : Nat)
    (cap : used + left ≤ 25) (endWindow : used + left - cuts = 25) :
    used + left = 25 ∧ cuts = 0 := by omega

def service (period wait : Nat) (force : Bool) : Nat :=
  if force || period ≤ wait + 1 then 0 else wait + 1

theorem waitBound (period wait : Nat) (force : Bool) (valid : 0 < period) :
    service period wait force < period := by
  simp only [service, Bool.or_eq_true, decide_eq_true_eq]
  split <;> omega

theorem eventSaved (period wait : Nat) : service period wait true = 0 := by
  simp [service]

-- Lists here are ghost histories for the last durable prefix and its pending observations.
-- A step is deterministic given the prior state and an accepted observation.
variable {A V : Type}
structure Delayed (A V : Type) where
  saved : List A
  pending : List A
  disk : V
  current : V

inductive Batch (advance : V → A → V) (initial : V) (period : Nat) :
    Delayed A V → Prop where
  | start : Batch advance initial period ⟨[], [], initial, initial⟩
  | seen {s} (h : Batch advance initial period s) (x : A)
      (room : s.pending.length + 1 < period) :
      Batch advance initial period
        {s with pending := s.pending ++ [x], current := advance s.current x}
  | confirmed {s} (h : Batch advance initial period s) (x : A) :
      Batch advance initial period
        ⟨(s.saved ++ s.pending) ++ [x], [], advance s.current x, advance s.current x⟩
  | finish {s} (h : Batch advance initial period s) :
      Batch advance initial period ⟨s.saved ++ s.pending, [], s.current, s.current⟩

theorem batchInvariant (advance : V → A → V) (initial : V) (period : Nat)
    (valid : 0 < period) {s} (h : Batch advance initial period s) :
    s.disk = s.saved.foldl advance initial ∧
    s.current = s.pending.foldl advance s.disk ∧ s.pending.length < period := by
  induction h with
  | start => simp [valid]
  | seen prev x room ih =>
    obtain ⟨disk, working, _⟩ := ih
    simp [List.foldl_append, disk, working, room]
  | confirmed prev x ih =>
    obtain ⟨disk, working, _⟩ := ih
    simp [List.foldl_append, disk, working, valid]
  | finish prev ih =>
    obtain ⟨disk, working, _⟩ := ih
    simp [List.foldl_append, disk, working, valid]

theorem batchReplay (advance : V → A → V) (initial : V) (period : Nat)
    (valid : 0 < period) {s} (h : Batch advance initial period s) (more : List A) :
    (s.pending ++ more).foldl advance s.disk =
      ((s.saved ++ s.pending) ++ more).foldl advance initial ∧
    s.current = (s.saved ++ s.pending).foldl advance initial := by
  obtain ⟨disk, working, _⟩ := batchInvariant advance initial period valid h
  simp [List.foldl_append, working, disk]

end TFCD

#print axioms TFCD.imuAccumulate
#print axioms TFCD.imuSafe
#print axioms TFCD.imuComplete
#print axioms TFCD.waitBound
#print axioms TFCD.eventSaved
#print axioms TFCD.batchInvariant
#print axioms TFCD.batchReplay
