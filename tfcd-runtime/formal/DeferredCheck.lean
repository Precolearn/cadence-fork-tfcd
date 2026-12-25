import Std

namespace TFCD

-- Balance, still unpaid actions in order, and actual cumulative gain.
inductive PaidRoute : Nat → List Bool → Int → Prop where
  | empty : PaidRoute 0 [] 0
  | clear {c q v} : PaidRoute c q v → PaidRoute (c+1) q (v+1)
  | spend {c q v} (right : Bool) : PaidRoute (c+1) q v →
      PaidRoute c (q ++ [right]) (v + if right then 1 else -1)
  | settle {c q v} : PaidRoute c (true :: q) v → PaidRoute (c+2) q v
  | drop {c q v} (right : Bool) : PaidRoute c (right :: q) v → PaidRoute c q v

def unpaidValue : List Bool → Int
  | [] => 0
  | b :: q => (if b then 2 else 0) + unpaidValue q

theorem deferredSnoc (q : List Bool) (b : Bool) :
    unpaidValue (q ++ [b]) = unpaidValue q + if b then 2 else 0 := by
  induction q with
  | nil => simp [unpaidValue]
  | cons t ts ih => simp [unpaidValue, ih, Int.add_assoc]

theorem deferredAccounts {c q v} (r : PaidRoute c q v) :
    (c : Int) + unpaidValue q ≤ v := by
  induction r with
  | empty => simp [unpaidValue]
  | clear _ h => omega
  | spend b _ h =>
    rw [deferredSnoc]
    cases b <;> simp <;> omega
  | settle _ h =>
    simp [unpaidValue] at h
    omega
  | drop b _ h =>
    cases b <;> simp [unpaidValue] at h <;> omega

theorem deferredSafe {c q v} (r : PaidRoute c q v) : 0 ≤ v := by
  have nonneg (s : List Bool) : 0 ≤ unpaidValue s := by
    induction s with
    | nil => simp [unpaidValue]
    | cons b s ih => cases b <;> simp [unpaidValue] <;> omega
  have := deferredAccounts r
  have := nonneg q
  omega

theorem deferredCertified (win : Bool) (spent votes : Nat)
    (cap : spent + (if win then 0 else votes) ≤ 1)
    (enough : 2 ≤ spent + votes) : win = true := by
  cases win <;> simp_all <;> omega

theorem deferredFalseRefund :
    PaidRoute 0 [false] 0 ∧ (0 : Int) - 1 < 0 := by
  constructor
  · exact PaidRoute.spend false (PaidRoute.clear PaidRoute.empty)
  · decide

def activeRows : List (Bool × Nat) → Nat
  | [] => 0
  | (b, _) :: xs => (if b then 1 else 0) + activeRows xs

def rowScore : List (Bool × Nat) → Nat
  | [] => 0
  | (b, v) :: xs => (if b then v else 0) + rowScore xs

def rowExtra (h : Nat) : List (Bool × Nat) → Nat
  | [] => 0
  | (_, v) :: xs => (v - h) + rowExtra h xs

-- At any cut h, k used paths pay at most k*h plus all the excess over h.
theorem deferredCapacity (xs : List (Bool × Nat)) (h : Nat) :
    rowScore xs ≤ activeRows xs * h + rowExtra h xs := by
  induction xs with
  | nil => simp [rowScore]
  | cons x xs ih =>
    rcases x with ⟨b,v⟩
    cases b <;> simp [rowScore, activeRows, rowExtra, Nat.add_mul] <;> omega

theorem deferredMinimum (xs : List (Bool × Nat)) (k h target : Nat)
    (cut : k*h + rowExtra h xs < target)
    (goal : target ≤ rowScore xs) : k < activeRows xs := by
  apply Nat.lt_of_not_ge
  intro small
  have a := Nat.mul_le_mul_right h small
  have b := deferredCapacity xs h
  omega

end TFCD
#print axioms TFCD.deferredSnoc
#print axioms TFCD.deferredAccounts
#print axioms TFCD.deferredSafe
#print axioms TFCD.deferredCertified
#print axioms TFCD.deferredFalseRefund
#print axioms TFCD.deferredCapacity
#print axioms TFCD.deferredMinimum
