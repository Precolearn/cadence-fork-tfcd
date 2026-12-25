import Std

namespace TFCD

-- Each entry is one distinct executed loan, with its positive claim and true result.
def credited : List (Bool × Bool) → Nat
  | [] => 0
  | (yes, _) :: xs => (if yes then 1 else 0) + credited xs

def actualWins : List (Bool × Bool) → Nat
  | [] => 0
  | (_, win) :: xs => (if win then 1 else 0) + actualWins xs

def falseWins : List (Bool × Bool) → Nat
  | [] => 0
  | (yes, win) :: xs => (if yes && !win then 1 else 0) + falseWins xs

theorem receiptClaims (xs : List (Bool × Bool)) :
    credited xs ≤ actualWins xs + falseWins xs := by
  induction xs with
  | nil => simp [credited]
  | cons x xs ih =>
    rcases x with ⟨yes,win⟩
    cases yes <;> cases win <;> simp [credited, actualWins, falseWins] <;> omega

-- Available balance, loans, positive claims, and reserved error units.
-- A denied receipt needs no transition. A past positive must be new.
inductive ReceiptBook : Nat → Nat → Nat → Nat → Prop where
  | start : ReceiptBook 0 0 0 0
  | direct {n k r} : ReceiptBook 1 n k r → ReceiptBook 0 (n+1) k r
  | accept {n k r} : ReceiptBook 0 n k r → ReceiptBook 1 (n+1) (k+1) r
  | pair {n k} : ReceiptBook 0 n k 0 → ReceiptBook 1 (n+1) (k+2) 1
  | past {n k} : ReceiptBook 0 n k 0 → ReceiptBook 0 n (k+1) 1

theorem receiptCount {c n k r} (b : ReceiptBook c n k r) :
    c + n + 2*r = 2*k ∧ r ≤ 1 ∧ c ≤ 1 := by
  induction b <;> omega

theorem receiptRoom {c r : Nat} {xs : List (Bool × Bool)}
    (book : ReceiptBook c xs.length (credited xs) r)
    (budget : falseWins xs ≤ r) :
    c + xs.length ≤ 2 * actualWins xs := by
  have := receiptClaims xs
  have := receiptCount book
  omega

theorem receiptPairClose (a b : Bool)
    (h : falseWins [(true,a),(true,b)] ≤ 1) :
    2 ≤ 2 * actualWins [(true,a),(true,b)] := by
  revert h
  cases a <;> cases b <;> decide

theorem receiptUnsafe :
    falseWins [(true,true),(true,false),(true,true),(false,false),(false,false)] = 1 ∧
    2 * actualWins [(true,true),(true,false),(true,true),(false,false),(false,false)] < 5 := by
  decide

-- At zero, an all-positive current report is sufficient after the reserve or a
-- positive past report. Otherwise replace requests the same current fact again.
def replacementChoice (ready reserved past current repeatVote : Bool) : Bool :=
  current && (reserved || (ready && past) || repeatVote)

theorem receiptClean (ready reserved past win : Bool) :
    replacementChoice ready reserved past win win = win := by
  cases win <;> simp [replacementChoice]

def cleanBorrow (live : Bool) : List Bool → List Bool
  | [] => []
  | win :: xs => (live || win) :: cleanBorrow (!live && win) xs

def cleanPaired (live covered : Bool) : List (Bool × Bool × Bool) → List Bool
  | [] => []
  | (win,ready,past) :: xs =>
      let take := replacementChoice ready covered past win win
      (live || take) :: cleanPaired (!live && take)
        (covered || (!live && ready && win && past)) xs

theorem receiptSame (live covered : Bool) (xs : List (Bool × Bool × Bool)) :
    cleanPaired live covered xs = cleanBorrow live (xs.map Prod.fst) := by
  induction xs generalizing live covered with
  | nil => rfl
  | cons x xs ih =>
    rcases x with ⟨w,a,b⟩
    simp [cleanPaired, receiptClean, cleanBorrow, ih]

theorem receiptCost (checks original second old extra freed : Nat)
    (ledger : second + old + freed = original + extra) :
    checks + second + old < checks + original ↔ extra < freed := by
  omega

end TFCD
#print axioms TFCD.receiptClaims
#print axioms TFCD.receiptCount
#print axioms TFCD.receiptRoom
#print axioms TFCD.receiptPairClose
#print axioms TFCD.receiptUnsafe
#print axioms TFCD.receiptClean
#print axioms TFCD.receiptSame
#print axioms TFCD.receiptCost
