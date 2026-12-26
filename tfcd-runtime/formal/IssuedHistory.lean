import Std
namespace TFCD

def ihRecover (a r : Bool) : Bool := if r then a else !a

def ihEntry (a r : Bool) (w : Int) : Int :=
  let v := if r then w else -w
  if a then v else -v

def ihSum : List (Bool × Bool × Int) → Int
  | [] => 0
  | (a,y,w) :: xs => ihEntry a (a == y) w + ihSum xs

def ihTarget : List (Bool × Bool × Int) → Int
  | [] => 0
  | (_,y,w) :: xs => (if y then w else -w) + ihTarget xs

theorem ihReceipt (a y : Bool) : ihRecover a (a == y) = y := by
  cases a <;> cases y <;> decide

theorem ihRule (a r : Bool) (w : Int) :
    ihEntry a r w = (if ihRecover a r then w else -w) := by
  cases a <;> cases r <;> simp [ihEntry, ihRecover]

theorem ihWeight (a y : Bool) (w : Int) :
    ihEntry a (a == y) w = (if y then w else -w) := by rw [ihRule, ihReceipt]

theorem ihAlternate (a b y : Bool) (w : Int) :
    ihEntry a (a == y) w = ihEntry b (b == y) w := by rw [ihWeight, ihWeight]

theorem ihEqual (xs : List (Bool × Bool × Int)) : ihSum xs = ihTarget xs := by
  induction xs with
  | nil => rfl
  | cons item xs h =>
    rcases item with ⟨a,y,w⟩
    simp [ihSum, ihTarget, ihWeight, h]

theorem ihThreshold (xs : List (Bool × Bool × Int)) :
    0 < ihSum xs ↔ 0 < ihTarget xs := by rw [ihEqual]

theorem ihDishonest (a y : Bool) : ihRecover a (!(a == y)) = !y := by
  cases a <;> cases y <;> decide

theorem ihSafe (d h : Bool) : (if true then h else d) = h := by rfl

theorem ihCompare (g h k : Int) : g - k = (g - h) - (k - h) := by omega

theorem ihSeparate : (-1:Int) ≥ -1 ∧ (1:Int) ≥ -1 ∧ (-1:Int) - 1 < -1 := by decide

end TFCD

#print axioms TFCD.ihReceipt
#print axioms TFCD.ihRule
#print axioms TFCD.ihWeight
#print axioms TFCD.ihAlternate
#print axioms TFCD.ihEqual
#print axioms TFCD.ihThreshold
#print axioms TFCD.ihDishonest
#print axioms TFCD.ihSafe
#print axioms TFCD.ihCompare
#print axioms TFCD.ihSeparate
