import Std

namespace TFCD

def reviewAnswer (prior a b c : Bool) : Bool :=
  if !prior && a then a else if a == b then a else c

def wrongVerdict (good prior x y z : Bool) : Bool :=
  reviewAnswer prior (good != x) (good != y) (good != z) != good

theorem cleanVerdict (g r : Bool) : wrongVerdict g r false false false = false := by
  cases g <;> cases r <;> decide

theorem missedFirst (g r : Bool) :
    wrongVerdict g r true false false = (!g && !r) := by
  cases g <;> cases r <;> decide

theorem noLaterSingle (g r : Bool) :
    wrongVerdict g r false true false = false ∧
    wrongVerdict g r false false true = false := by
  cases g <;> cases r <;> decide

theorem twiceEnough (g r : Bool) :
    if g || r then wrongVerdict g r true true false = true
    else wrongVerdict g r false true true = true := by
  cases g <;> cases r <;> decide

theorem commonSource (g r flip : Bool) :
    wrongVerdict g r flip flip flip = flip := by
  cases g <;> cases r <;> cases flip <;> decide

theorem monotoneErrors (g r x y z : Bool) :
    (wrongVerdict g r false y z = true → wrongVerdict g r true y z = true) ∧
    (wrongVerdict g r x false z = true → wrongVerdict g r x true z = true) ∧
    (wrongVerdict g r x y false = true → wrongVerdict g r x y true = true) := by
  cases g <;> cases r <;> cases x <;> cases y <;> cases z <;> decide

def errorMass (g r : Bool) (p q : Nat) : Nat :=
  let w := fun (x y z : Bool) => if wrongVerdict g r x y z then (1 : Nat) else 0
  let pair := fun (x y : Bool) => q * w x y false + p * w x y true
  let first := fun (x : Bool) => q * pair x false + p * pair x true
  q * first false + p * first true

theorem weightedVerdict (g r : Bool) (p q : Nat) :
    errorMass g r p q =
    if r then p*p*p + 3*p*p*q
    else if g then p*p*p + 2*p*p*q
    else p*(p+q)*(p+q) + q*p*p := by
  cases g <;> cases r <;> simp [errorMass, wrongVerdict, reviewAnswer] <;> grind

end TFCD

#print axioms TFCD.cleanVerdict
#print axioms TFCD.missedFirst
#print axioms TFCD.noLaterSingle
#print axioms TFCD.twiceEnough
#print axioms TFCD.commonSource
#print axioms TFCD.monotoneErrors
#print axioms TFCD.weightedVerdict
