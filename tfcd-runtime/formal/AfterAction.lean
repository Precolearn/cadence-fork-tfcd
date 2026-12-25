import Std

namespace TFCD

-- Fix visible signals and the random seed. The policy sees the completed bits.
def postNet : (List Bool → Bool) → List Bool → Int
  | _, [] => 0
  | p, bit :: rest =>
      (if p [] then (if bit then 1 else -1) else 0) +
      postNet (fun h => p (bit :: h)) rest

theorem postStart (p : List Bool → Bool) (safe : ∀ b, 0 ≤ postNet p b) :
    p [] = false := by
  have h := safe [false]
  by_cases a : p [] = true
  · simp [postNet, a] at h
  · simpa using a

theorem postClosed (p : List Bool → Bool) (safe : ∀ b, 0 ≤ postNet p b)
    (h : List Bool) : p h = false := by
  induction h generalizing p with
  | nil => exact postStart p safe
  | cons bit tail ih =>
    have first := postStart p safe
    apply ih (fun x => p (bit :: x))
    intro future
    simpa only [postNet, first, Bool.false_eq_true, ↓reduceIte, Int.zero_add] using
      safe (bit :: future)

theorem postEverywhere (p : List Bool → Bool) (safe : ∀ b, 0 ≤ postNet p b)
    (h : List Bool) : postNet p h = 0 := by
  induction h generalizing p with
  | nil => rfl
  | cons bit tail ih =>
    have first := postStart p safe
    have suff : ∀ b, 0 ≤ postNet (fun x => p (bit :: x)) b := by
      intro b
      simpa [postNet, first] using safe (bit :: b)
    simp only [postNet, ih _ suff, first]
    simp

theorem postNeed (x : Int) :
    (∀ d : Int, d = 1 ∨ d = -1 → 0 ≤ x + d) ↔ 1 ≤ x := by
  constructor
  · intro h
    have := h (-1) (Or.inr rfl)
    omega
  · intro h d bound
    omega

theorem postReceipt (choose win : Bool) : ((choose == win) == choose) = win := by
  cases choose <;> cases win <;> decide

theorem postReserve (room actual sure uncertain used : Int)
    (lower : used - room ≤ 2 * sure + 2 * uncertain -
      (if 0 < uncertain then 2 else 0))
    (valid : 0 ≤ uncertain)
    (real : sure ≤ actual)
    (one : sure + uncertain ≤ actual + 1) :
    -room ≤ 2 * actual - used := by
  split at lower <;> omega

theorem postOnlyOne (room : Int) (positive : 0 < room) (actual : Int)
    (unit : actual = 1 ∨ actual = -1) :
    0 ≤ room + actual := by
  omega

theorem postNaive (bad wins : Int) (wrong : bad ≤ 1)
    (nonnegative : 0 ≤ wins) : -2 ≤ wins - 2 * bad := by omega

end TFCD

#print axioms TFCD.postStart
#print axioms TFCD.postClosed
#print axioms TFCD.postEverywhere
#print axioms TFCD.postNeed
#print axioms TFCD.postReceipt
#print axioms TFCD.postReserve
#print axioms TFCD.postOnlyOne
#print axioms TFCD.postNaive
