import Std

namespace TFCD

-- A borrowed action debits one. Resolved wins add two before the next
-- decision. Previously skipped questions cannot re-enter the live set.
theorem ocSurvives (due t u : Nat) (b c : Int) (gap : t < u)
    (shift : b - 1 ≤ c)
    (hidden : (due : Int) ≤ t + max 0 b) :
    (due : Int) ≤ u + max 0 c := by omega

theorem ocHorizon (n t u : Nat) (b c : Int) (gap : t < u)
    (shift : b - 1 ≤ c) (tail : (n : Int) ≤ t + max 0 b) :
    (n : Int) ≤ u + max 0 c := ocSurvives n t u b c gap shift tail

theorem ocReady (due t : Nat) (b : Int) (urgent : b ≤ 0)
    (waiting : t < due) : (t : Int) + max 0 b < due := by omega

theorem ocSameLoan (b : Int) (v : Nat) (pos : 0 < b) :
    0 < b + 2*v := by omega

theorem ocNotUrgent (b c : Int) (v : Nat) (pos : 0 < b)
    (defer : v = 1 ∨ b ≥ 2) (settled : b + 2*v - 1 ≤ c) : 0 < c := by omega

-- One unit carried forward, or a split indicating that later new
-- questions cost only one. A split on a precheck may wait one dispute.
theorem ocPeak (prior fresh : Nat)
    (path : (prior = 0 ∧ fresh ≤ 3) ∨
            (prior = 1 ∧ fresh ≤ 2) ∨
            (prior = 2 ∧ fresh ≤ 1)) : prior + fresh ≤ 3 := by omega

theorem ocSimple (a b truth : Bool) (agree : a = b)
    (one : a = truth ∨ b = truth) : a = truth := by cases one <;> simp_all

theorem ocDecider (a b c truth : Bool) (split : a ≠ b)
    (one : (a = truth ∧ b = truth) ∨ (a = truth ∧ c = truth) ∨
           (b = truth ∧ c = truth)) : c = truth := by
  rcases one with ⟨x,y⟩ | ⟨_,z⟩ | ⟨_,z⟩
  · exact (split (x.trans y.symm)).elim
  · exact z
  · exact z

theorem ocPrefix (paid questions extras bill more wrong : Nat)
    (old : paid ≤ 2*questions + extras)
    (item : bill ≤ 2*more + wrong) :
    paid+bill ≤ 2*(questions+more) + (extras+wrong) := by omega

def ocBills (rows : List (Nat × Nat)) : Nat :=
  (rows.map Prod.fst).sum

def ocSplits (rows : List (Nat × Nat)) : Nat :=
  (rows.map Prod.snd).sum

theorem ocAdd (rows : List (Nat × Nat))
    (bound : ∀ r ∈ rows, r.1 ≤ 2 + r.2) :
    ocBills rows ≤ 2 * rows.length + ocSplits rows := by
  induction rows with
  | nil => simp [ocBills,ocSplits]
  | cons r xs ih =>
    have prior := ih (fun x hx => bound x (by simp [hx]))
    have item := bound r (by simp)
    unfold ocBills ocSplits at *
    simp only [List.map_cons,List.sum_cons,List.length_cons]
    omega

theorem ocLimit (rows : List (Nat × Nat)) (k : Nat)
    (bound : ∀ r ∈ rows, r.1 ≤ 2 + r.2) (budget : ocSplits rows ≤ k) :
    ocBills rows ≤ 2*rows.length + k := by
  have h := ocAdd rows bound
  omega

theorem ocSplitNeeded : ∃ a b : Bool, a ≠ b ∧
    (a = true ∨ b = true) ∧ (a = false ∨ b = false) := by
  exact ⟨true,false,by decide⟩

end TFCD
#print axioms TFCD.ocSurvives
#print axioms TFCD.ocHorizon
#print axioms TFCD.ocReady
#print axioms TFCD.ocSameLoan
#print axioms TFCD.ocNotUrgent
#print axioms TFCD.ocPeak
#print axioms TFCD.ocSimple
#print axioms TFCD.ocDecider
#print axioms TFCD.ocPrefix
#print axioms TFCD.ocAdd
#print axioms TFCD.ocLimit
#print axioms TFCD.ocSplitNeeded
