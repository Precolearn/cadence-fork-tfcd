import Std

namespace TFCD

-- The first retained event costs one byte, plus its absolute time in the header.
-- `costs` lists only the encoded transitions between consecutive retained events.
-- At a drop the first transition vanishes and the new first event gets the header.
def retain (budget : Nat) : List Nat → List Nat
  | [] => []
  | c :: cs => if c + cs.sum ≤ budget then c :: cs else retain budget cs

theorem retainFeasible (b : Nat) (xs : List Nat) :
    (retain b xs).sum ≤ b ∧ ∃ skipped, xs = skipped ++ retain b xs := by
  induction xs with
  | nil => exact ⟨by simp [retain], [], rfl⟩
  | cons c cs ih =>
    rcases ih with ⟨ok, skipped, eq⟩
    by_cases h : c + cs.sum ≤ b
    · rw [retain, if_pos h]
      exact ⟨by simpa using h, [], rfl⟩
    · rw [retain, if_neg h]
      exact ⟨ok, c :: skipped, by simp [← eq]⟩

theorem retainLongest (b : Nat) (skipped endPart : List Nat) (fits : endPart.sum ≤ b) :
    endPart.length ≤ (retain b (skipped ++ endPart)).length := by
  induction skipped with
  | nil =>
    cases endPart with
    | nil => simp
    | cons c cs => simp [retain, show c + cs.sum ≤ b by simpa using fits]
  | cons c cs ih =>
    rw [List.cons_append, retain]
    split
    · simp only [List.length_cons, List.length_append]
      omega
    · exact ih

theorem retainStreaming (b : Nat) (xs more : List Nat) :
    retain b (retain b xs ++ more) = retain b (xs ++ more) := by
  induction xs with
  | nil => simp [retain]
  | cons c cs ih =>
    by_cases h : c + cs.sum ≤ b
    · have keep : retain b (c :: cs) = c :: cs := by rw [retain, if_pos h]
      rw [keep]
    · have overflow : ¬ c + (cs ++ more).sum ≤ b := by
        rw [List.sum_append]
        omega
      have discard : retain b (c :: cs) = retain b cs := by rw [retain, if_neg h]
      rw [discard, List.cons_append, retain, if_neg overflow]
      exact ih

-- Interpretation after reading a noninitial record as an unsigned natural.
def changeCode (elapsed y : Nat) (first : Bool) : Nat :=
  16 * (elapsed - 2) + (if first then 8 else 0) + y

theorem changeExact (elapsed y : Nat) (first : Bool) (d : 2 ≤ elapsed) (small : y < 8) :
    changeCode elapsed y first / 16 + 2 = elapsed ∧
    changeCode elapsed y first % 8 = y ∧
    (8 ≤ changeCode elapsed y first % 16 ↔ first = true) := by
  cases first <;> simp [changeCode] <;> omega

end TFCD

#print axioms TFCD.retainFeasible
#print axioms TFCD.retainLongest
#print axioms TFCD.retainStreaming
#print axioms TFCD.changeExact
