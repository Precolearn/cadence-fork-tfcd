import Std

namespace TFCD

-- Count mismatches on words of equal length. No claim compares different lengths.
def mismatches : List Bool → List Bool → Nat
  | a :: xs, b :: ys => (if a = b then 0 else 1) + mismatches xs ys
  | _, _ => 0

theorem wordSelf (xs : List Bool) : mismatches xs xs = 0 := by
  induction xs <;> simp_all [mismatches]

theorem wordTriangle (x y z : List Bool) (xy : x.length = y.length)
    (yz : y.length = z.length) :
    mismatches x z ≤ mismatches x y + mismatches z y := by
  induction x generalizing y z with
  | nil => simp [mismatches]
  | cons a xs ih =>
    cases y with
    | nil => simp at xy
    | cons b ys =>
      cases z with
      | nil => simp at yz
      | cons c zs =>
        simp only [List.length_cons, Nat.succ.injEq] at xy yz
        have h := ih ys zs xy yz
        cases a <;> cases b <;> cases c <;> simp [mismatches] <;> omega

theorem commonWord (x z : List Bool) (len : x.length = z.length)
    (near : mismatches x z ≤ 2) :
    ∃ y, x.length = y.length ∧ mismatches x y ≤ 1 ∧ mismatches z y ≤ 1 := by
  induction x generalizing z with
  | nil =>
    have h : z = [] := List.eq_nil_of_length_eq_zero len.symm
    subst z
    exact ⟨[], rfl, by decide, by decide⟩
  | cons a xs ih =>
    cases z with
    | nil => simp at len
    | cons b zs =>
      simp only [List.length_cons, Nat.succ.injEq] at len
      by_cases same : a = b
      · subst b
        simp [mismatches] at near
        obtain ⟨ys, length, left, right⟩ := ih zs len near
        exact ⟨a :: ys, by simp [length], by simpa [mismatches], by simpa [mismatches]⟩
      · simp [mismatches, same] at near
        refine ⟨a :: zs, by simp [len], ?_, ?_⟩
        · simp [mismatches]
          omega
        · simp [mismatches, Ne.symm same, wordSelf]

theorem wordSeparation (x z : List Bool) (len : x.length = z.length) :
    (∃ y, x.length = y.length ∧ mismatches x y ≤ 1 ∧ mismatches z y ≤ 1)
      ↔ mismatches x z ≤ 2 := by
  constructor
  · rintro ⟨y, n, hx, hz⟩
    have h := wordTriangle x y z n (n.symm.trans len)
    omega
  · exact commonWord x z len

theorem wordNoDetector (fixed changed : List Bool) (same : fixed.length = changed.length)
    (near : mismatches fixed changed ≤ 2)
    (alarm : List Bool → Bool)
    (quiet : ∀ r, fixed.length = r.length → mismatches fixed r ≤ 1 → alarm r = false) :
    ∃ r, changed.length = r.length ∧ mismatches changed r ≤ 1 ∧ alarm r = false := by
  obtain ⟨r, n, hf, hc⟩ := commonWord fixed changed same near
  exact ⟨r, same.symm.trans n, hc, quiet r n hf⟩

theorem wordExclusion (changed received : List Bool) (fixed : List Bool → Prop)
    (n : changed.length = received.length) (bound : mismatches changed received ≤ 1)
    (far : ∀ x, fixed x → x.length = changed.length → 3 ≤ mismatches x changed) :
    ∀ x, fixed x → x.length = received.length → 2 ≤ mismatches x received := by
  intro x allowed size
  have a := far x allowed (size.trans n.symm)
  have b := wordTriangle x received changed size n.symm
  omega

-- An observer can order the matching as [early₁, late₁, early₂, late₂, ...].
def crossCount : List Bool → Nat
  | x :: y :: rest => (if x = y then 0 else 1) + crossCount rest
  | _ => 0

theorem pairChangeBound (truth seen : List Bool) (n : truth.length = seen.length) :
    crossCount seen ≤ crossCount truth + mismatches truth seen := by
  induction truth using crossCount.induct generalizing seen with
  | case1 a b xs ih =>
    match seen with
    | [] => simp at n
    | [_] => simp at n
    | p :: q :: ys =>
      simp only [List.length_cons, Nat.succ.injEq] at n
      have h := ih ys n
      simp only [crossCount, mismatches]
      split <;> split <;> split <;> split <;> first | omega | grind
  | case2 rest stop =>
    match rest with
    | [] => cases seen <;> simp_all [crossCount]
    | [_] =>
      match seen with
      | [] => simp [crossCount]
      | [_] => simp [crossCount]
      | _ :: _ :: _ => simp at n
    | p :: q :: xs => exact False.elim (stop p q xs rfl)

theorem pairLowerBound (truth seen : List Bool) (n : truth.length = seen.length)
    (one : mismatches truth seen ≤ 1) : crossCount seen - 1 ≤ crossCount truth := by
  have h := pairChangeBound truth seen n
  omega

end TFCD

#print axioms TFCD.wordSelf
#print axioms TFCD.wordTriangle
#print axioms TFCD.commonWord
#print axioms TFCD.wordSeparation
#print axioms TFCD.wordNoDetector
#print axioms TFCD.wordExclusion
#print axioms TFCD.pairChangeBound
#print axioms TFCD.pairLowerBound
