import Std

namespace TFCD

-- Costs include the two header bytes. The current page is charged first.
def fit (bytes pages : Nat) : List Nat → List Nat
  | [] => []
  | c :: cs =>
    if c + cs.sum ≤ bytes ∧ cs.length < pages then c :: cs else fit bytes pages cs

theorem fitFull (b p : Nat) (xs : List Nat) :
    (fit b p xs).sum ≤ b ∧ (fit b p xs).length ≤ p ∧ ∃ l, xs = l ++ fit b p xs := by
  induction xs with
  | nil => exact ⟨by simp [fit], by simp [fit], [], rfl⟩
  | cons c cs ih =>
    rw [fit]
    split
    · rename_i h
      exact ⟨by simpa using h.1, by simpa using h.2, [], rfl⟩
    · rcases ih with ⟨ok, size, l, h⟩
      exact ⟨ok, size, c :: l, by simp [← h]⟩

theorem fitLongest (b p : Nat) (l r : List Nat)
    (space : r.sum ≤ b) (count : r.length ≤ p) :
    r.length ≤ (fit b p (l ++ r)).length := by
  induction l with
  | nil =>
    cases r with
    | nil => simp
    | cons c cs =>
      simp [fit, show c + cs.sum ≤ b by simpa using space, show cs.length < p by simpa using count]
  | cons c cs ih =>
    rw [List.cons_append, fit]
    split
    · simp only [List.length_cons, List.length_append]
      omega
    · exact ih

-- The last page is always present, with one to 256 events.
theorem fitTails (xs : List Nat) (n last : Nat)
    (s : last ≤ 2562) (size : n ≤ 256) :
    (fit (4096-last) 31 xs).sum + last ≤ 4096 ∧
    (fit (4096-last) 31 xs).length * 256 + n ≤ 8192 := by
  rcases fitFull (4096-last) 31 xs with ⟨a,b,_⟩
  omega

theorem fitRepeat {α : Type} (xs : List α) (m n : Nat) :
    (xs.drop (256*m)).drop (256*n) = xs.drop (256*(m+n)) := by
  rw [List.drop_drop, Nat.mul_add]

theorem fitSingle (n : Nat) (h : n ≤ 256) :
    2 + 9 + 1 + (n-1)*10 ≤ 2562 := by omega

theorem pageFlag (n f : Nat) (size : n ≤ 2560) (kind : f ≤ 2) :
    (n + f * 16384) / 16384 = f ∧ (n + f * 16384) % 16384 = n ∧
    n + f * 16384 < 65536 := by omega

def bestCost (raw deflate codes : Nat) : Nat := min (min raw deflate) codes

theorem sealSmall (raw deflate codes : Nat) :
    bestCost raw deflate codes ≤ raw ∧ bestCost raw deflate codes ≤ deflate ∧
    bestCost raw deflate codes ≤ codes := by
  unfold bestCost
  omega

theorem writeWord (prefixBits chunk width : Nat) (fits : chunk < 2 ^ width) :
    (chunk + prefixBits * 2 ^ width) / (2 ^ width) = prefixBits ∧
    (chunk + prefixBits * 2 ^ width) % (2 ^ width) = chunk := by
  rw [Nat.add_mul_div_right _ _ (Nat.two_pow_pos width), Nat.div_eq_of_lt fits, Nat.zero_add,
      Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt fits]
  exact ⟨rfl, rfl⟩

-- Order k stores v=d+2^k after a prefix of w-k zero bits, where v has w+1 bits.
theorem intervalInverse (d k w : Nat)
    (lo : 2^w ≤ d + 2^k) (hi : d + 2^k < 2^w + 2^w) :
    (d + 2^k - 2^w) < 2^w ∧ 2^w + (d + 2^k - 2^w) - 2^k = d := by omega

theorem prefixLength (k w : Nat) (enough : k ≤ w) :
    w - k + 1 + w = 2 * (w + 1) - 1 - k := by omega

theorem suffixOrdinal (a b d : Nat) (delta : b = a + d + 2) :
    b - a - 2 = d ∧ a + (b - a - 2) + 2 = b := by omega

end TFCD

#print axioms TFCD.fitFull
#print axioms TFCD.fitLongest
#print axioms TFCD.fitTails
#print axioms TFCD.fitRepeat
#print axioms TFCD.fitSingle
#print axioms TFCD.pageFlag
#print axioms TFCD.sealSmall
#print axioms TFCD.writeWord
#print axioms TFCD.intervalInverse
#print axioms TFCD.prefixLength
#print axioms TFCD.suffixOrdinal
