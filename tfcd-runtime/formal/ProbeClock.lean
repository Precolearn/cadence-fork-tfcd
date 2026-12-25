import Std

namespace TFCD

-- For n repeated checks, yes is the number reporting the changed mapping.
def separable (n : Nat) : Prop :=
  ∀ yes : Nat, yes ≤ n → ¬ (yes ≤ 1 ∧ n - yes ≤ 1)

theorem threeRequired (n : Nat) : separable n ↔ 3 ≤ n := by
  constructor
  · intro h
    have witness := h (min n 1) (by omega)
    omega
  · intro h yes hy
    omega

theorem twoWorldsOneTranscript :
    ¬ separable 2 ∧ ¬ separable 1 ∧ ¬ separable 0 := by
  simp [threeRequired]

-- A check sent at j is read after answering at j+4. The last decision is m+23.
theorem probeReceipt (j m : Nat) :
    (m ≤ j ∧ j + 4 < m + 23) ↔ (m ≤ j ∧ j ≤ m + 18) := by
  omega

theorem oddSlotsOnEvenStart (k s : Nat) :
    (2*s ≤ 2*k+1 ∧ 2*k+1+4 < 2*s+23) ↔ (s ≤ k ∧ k < s+9) := by
  omega

theorem probeQuota (a b fresh : Nat) (total : a + b + fresh = 9)
    (left : separable a) (right : separable b) :
    6 ≤ a + b ∧ fresh ≤ 3 := by
  rw [threeRequired] at left right
  omega

-- Every three paid slots of the proposed schedule contain one check of each type.
theorem paidCycle (k : Nat) :
    ((2*k+1) % 6 = 1 ↔ k % 3 = 0) ∧
    ((2*k+1) % 6 = 3 ↔ k % 3 = 1) ∧
    ((2*k+1) % 6 = 5 ↔ k % 3 = 2) := by
  omega

def probeStart (m residue : Nat) : Nat := m + ((residue + 6 - m%6)%6)

theorem denseReceipts (m r : Nat) (hr : r = 1 ∨ r = 3) :
    let j := probeStart m r
    m ≤ j ∧ j < m+6 ∧ j%6 = r ∧ (j+6)%6 = r ∧ (j+12)%6 = r ∧
    j+12+4 < m+22 := by
  dsimp [probeStart]
  omega

-- At a decision t, this is the latest already answered query in the given slot.
def lastProbe (t r : Nat) : Nat := r + 6*((t-5-r)/6)

theorem lastThreeProbes (t m r : Nat) (hr : r = 1 ∨ r = 3) (held : m+22 ≤ t) :
    let j := lastProbe t r
    m+12 ≤ j ∧ j%6 = r ∧ (j-6)%6 = r ∧ (j-12)%6 = r ∧
    j+4 < t ∧ t ≤ j+6+4 := by
  dsimp [lastProbe]
  omega

def faultyBit (answer target : Bool) : Nat := if answer = target then 0 else 1
def majorityProbe (a b c : Bool) : Bool := (a && b) || (a && c) || (b && c)

theorem oneFaultCorrect : ∀ a b c target : Bool,
    faultyBit a target + faultyBit b target + faultyBit c target ≤ 1 →
    majorityProbe a b c = target := by
  decide +kernel

theorem stableProbeCorrect (report : Nat → Bool) (target : Bool)
    (t m r : Nat) (hr : r = 1 ∨ r = 3) (held : m+22 ≤ t)
    (accurate : ∀ j : Nat, m+12 ≤ j → j%6 = r → j+4 < t →
      faultyBit (report (j-12)) target + faultyBit (report (j-6)) target +
      faultyBit (report j) target ≤ 1) :
    let j := lastProbe t r
    majorityProbe (report (j-12)) (report (j-6)) (report j) = target := by
  have timing := lastThreeProbes t m r hr held
  exact oneFaultCorrect _ _ _ _ (accurate _ timing.1 timing.2.1 timing.2.2.2.2.1)

theorem twoFaultsCanFail :
    majorityProbe false false true ≠ true := by
  decide +kernel

end TFCD

#print axioms TFCD.threeRequired
#print axioms TFCD.twoWorldsOneTranscript
#print axioms TFCD.probeReceipt
#print axioms TFCD.oddSlotsOnEvenStart
#print axioms TFCD.probeQuota
#print axioms TFCD.paidCycle
#print axioms TFCD.denseReceipts
#print axioms TFCD.lastThreeProbes
#print axioms TFCD.oneFaultCorrect
#print axioms TFCD.stableProbeCorrect
#print axioms TFCD.twoFaultsCanFail
