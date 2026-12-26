import Std
namespace TFCD

theorem ctMature (j t : Nat) (h : j+4 < t) : j+5 ≤ t := by omega

theorem ctFresh (j t : Nat) (h : j+6 ≤ t) (recent : (t-j)*1000000 + 10 ≤ 8000000) :
    t = j+6 ∨ t = j+7 := by omega

theorem ctReaction (j u t : Nat) (paid : u = j+5 ∨ u = j+6)
    (fresh : t = u+6 ∨ t = u+7) : j+11 ≤ t ∧ t ≤ j+13 := by omega

theorem ctRelevant (j t : Nat) (h : j+11 ≤ t ∧ t ≤ j+13)
    (terminal : 42 ≤ t ∧ t ≤ 61) : 29 ≤ j ∧ j ≤ 50 := by omega

theorem ctSeparate (a b : Nat) (h : 22 ≤ a ∧ a < b ∧ b < 62)
    (close : b < a + 20) :
    ∃ start, 22 ≤ start ∧ start ≤ 42 ∧ start ≤ a ∧ b < start + 20 := by
  exact ⟨min a 42, by omega⟩

theorem ctTail (a b c : Nat) (first : 22 ≤ a) (last : c < 62)
    (ab : a+20 ≤ b) (bc : b+20 ≤ c) : False := by omega

theorem ctPacking (a b : Nat) (h : a + 120 ≤ b) :
    a+56 < b-62 := by omega

theorem ctPhase (p : Nat) (h : p < 4) :
    (160+p)%4 = p ∧ (300+p)%4 = p ∧ (420+p)%4 = p ∧ (560+p)%4 = p := by omega

theorem ctMin (a b c d : Nat)
    (h : (9 ≤ a ∧ 10 ≤ b ∧ 7 ≤ c ∧ 8 ≤ d) ∨
         (9 ≤ a ∧ 9 ≤ b ∧ 9 ≤ c ∧ 7 ≤ d) ∨
         (9 ≤ a ∧ 9 ≤ b ∧ 7 ≤ c ∧ 8 ≤ d) ∨
         (7 ≤ a ∧ 10 ≤ b ∧ 8 ≤ c ∧ 9 ≤ d)) :
    33 ≤ a+b+c+d := by omega

theorem ctReject (a b c d base paid : Nat) (needed : 33 ≤ a+b+c+d) (reserve : 217 ≤ base)
    (total : base + a+b+c+d ≤ paid) (cap : paid ≤ 248) : False := by omega

theorem ctMiss (total rescue correct loss : Nat) (size : total = 10)
    (usable : rescue ≤ 2) (budget : loss ≤ 1)
    (partition : correct + loss + rescue = total) : 7 ≤ correct := by omega

theorem ctReplace (sum old new : Int) (harm : new ≤ old) :
    sum + new ≤ sum + old := by omega

theorem ctCharge (cost paid spare : Nat) (h : cost + spare = paid)
    (ticket : 0 < spare) : cost + 1 + (spare - 1) = paid := by omega

theorem ctOld (later hidden earlier : Nat) (room : later+hidden+earlier ≤ 24)
    (actual : Nat) (smaller : actual ≤ hidden) : later+actual+earlier ≤ 24 := by omega

theorem ctWindow (errors kept : Nat) (limit : kept ≤ 2) : errors - 2 ≤ errors - kept := by omega

theorem ctRetain (n extra : Nat) (h : n ≤ 24) :
    24 - n - extra + extra ≥ 24 - n := by omega

theorem ctWarm (n : Nat) (h : n ≤ 184) : 680 - (65 + 2*n) ≥ 247 := by omega

theorem ctPair (a b : Nat) (h : 29 ≤ a ∧ a+20 ≤ b ∧ b ≤ 50) :
    (a = 29 ∧ b = 49) ∨ (a = 29 ∧ b = 50) ∨ (a = 30 ∧ b = 50) := by omega

-- For one or two paid mistakes. Use the same index twice for a single mistake.
def ctHelp (phase a b : Nat) : Nat :=
  ((List.range 20).filter fun s =>
    let t := s + 42
    decide ((t+4-phase)%4 < 2 ∧
      ((a+11 ≤ t ∧ t ≤ a+13) ∨ (b+11 ≤ t ∧ t ≤ b+13)))).length

end TFCD

#print axioms TFCD.ctMature
#print axioms TFCD.ctFresh
#print axioms TFCD.ctReaction
#print axioms TFCD.ctRelevant
#print axioms TFCD.ctSeparate
#print axioms TFCD.ctTail
#print axioms TFCD.ctPacking
#print axioms TFCD.ctPhase
#print axioms TFCD.ctMin
#print axioms TFCD.ctReject
#print axioms TFCD.ctMiss
#print axioms TFCD.ctReplace
#print axioms TFCD.ctCharge
#print axioms TFCD.ctOld
#print axioms TFCD.ctWindow
#print axioms TFCD.ctRetain
#print axioms TFCD.ctWarm
#print axioms TFCD.ctPair
