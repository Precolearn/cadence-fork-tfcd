import Std
namespace TFCD

-- s, f, z are integer numerators with a common positive denominator d.
-- The updated numerators use denominator 100*d. b uses 65*d.
def qhS (s z : Int) := 97*s+3*z
def qhF (f z : Int) := 35*f+65*z
def qhB (s f : Int) := 65*s-3*f
def qhQuiet (s f d : Int) : Prop := 100*qhB s f < 195*d
instance (s f d : Int) : Decidable (qhQuiet s f d) := by unfold qhQuiet; infer_instance

theorem qhCancel (s f z : Int) :
    qhB (qhS s z) (qhF f z) = 6305*s - 105*f := by
  unfold qhB qhS qhF
  omega

theorem qhSame (s f x y : Int) :
    qhB (qhS s x) (qhF f x) = qhB (qhS s y) (qhF f y) := by
  rw [qhCancel, qhCancel]

theorem qhStart (z : Int) : qhB (qhS 0 z) (qhF 0 z) = 0 := by
  rw [qhCancel]
  decide

theorem qhNonnegative (s f z : Int) (nonneg : 0 ≤ f) (ok : 0 ≤ qhB s f) :
    0 ≤ qhB (qhS s z) (qhF f z) := by
  rw [qhCancel]
  unfold qhB at ok
  omega

theorem qhWide (s z d : Int) (small : 100*s < 3*d) (limit : 100*z ≤ 259*d) :
    100*qhS s z < 1068*d := by
  unfold qhS
  omega

theorem qhOld (s f d : Int) (small : 100*s < 3*d) (nonneg : 0 ≤ f) :
    qhQuiet s f d := by
  unfold qhQuiet qhB
  omega

theorem qhNext (s f z d : Int) (pos : d>0) (small : 100*s < 3*d)
    (nonneg : 0 ≤ f) : qhQuiet (qhS s z) (qhF f z) (100*d) := by
  unfold qhQuiet
  rw [qhCancel]
  omega

theorem qhTwo (d : Int) (s f z : Int) (pos : d>0) (hs : 0 ≤ s)
    (ok : 0 ≤ qhB s f) (conflict : 100*z ≥ 163*d) (w : Int) :
    ¬qhQuiet (qhS (qhS s z) w) (qhF (qhF f z) w) (10000*d) := by
  unfold qhQuiet
  rw [qhCancel]
  unfold qhB at ok
  unfold qhS qhF
  omega

-- Both large uncertainty and a conflict can leave the wide region open.
theorem qhConverse : 100*qhS 4 0 < 1068*100 ∧ 100*4 ≥ 3*100 := by decide
theorem qhHistory : qhQuiet 489 10595 10000 ∧ ¬qhQuiet 489 0 10000 := by decide
theorem qhThreshold : 100*qhS 3 259 = 1068*100 := by decide

end TFCD

#print axioms TFCD.qhCancel
#print axioms TFCD.qhSame
#print axioms TFCD.qhStart
#print axioms TFCD.qhNonnegative
#print axioms TFCD.qhWide
#print axioms TFCD.qhOld
#print axioms TFCD.qhNext
#print axioms TFCD.qhTwo
#print axioms TFCD.qhConverse
#print axioms TFCD.qhHistory
#print axioms TFCD.qhThreshold
