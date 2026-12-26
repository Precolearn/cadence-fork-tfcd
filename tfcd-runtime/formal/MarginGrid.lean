import Std
namespace TFCD

def mgRoute (x s f m a : Nat) : Nat :=
  let cut := if s<30 then 200 else m
  if x ≤ cut then 0 else if s<30 ∨ a≤f then 2 else 1

def mgOK (old new revOld revNew miss lost : Nat) : Bool :=
  decide (old+new+revOld+revNew+miss+lost=0)

theorem mgSmall (x s f m a : Nat) (h : s<30) :
    mgRoute x s f m a = mgRoute x s 0 0 0 := by simp [mgRoute,h]
theorem mgStrict (s f m a : Nat) (h : 30≤s) :
    mgRoute m s f m a=0 := by simp [mgRoute,Nat.not_lt.mpr h]
theorem mgEquals (s x m a : Nat) (h : 30≤s) (w : m<x) :
    mgRoute x s a m a=2 := by simp [mgRoute,Nat.not_lt.mpr h,Nat.not_le.mpr w]
theorem mgOff (s f m x a : Nat) (h : 30≤s) (v : x≤m) :
    mgRoute x s f m a=0 := by simp [mgRoute,Nat.not_lt.mpr h,v]
theorem mgLow (s f m x a : Nat) (h : 30≤s) (v : m<x) (j : f<a) :
    mgRoute x s f m a=1 := by
  simp [mgRoute,Nat.not_lt.mpr h,Nat.not_le.mpr v,Nat.not_le.mpr j]
theorem mgHigh (s f m x a : Nat) (h : 30≤s) (v : m<x) (j : a≤f) :
    mgRoute x s f m a=2 := by simp [mgRoute,Nat.not_lt.mpr h,Nat.not_le.mpr v,j]
theorem mgReject (a b c d e f : Nat) (h : 0<d) :
    mgOK a b c d e f=false := by simp [mgOK]; omega
theorem mgDemand (a b c d e f : Nat) (h : mgOK a b c d e f) :
    a=0 ∧ b=0 ∧ c=0 ∧ d=0 ∧ e=0 ∧ f=0 := by simp [mgOK] at h; omega
theorem mgBoundary : mgRoute 601 30 1010 600 1010=2 ∧ mgRoute 601 30 1010 600 1100=1 := by decide
theorem mgWorlds : (72+32)*20*10*2=41600 ∧ 4*20*10*2=1600 := by decide
theorem mgMask : (0:Int)<11981+4967+8803+3940 ∧ mgOK 0 0 17 12 0 0=false := by decide
theorem mgFolds (both a b : Nat) : (both+a)+(both+b)=2*both+a+b := by omega
theorem mgCompare (same fix loss old fresh : Nat) (h : same+fix+loss=old)
    (j : fresh=same+fix+loss) : old=fresh := by omega
theorem mgBoth (v b s r : Int) : (v-b)+(s-r)=(v+s)-(b+r) := by omega

end TFCD

#print axioms TFCD.mgSmall
#print axioms TFCD.mgStrict
#print axioms TFCD.mgEquals
#print axioms TFCD.mgOff
#print axioms TFCD.mgLow
#print axioms TFCD.mgHigh
#print axioms TFCD.mgReject
#print axioms TFCD.mgDemand
#print axioms TFCD.mgBoundary
#print axioms TFCD.mgWorlds
#print axioms TFCD.mgMask
#print axioms TFCD.mgFolds
#print axioms TFCD.mgCompare
#print axioms TFCD.mgBoth
