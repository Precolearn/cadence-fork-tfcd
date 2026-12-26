import Std
namespace TFCD

def atWhen (a b c d : Int) := (a-c)+(b-d)
def atWhat (a b c d : Int) := (a-b)+(c-d)
def atBoth (a b c d : Int) := (a-b)-(c-d)
def atTransfer (home gap : Int) : Nat := if home<0 then 0 else if gap<0 then 2 else 1

theorem atRecover (a b c d : Int) : atWhen a b c d + atWhat a b c d = 2*(a-d) := by
  unfold atWhen atWhat
  omega
theorem atReverse (a b c d : Int) : atWhen d c b a = -atWhen a b c d ∧
    atWhat d c b a = -atWhat a b c d := by
  unfold atWhen atWhat
  omega
theorem atInteraction (a b c d : Int) : atBoth a b c d = (a-c)-(b-d) := by
  unfold atBoth
  omega
theorem atAverage (a b c d : Int) (h : a-c>0) (j : b-d>0) : 0<atWhen a b c d := by
  unfold atWhen
  omega
theorem atMislead : atWhen 0 0 (-1) 1=0 ∧ atBoth 0 0 (-1) 1=2 := by decide
theorem atCancel : atWhen 0 0 1 0= -1 ∧ atWhat 0 0 1 0=1 := by decide
theorem atEntry (p g a b c d : Int) :
    2*((p+a)-(g+d))=2*(p-g)+atWhen a b c d+atWhat a b c d := by
  unfold atWhen atWhat
  omega
theorem atCharge (p q x y : Int) : (x-y)+(p-x)+(y-q)=p-q := by omega
theorem atSame (a b : Int) : atWhen a a b b=2*(a-b) ∧ atWhat a a b b=0 := by
  unfold atWhen atWhat
  omega
theorem atFirst (front back h : Int) (net : front-h≥0) (hand : front-back= -1) :
    back-h=front-h+1 ∧ back-h≥1 := by omega
theorem atGap (front back d : Int) (lead : back=front+1) :
    back+d=front+d+1 := by omega
theorem atLive (front back : Int) (lead : back=front+1) (live : front≥0) : back>0 := by omega
theorem atBlocked (front back : Int) (live : front≥0) (stop : back= -1) : front-back>0 := by omega
theorem atPriority (gap : Int) : atTransfer (-1) gap=0 := by simp [atTransfer]
theorem atSticky (home gap : Int) (h : home<0) : atTransfer home gap=0 := by simp [atTransfer,h]
theorem atFraction : 2*55+(-427:Int)-195=2*(-256) := by decide

end TFCD

#print axioms TFCD.atRecover
#print axioms TFCD.atReverse
#print axioms TFCD.atInteraction
#print axioms TFCD.atAverage
#print axioms TFCD.atMislead
#print axioms TFCD.atCancel
#print axioms TFCD.atEntry
#print axioms TFCD.atCharge
#print axioms TFCD.atSame
#print axioms TFCD.atFirst
#print axioms TFCD.atGap
#print axioms TFCD.atLive
#print axioms TFCD.atBlocked
#print axioms TFCD.atPriority
#print axioms TFCD.atSticky
#print axioms TFCD.atFraction
