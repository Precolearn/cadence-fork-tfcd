import Std

namespace TFCD

theorem moSplit (a b c d : Int) : a+b+c+d-b-c-d=a := by omega

theorem moFirst (wins losses : Int) :
    (1+2*wins)-(wins+losses) = 1+wins-losses := by omega

theorem moGuard (w l u : Int) (h : 1+w-l-u ≥ 0) (hu : u ≥ 0) : 0 ≤ 1+w-l := by omega

theorem moLocked (r h : Int) (a : r=h-1) : r-h = -1 := by omega

theorem moBridge (full₀ full₁ keep₀ keep₁ short₀ short₁ : Int) :
    full₁-full₀ = ((full₁-keep₁)-(full₀-keep₀)) +
      ((keep₁-short₁)-(keep₀-short₀)) + (short₁-short₀) := by omega

theorem moContrast (p q r s : Int) : (s-r)-(q-p)=(s-q)-(r-p) := by omega

def moShare (p a b c d e f g h i j k l m n q : Int) :=
  6*(a-p)+2*(d-b)+2*(e-c)+2*(f-g)+2*(h-i)+2*(j-k)+2*(l-m)+6*(q-n)

theorem moWeights : (6+2+2+2+2+2+2+6 : Nat)=24 := by decide

theorem moEnd (p a b c d e f g h i j k l m n q : Int) :
    moShare p a b d c e g f i h k j m l n q +
    moShare p b a d c f g e j h k i n l m q +
    moShare p d a b e f g c l h m i n j k q +
    moShare p h a b i j k c l d m e n f g q =
    24*(q-p) := by
  unfold moShare
  omega

theorem moClock (j t : Nat) (lo : t < j+5) : t-j ≤ 4 := by omega

theorem moFrozen (w l h h' : Int) (same : h=h') :
    (h+w-l)-h' = w-l := by omega

end TFCD
#print axioms TFCD.moSplit
#print axioms TFCD.moFirst
#print axioms TFCD.moGuard
#print axioms TFCD.moLocked
#print axioms TFCD.moBridge
#print axioms TFCD.moContrast
#print axioms TFCD.moWeights
#print axioms TFCD.moEnd
#print axioms TFCD.moClock
#print axioms TFCD.moFrozen
