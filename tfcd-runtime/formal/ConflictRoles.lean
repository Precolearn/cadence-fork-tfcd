import Std
namespace TFCD

def roleTotal (a b c d e f g h : Int) : Int := a + b + c + d + e + f + g + h
def roleS (a b c d e f g h : Int) : Int := -a + b - c + d - e + f - g + h
def roleI (a b c d e f g h : Int) : Int := -a - b + c + d - e - f + g + h
def roleIS (a b c d e f g h : Int) : Int := a - b - c + d + e - f - g + h
def roleW (a b c d e f g h : Int) : Int := -a - b - c - d + e + f + g + h
def roleWS (a b c d e f g h : Int) : Int := a - b + c - d - e + f - g + h
def roleWI (a b c d e f g h : Int) : Int := a + b - c - d - e - f + g + h
def roleWIS (a b c d e f g h : Int) : Int := -a + b + c - d + e - f - g + h

theorem roleRecoverLLL (a b c d e f g h : Int) :
    8*a = roleTotal a b c d e f g h -
        roleS a b c d e f g h -
        roleI a b c d e f g h +
        roleIS a b c d e f g h -
        roleW a b c d e f g h +
        roleWS a b c d e f g h +
        roleWI a b c d e f g h -
        roleWIS a b c d e f g h := by
  unfold roleTotal roleS roleI roleIS roleW roleWS roleWI roleWIS
  omega

theorem roleRecoverLLH (a b c d e f g h : Int) :
    8*b = roleTotal a b c d e f g h +
        roleS a b c d e f g h -
        roleI a b c d e f g h -
        roleIS a b c d e f g h -
        roleW a b c d e f g h -
        roleWS a b c d e f g h +
        roleWI a b c d e f g h +
        roleWIS a b c d e f g h := by
  unfold roleTotal roleS roleI roleIS roleW roleWS roleWI roleWIS
  omega

theorem roleRecoverLHL (a b c d e f g h : Int) :
    8*c = roleTotal a b c d e f g h -
        roleS a b c d e f g h +
        roleI a b c d e f g h -
        roleIS a b c d e f g h -
        roleW a b c d e f g h +
        roleWS a b c d e f g h -
        roleWI a b c d e f g h +
        roleWIS a b c d e f g h := by
  unfold roleTotal roleS roleI roleIS roleW roleWS roleWI roleWIS
  omega

theorem roleRecoverLHH (a b c d e f g h : Int) :
    8*d = roleTotal a b c d e f g h +
        roleS a b c d e f g h +
        roleI a b c d e f g h +
        roleIS a b c d e f g h -
        roleW a b c d e f g h -
        roleWS a b c d e f g h -
        roleWI a b c d e f g h -
        roleWIS a b c d e f g h := by
  unfold roleTotal roleS roleI roleIS roleW roleWS roleWI roleWIS
  omega

theorem roleRecoverHLL (a b c d e f g h : Int) :
    8*e = roleTotal a b c d e f g h -
        roleS a b c d e f g h -
        roleI a b c d e f g h +
        roleIS a b c d e f g h +
        roleW a b c d e f g h -
        roleWS a b c d e f g h -
        roleWI a b c d e f g h +
        roleWIS a b c d e f g h := by
  unfold roleTotal roleS roleI roleIS roleW roleWS roleWI roleWIS
  omega

theorem roleRecoverHLH (a b c d e f g h : Int) :
    8*f = roleTotal a b c d e f g h +
        roleS a b c d e f g h -
        roleI a b c d e f g h -
        roleIS a b c d e f g h +
        roleW a b c d e f g h +
        roleWS a b c d e f g h -
        roleWI a b c d e f g h -
        roleWIS a b c d e f g h := by
  unfold roleTotal roleS roleI roleIS roleW roleWS roleWI roleWIS
  omega

theorem roleRecoverHHL (a b c d e f g h : Int) :
    8*g = roleTotal a b c d e f g h -
        roleS a b c d e f g h +
        roleI a b c d e f g h -
        roleIS a b c d e f g h +
        roleW a b c d e f g h -
        roleWS a b c d e f g h +
        roleWI a b c d e f g h -
        roleWIS a b c d e f g h := by
  unfold roleTotal roleS roleI roleIS roleW roleWS roleWI roleWIS
  omega

theorem roleRecoverHHH (a b c d e f g h : Int) :
    8*h = roleTotal a b c d e f g h +
        roleS a b c d e f g h +
        roleI a b c d e f g h +
        roleIS a b c d e f g h +
        roleW a b c d e f g h +
        roleWS a b c d e f g h +
        roleWI a b c d e f g h +
        roleWIS a b c d e f g h := by
  unfold roleTotal roleS roleI roleIS roleW roleWS roleWI roleWIS
  omega

theorem roleEdges (a b c d e f g h : Int) :
    roleS a b c d e f g h = (b-a)+(d-c)+(f-e)+(h-g) := by
  unfold roleS
  omega

theorem roleInteraction (a b c d e f g h : Int) :
    roleIS a b c d e f g h = ((d-c)-(b-a)) + ((h-g)-(f-e)) := by
  unfold roleIS
  omega

theorem roleCommon (ff fp pf lf rf : Int) :
    (ff + pf + rf) - (ff + fp + lf) = pf - fp + rf - lf := by omega

theorem roleLost (ff fp pf lf rf : Nat) (h : pf = fp) (r : rf > lf) :
    ff + pf + rf > ff + fp + lf := by omega

theorem roleStrict (x y : Int) (h : x = y) : ¬ x > y := by omega

theorem roleSize : 136 * 20 * 2 * 8 = 43520 ∧ 4*20*2*8 = 1280 := by decide

end TFCD

#print axioms TFCD.roleRecoverLLL
#print axioms TFCD.roleRecoverLLH
#print axioms TFCD.roleRecoverLHL
#print axioms TFCD.roleRecoverLHH
#print axioms TFCD.roleRecoverHLL
#print axioms TFCD.roleRecoverHLH
#print axioms TFCD.roleRecoverHHL
#print axioms TFCD.roleRecoverHHH
#print axioms TFCD.roleEdges
#print axioms TFCD.roleInteraction
#print axioms TFCD.roleCommon
#print axioms TFCD.roleLost
#print axioms TFCD.roleStrict
#print axioms TFCD.roleSize
