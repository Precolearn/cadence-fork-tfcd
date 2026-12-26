import Std

namespace TFCD

-- Direct corrections r, verified and pending free wins w and k, free losses l.
def srBalance (r w k l : Int) := r+w-l-k
def srScore (r w k l : Int) := r+w+k-l

theorem srSafety (r w k l : Int) (hk : 0 ≤ k) (h : 0 ≤ srBalance r w k l) :
    0 ≤ srScore r w k l := by unfold srScore; unfold srBalance at h; omega

theorem srDebit (r w k l : Int) (h : 1 ≤ srBalance r w k l) :
    0 ≤ srBalance r w (k+1) l ∧ 0 ≤ srBalance r w k (l+1) := by
  unfold srBalance at *
  omega

theorem srRelease (r w k l : Int) :
    srBalance r (w+1) k l = srBalance r w (k+1) l + 2 := by unfold srBalance; omega

theorem srFallback (r w k l : Int) (h : srBalance r w k l = 0) :
    srBalance r w k (l+1) < 0 := by unfold srBalance at *; omega

theorem srDecompose (h r w l : Int) :
    (h+r+w-l)-(h+r) = w-l := by omega

theorem srSubsidy (r w l : Int) (h : 0 ≤ r+w-l) : l-w ≤ r := by omega

-- Two disjoint kinds of proposals resolved without taking the original proposal.
theorem srCompare (r e w l x y : Int) :
    (r+w-l)-(r-e+w-l+x-y) = e+y-x := by omega

theorem srAll (r e w l : Int) (he : 0 ≤ e) :
    r-e+w-l ≤ r+w-l := by omega

theorem srCap (r e w l x y : Int) (h : e+y < x) :
    r+w-l < r-e+w-l+x-y := by omega

theorem srTruth (a b c : Nat) (h : a+b+c ≤ 1) :
    2 ≤ (1-a)+(1-b)+(1-c) := by omega

theorem srDisputed (a b c : Nat) (h : a+b+c ≤ 1) (mix : a ≠ b) : c=0 := by omega

theorem srAgreed (a b : Nat) (h : a+b ≤ 1) (same : a=b) : a=0 ∧ b=0 := by omega

theorem srCost (q d : Nat) (hd : d ≤ 1 ∧ d ≤ q) :
    2*q+d ≤ 3*q ∧ 2*q+d ≤ 2*q+1 := by omega

theorem srDirect (tickets fixes : Nat) (h : 0 < fixes → fixes+1 ≤ tickets) (cap : tickets ≤ 3) :
    fixes ≤ 2 := by omega

end TFCD
#print axioms TFCD.srSafety
#print axioms TFCD.srDebit
#print axioms TFCD.srRelease
#print axioms TFCD.srFallback
#print axioms TFCD.srDecompose
#print axioms TFCD.srSubsidy
#print axioms TFCD.srCompare
#print axioms TFCD.srAll
#print axioms TFCD.srCap
#print axioms TFCD.srTruth
#print axioms TFCD.srDisputed
#print axioms TFCD.srAgreed
#print axioms TFCD.srCost
#print axioms TFCD.srDirect
