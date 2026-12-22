import Std

namespace TFCD

structure Running where
  n : Int
  x : Int
  y : Int
  z : Int
  p : Int

abbrev XYZ := Int × Int × Int

def Running.score (a : Running) : Int :=
  a.n*a.p - a.x*a.x - a.y*a.y - a.z*a.z

def Running.push (a : Running) (v : XYZ) : Running :=
  let (x,y,z) := v
  ⟨a.n+1, a.x+x, a.y+y, a.z+z, a.p+x*x+y*y+z*z⟩

private theorem runningSquare (x : Int) : 0 ≤ x*x := by
  by_cases h : 0 ≤ x
  · exact Int.mul_nonneg h h
  · have hn : 0 ≤ -x := by omega
    have := Int.mul_nonneg hn hn
    grind

theorem cutoffIncrement (a : Running) (x y z : Int) :
    let u := a.n*x-a.x
    let v := a.n*y-a.y
    let w := a.n*z-a.z
    a.n*(a.push (x,y,z)).score - (a.n+1)*a.score = u*u+v*v+w*w := by
  simp only [Running.push, Running.score]
  grind

theorem cutoffStep (a : Running) (v : XYZ) (bound : Int)
    (started : 0 < a.n) (hit : a.n * bound ≤ a.score) :
    (a.push v).n * bound ≤ (a.push v).score := by
  obtain ⟨x,y,z⟩ := v
  have hx := runningSquare (a.n*x-a.x)
  have hy := runningSquare (a.n*y-a.y)
  have hz := runningSquare (a.n*z-a.z)
  have h := cutoffIncrement a x y z
  have mono : (a.n+1)*a.score ≤ a.n*(a.push (x,y,z)).score := by omega
  have more : 0 ≤ a.n+1 := by omega
  apply Int.le_of_mul_le_mul_left _ started
  calc
    _ = (a.n+1)*(a.n*bound) := by simp only [Running.push]; grind
    _ ≤ (a.n+1)*a.score := Int.mul_le_mul_of_nonneg_left hit more
    _ ≤ _ := mono

/-- No choice of subsequent vectors can undo a positive result. -/
theorem cutoffTail (a : Running) (vs : List XYZ) (bound : Int)
    (started : 0 < a.n) (hit : a.n * bound ≤ a.score) :
    (vs.foldl Running.push a).n * bound ≤ (vs.foldl Running.push a).score := by
  induction vs generalizing a with
  | nil => exact hit
  | cons v rest ih =>
    rw [List.foldl_cons]
    have next : 0 < (a.push v).n := by
      obtain ⟨x,y,z⟩ := v
      simp only [Running.push]
      omega
    exact ih _ next (cutoffStep a v bound started hit)

/-- v is floor square root of d before the original integer division. -/
theorem cutoffRoot (v d : Nat) (lo : v*v ≤ d) (hi : d < (v+1)*(v+1)) :
    128 ≤ v/25 ↔ 25*25*128*128 ≤ d := by
  rw [Nat.le_div_iff_mul_le (by decide : 0 < 25)]
  constructor
  · intro h
    have := Nat.mul_le_mul h h
    omega
  · intro h
    by_cases ok : 128 * 25 ≤ v
    · exact ok
    have lt : v+1 ≤ 3200 := by omega
    have := Nat.mul_le_mul lt lt
    omega

theorem cutoffComplete (a : Running) (vs : List XYZ) (v d : Nat)
    (started : 0 < a.n) (hit : a.n * (25*128*128) ≤ a.score)
    (finish : (vs.foldl Running.push a).n = 25)
    (value : (vs.foldl Running.push a).score = d)
    (lo : v*v ≤ d) (hi : d < (v+1)*(v+1)) :
    128 ≤ v/25 := by
  have h := cutoffTail a vs _ started hit
  rw [finish,value] at h
  exact (cutoffRoot v d lo hi).mpr (by omega)

#print axioms cutoffIncrement
#print axioms cutoffStep
#print axioms cutoffTail
#print axioms cutoffRoot
#print axioms cutoffComplete

end TFCD
