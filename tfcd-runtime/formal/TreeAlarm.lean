import Std

namespace TFCD

-- A tree can be traversed in parent-before-child order. Each subset bit
-- is XORed with a known answer and (except at the root) its parent's
-- corrected label. Both are determined by the already decoded history.
def code (pivot : List Bool → Bool) (seen : List Bool) : List Bool → List Bool
  | [] => []
  | x :: xs => (x ^^ pivot seen) :: code pivot (x :: seen) xs

theorem treeRecover (pivot : List Bool → Bool) (seen : List Bool) :
    Function.Injective (code pivot seen) := by
  intro a
  induction a generalizing seen with
  | nil =>
    intro b h
    cases b <;> simp_all [code]
  | cons x xs ih =>
    intro b h
    cases b with
    | nil => simp [code] at h
    | cons y ys =>
      simp only [code, List.cons.injEq, Bool.xor_left_inj] at h
      obtain ⟨rfl, rest⟩ := h
      exact congrArg (List.cons x) (ih _ rest)

-- Pascal recurrence for all binary edge masks with at most d changes.
def ways : Nat → Nat → Nat
  | 0, _ => 1
  | n+1, 0 => ways n 0
  | n+1, d+1 => ways n (d+1) + ways n d

def words : Nat → Nat → List (List Bool)
  | 0, _ => [[]]
  | n+1, 0 => (words n 0).map (false :: ·)
  | n+1, d+1 => (words n (d+1)).map (false :: ·) ++ (words n d).map (true :: ·)

def book (n d : Nat) :=
  (words n d).map (false :: ·) ++ (words n d).map (true :: ·)

theorem treeBookSize (n d : Nat) : (book n d).length = 2 * ways n d := by
  have h : ∀ i k, (words i k).length = ways i k := by
    intro i
    induction i with
    | zero => simp [words, ways]
    | succ i ih =>
      intro k
      cases k <;> simp [words, ways, ih]
  simp [book, h, Nat.two_mul]

theorem treeIncluded (marks : List Bool) (d : Nat) (few : marks.count true ≤ d) :
    marks ∈ words marks.length d := by
  induction marks generalizing d with
  | nil => simp [words]
  | cons b rest ih =>
    cases b <;> cases d <;> simp at few
    · simpa [words] using (ih 0 (by omega))
    · rename_i k
      simp [words, ih (k+1) few]
    · rename_i k
      simp [words, ih k few]

theorem treeCapacity {α : Type} [DecidableEq α] (a b : List α)
    (distinct : a.Nodup) (within : a ⊆ b) : a.length ≤ b.length := by
  induction a generalizing b with
  | nil => simp
  | cons x xs ih =>
    obtain ⟨absent, rest⟩ := List.nodup_cons.mp distinct
    have hx : x ∈ b := within (by simp)
    have sub : xs ⊆ b.erase x := by
      intro v hv
      have diff : v ≠ x := by
        rintro rfl
        exact absent hv
      exact (List.mem_erase_of_ne diff).mpr (within (by simp [hv]))
    have h := ih _ rest sub
    rw [List.length_erase_of_mem hx] at h
    have hn : b.length > 0 := List.length_pos_of_mem hx
    simp only [List.length_cons]
    omega

theorem treeDistinctCodes (pivot : List Bool → Bool) (xs : List (List Bool))
    (h : xs.Nodup) : (xs.map (code pivot [])).Nodup := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    obtain ⟨absent, rest⟩ := List.nodup_cons.mp h
    refine List.nodup_cons.mpr ⟨?_, ih rest⟩
    intro mem
    obtain ⟨y, hy, eq⟩ := List.mem_map.mp mem
    exact absent (treeRecover pivot [] eq ▸ hy)

theorem treeOneLook (pivot : List Bool → Bool) (n d total : Nat) (masks : List (List Bool))
    (unique : masks.Nodup)
    (safe : ∀ m ∈ masks, ∃ r w, code pivot [] m = r :: w ∧
                              List.length w = n ∧ w.count true ≤ d)
    (tiny : 3200 * (2 * ways n d) ≤ total) :
    3200 * masks.length ≤ total := by
  have inside : masks.map (code pivot []) ⊆ book n d := by
    intro v hv
    obtain ⟨m, hm, rfl⟩ := List.mem_map.mp hv
    obtain ⟨r, w, hw, hn, hd⟩ := safe m hm
    have valid := treeIncluded w d hd
    rw [hn] at valid
    rw [hw]
    cases r <;> simp [book, valid]
  have h := treeCapacity _ _ (treeDistinctCodes pivot masks unique) inside
  rw [List.length_map, treeBookSize] at h
  exact Nat.le_trans (Nat.mul_le_mul_left 3200 h) tiny

-- A single altered bit can be undone by one of the possible repairs.
def repairs (seen : List Bool) : List (List Bool) :=
  match seen with
  | [] => [[]]
  | x :: xs => ((!x) :: xs) :: (repairs xs).map (x :: ·)

theorem treeUnchanged (x : List Bool) : x ∈ repairs x := by
  induction x with
  | nil => simp [repairs]
  | cons a xs ih => simp [repairs, ih]

theorem treeOneRepair (a b : List Bool) (x y : Bool) :
    a ++ x :: b ∈ repairs (a ++ y :: b) := by
  induction a with
  | nil =>
    have h := treeUnchanged b
    cases x <;> cases y <;> simp [repairs, h]
  | cons c cs ih => simp [repairs, ih]

theorem treeCoverage (a b : List Bool) (x y : Bool) (score : List Bool → Nat) (d : Nat)
    (ok : ∀ w ∈ repairs (a ++ y :: b), score w ≤ d) : score (a ++ x :: b) ≤ d :=
  ok _ (treeOneRepair a b x y)

-- Lift the per-subset bound to equally weighted orders under exchangeability.
theorem treeUniformOrders (size flagged each : Nat) (h : 3200 * flagged ≤ size) :
    3200 * (flagged * each) ≤ size * each := by
  rw [← Nat.mul_assoc]
  exact Nat.mul_le_mul_right each h

-- All looks below are on the same finite sample space of complete orders.
theorem treeAnytime (total : Nat) (looks : List (List Nat)) (events : List Nat)
    (tiny : ∀ l ∈ looks, 3200 * l.length ≤ total)
    (limit : looks.length ≤ 160)
    (distinct : events.Nodup)
    (hit : events ⊆ looks.flatten) : 20 * events.length ≤ total := by
  have sumBound : ∀ batches : List (List Nat), (∀ l ∈ batches, 3200 * l.length ≤ total) →
        3200 * batches.flatten.length ≤ batches.length * total := by
    intro bs
    induction bs with
    | nil => simp
    | cons l ls ih =>
      intro bound
      have a := bound l (by simp)
      have b := ih (fun u hu => bound u (by simp [hu]))
      rw [List.flatten_cons, List.length_append, List.length_cons, Nat.add_mul, Nat.one_mul]
      omega
  have a := treeCapacity events looks.flatten distinct hit
  have b := sumBound looks tiny
  have c := Nat.mul_le_mul_right total limit
  omega

end TFCD

#print axioms TFCD.treeRecover
#print axioms TFCD.treeBookSize
#print axioms TFCD.treeIncluded
#print axioms TFCD.treeCapacity
#print axioms TFCD.treeDistinctCodes
#print axioms TFCD.treeOneLook
#print axioms TFCD.treeUnchanged
#print axioms TFCD.treeOneRepair
#print axioms TFCD.treeCoverage
#print axioms TFCD.treeUniformOrders
#print axioms TFCD.treeAnytime
