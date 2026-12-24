import PostingsKernel.Retrieval

/-! Ordered path lookup during a build, followed by a map when a swap
    removal can disturb the order. Assume path comparison is a total order. -/
namespace Retrieval.Registry

variable {Key Id : Type} [LinearOrder Key]

theorem append (front : List Key) (last next : Key)
    (sorted : (front ++ [last]).Pairwise (· < ·)) (after : last < next) :
    next ∉ front ++ [last] ∧ ((front ++ [last]) ++ [next]).Pairwise (· < ·) := by
  have bound : ∀ x ∈ front ++ [last], x < next := by
    intro x member
    rcases List.mem_append.mp member with earlier | final
    · exact lt_trans ((List.pairwise_append.mp sorted).2.2 x earlier last (by simp)) after
    · have : x = last := by simpa using final
      exact this ▸ after
  refine ⟨fun h => (lt_irrefl next) (bound next h), ?_⟩
  rw [List.pairwise_append]
  exact ⟨sorted, by simp, fun x hx y hy => by
    have : y = next := by simpa using hy
    exact this.symm ▸ bound x hx⟩

/-- Each comparison in a binary search may discard the opposite half. -/
theorem split (left right : List Key) (mid q : Key)
    (sorted : (left ++ mid :: right).Pairwise (· < ·)) :
    q ∈ left ++ mid :: right ↔
      if q < mid then q ∈ left else if mid < q then q ∈ right else True := by
  have bounds := List.pairwise_append.mp sorted
  have after := (List.pairwise_cons.mp bounds.2.1).1
  rcases lt_trichotomy q mid with lt | eq | gt
  · have miss : q ∉ right := fun h => (not_lt.mpr lt.le) (after q h)
    simp [lt, lt.ne, miss]
  · simp [eq]
  · have miss : q ∉ left := fun h =>
      (not_lt.mpr gt.le) (bounds.2.2 q h mid (by simp))
    simp [miss, gt, not_lt.mpr gt.le, gt.ne']

/-- Reordering the survivors after removing one unique key preserves
    every entry of the materialized path map with just that key erased. -/
theorem erase (before after : List (Key × Id)) (key : Key) (id : Id)
    (dict : Key → Option Id) (correct : ∀ p i, dict p = some i ↔ (p, i) ∈ before)
    (perm : before.Perm ((key, id) :: after))
    (unique : ∀ i, (key, i) ∉ after) (p : Key) (i : Id) :
    (if p = key then none else dict p) = some i ↔ (p, i) ∈ after := by
  by_cases same : p = key
  · simp [same, unique]
  · rw [ite_eq_right same, correct, perm.mem_iff]
    simp [same]

omit [LinearOrder Key] in
/-- Store fingerprints by stable document ID. A validated registry has
    unique paths and unique IDs. No assumption about dense IDs is needed. -/
theorem fingerprint {Digest : Type} (rows : List (Key × Id × Digest))
    (path : Key) (id : Id) (query : Digest)
    (byPath : ∀ i h, (path, i, h) ∈ rows → i = id)
    (byId : ∀ p h, (p, id, h) ∈ rows → p = path) :
    (path, query) ∈ rows.map (fun r => (r.1, r.2.2)) ↔
    (id, query) ∈ rows.map Prod.snd := by
  constructor
  · intro hit
    obtain ⟨⟨p,i,h⟩, member, eq⟩ := List.mem_map.mp hit
    simp only [Prod.mk.injEq] at eq
    obtain ⟨rfl,rfl⟩ := eq
    exact List.mem_map.mpr ⟨(p,i,h), member, by simp [byPath i h member]⟩
  · intro hit
    obtain ⟨⟨p,i,h⟩, member, eq⟩ := List.mem_map.mp hit
    simp only [Prod.mk.injEq] at eq
    obtain ⟨rfl,rfl⟩ := eq
    exact List.mem_map.mpr ⟨(p,i,h), member, by simp [byId p h member]⟩

end Retrieval.Registry

namespace Retrieval.TermRows

variable {Word : Type} [DecidableEq Word]

def observe (rows : List Word) (term : Word) : List Word :=
  if term ∈ rows then rows else rows ++ [term]

/-- Restricting the input to the requested vocabulary before assigning
    rows preserves the relative order of every retained row. This holds
    for any repeated terms and for any order of the query dictionary. -/
theorem filtered_rows (keep : Word → Bool) (stream rows : List Word) :
    (stream.foldl observe rows).filter keep =
      (stream.filter keep).foldl observe (rows.filter keep) := by
  induction stream generalizing rows with
  | nil => rfl
  | cons key rest ih =>
    rw [List.foldl_cons, ih]
    by_cases requested : keep key <;> by_cases prior : key ∈ rows <;>
      simp [observe, requested, prior]

end Retrieval.TermRows

namespace Retrieval.Registry

/-- IDs need not be dense. It suffices to reject displaced records that
    collide with a natural slot or with another displaced record. -/
theorem bulk_unique {n : ℕ} (id : Fin n → ℕ) :
    Function.Injective id ↔
      (∀ i j, id i ≠ i.val → id i = j.val → id j ≠ j.val) ∧
      (∀ i j, id i ≠ i.val → id j ≠ j.val → id i = id j → i = j) := by
  constructor
  · intro unique
    refine ⟨?_, fun _ _ _ _ same => unique same⟩
    intro i j displaced atSlot natural
    have eq := unique (atSlot.trans natural.symm)
    exact displaced (eq ▸ natural)
  · rintro ⟨natural, moved⟩ i j eq
    by_cases hi : id i = i.val
    · by_cases hj : id j = j.val
      · exact Fin.ext (hi.symm.trans (eq.trans hj))
      · exact (natural j i hj (eq.symm.trans hi) hi).elim
    · by_cases hj : id j = j.val
      · exact (natural i j hi (eq.trans hj) hj).elim
      · exact moved i j hi hj eq

end Retrieval.Registry
