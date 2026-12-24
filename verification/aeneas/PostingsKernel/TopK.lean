import PostingsKernel.Retrieval

/-! A bounded heap under a total order. Smaller keys rank earlier. The
    library supplies the maximum at the root, preserves the other elements
    on replacement and returns a sorted permutation on extraction. -/

namespace Retrieval.TopK

variable {α : Type} [LinearOrder α]

/-- Once the heap is full, every kept entry outranks every excluded one. -/
def Keeps (k : ℕ) (seen heap excluded : List α) : Prop :=
  heap.length = k ∧ (heap ++ excluded).Perm seen ∧
  ∀ a ∈ heap, ∀ b ∈ excluded, a ≤ b

theorem fill (heap seen : List α) (perm : heap.Perm seen) :
    Keeps heap.length seen heap [] := by
  simp [Keeps, perm]

/-- Keep the better of the incoming record and the old root. The proof
    permits reordering the retained heap after the comparison. -/
theorem insert {k : ℕ} {seen rest excluded : List α} {root : α}
    (h : Keeps k seen (root :: rest) excluded)
    (worst : ∀ x ∈ rest, x ≤ root) (x : α) (next : List α)
    (reorder : next.Perm (min x root :: rest)) :
    Keeps k (x :: seen) next (max x root :: excluded) := by
  obtain ⟨len, perm, sep⟩ := h
  refine ⟨reorder.length_eq.trans len, ?_, ?_⟩
  · apply List.Perm.trans (reorder.append_right _)
    apply List.Perm.trans _ (perm.cons x)
    simp only [List.cons_append]
    rcases le_total x root with lt | gt
    · rw [min_eq_left lt, max_eq_right lt]
      exact List.Perm.cons _ List.perm_middle
    · rw [min_eq_right gt, max_eq_left gt]
      exact (List.Perm.cons _ List.perm_middle).trans (List.Perm.swap _ _ _)
  · intro a ha b hb
    have le : a ≤ root := by
      rcases List.mem_cons.mp (reorder.subset ha) with eq | mem
      · exact eq ▸ min_le_right x root
      · exact worst a mem
    rcases List.mem_cons.mp hb with eq | mem
    · exact eq ▸ le.trans (le_max_right x root)
    · exact le.trans (sep root (by simp) b mem)

/-- Extracting the heap in order gives exactly a full sort's first k rows. -/
theorem finish {k : ℕ} {seen heap excluded result full : List α}
    (inv : Keeps k seen heap excluded) (extract : result.Perm heap)
    (front : result.Pairwise (· ≤ ·)) (sort : seen.Perm full)
    (all : full.Pairwise (· ≤ ·)) :
    full.take k = result := by
  obtain ⟨len, perm, sep⟩ := inv
  rw [← len, ← extract.length_eq]
  exact selected_prefix result excluded full
    ((extract.append_right _).trans (perm.trans sort)) front all
    (fun a h => sep a (extract.subset h))

end Retrieval.TopK
