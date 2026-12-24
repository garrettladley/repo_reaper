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

/-- The positive terms of the file prior, allowing all signals to be
    active even when no actual file can have every one at once. -/
theorem prior_bound {entry readme config publicEntry depth refs penalties : ℚ}
    (he : entry ≤ 28/100) (hr : readme ≤ 22/100) (hc : config ≤ 20/100)
    (hp : publicEntry ≤ 12/100) (hd : depth ≤ 10/100) (hf : refs ≤ 12)
    (hn : penalties ≤ 0) :
    entry + readme + config + publicEntry + depth + refs * (15/1000) + penalties ≤ 11/10 := by
  linarith

/-- When the score (including the prior) is bounded strictly below the
    root score, keeping the old heap preserves the selection invariant.
    The key still decides ties, so this rule cannot prune on equality. -/
theorem skip {β : Type} [LinearOrder β] {k : ℕ}
    {seen rest excluded : List α} {root x : α}
    (h : Keeps k seen (root :: rest) excluded)
    (worst : ∀ a ∈ rest, a ≤ root)
    (score : α → β) (order : Antitone score) (upper : β)
    (bound : score x ≤ upper) (below : upper < score root) :
    Keeps k (x :: seen) (root :: rest) (x :: excluded) := by
  have later : root ≤ x := le_of_not_gt fun lt =>
    (not_lt_of_ge (order lt.le)) (lt_of_le_of_lt bound below)
  simpa only [max_eq_left later] using
    insert h worst x (root :: rest) (by rw [min_eq_right later])

end Retrieval.TopK
