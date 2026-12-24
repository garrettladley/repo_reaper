import PostingsKernel.Retrieval

/-! A phrase matches at a start iff all its content offsets are present.
    A term's posting list may also contain files with other fields only. -/
namespace Retrieval.Phrase

variable {n : ℕ} (positions : Fin n → ℕ → Finset ℕ)

def aligned (doc start : ℕ) : Prop :=
  ∀ i : Fin n, start + i.val ∈ positions i doc

/-- For every start, restricting the scored files to any one posting list
    preserves every occurrence, including overlaps and repeated words. -/
theorem pivot (files posting : Finset ℕ) (i : Fin n) (start : ℕ)
    (complete : ∀ doc, (positions i doc).Nonempty → doc ∈ posting) :
    ∀ doc, (doc ∈ files ∩ posting ∧ aligned positions doc start) ↔
           (doc ∈ files ∧ aligned positions doc start) := by
  intro doc
  rw [Finset.mem_inter]
  exact ⟨fun h => ⟨h.1.1, h.2⟩,
    fun h => ⟨⟨h.1, complete doc ⟨_, h.2 i⟩⟩, h.2⟩⟩

/-- Keeping a packed slot map across metadata lookup is sound precisely
    on the fast path where no scored row was filtered out. -/
theorem slots {α β : Type} (rows : List α) (metadata : α → Option β)
    (all : (rows.filterMap metadata).length = rows.length) (i : ℕ) :
    (rows.filterMap metadata)[i]? = rows[i]?.bind metadata := by
  induction rows generalizing i with
  | nil => simp
  | cons x xs ih =>
    cases h : metadata x with
    | none =>
      simp [h] at all
      have bound := List.length_filterMap_le (f := metadata) (l := xs)
      omega
    | some y =>
      simp [h] at all
      cases i with
      | zero => simp [h]
      | succ j => simpa [h] using ih (by simpa using all) j

end Retrieval.Phrase
