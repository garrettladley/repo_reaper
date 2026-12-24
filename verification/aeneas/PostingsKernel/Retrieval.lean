import PostingsKernel.Generated

/-! Exact file-level metric specification. Floating-point rounding is outside this model. -/
namespace Retrieval

/-- A repeated path cannot increase the hit count. The cutoff is a slot budget. -/
theorem f1_bounds {α : Type} [DecidableEq α] (returned relevant : Finset α)
    (k : ℕ) (budget : returned.card ≤ k) :
    2 * (returned ∩ relevant).card ≤ k + relevant.card := by
  have h1 : (returned ∩ relevant).card ≤ returned.card :=
    Finset.card_le_card Finset.inter_subset_left
  have h2 : (returned ∩ relevant).card ≤ relevant.card :=
    Finset.card_le_card Finset.inter_subset_right
  omega

/-- The single-pass count formula equals the harmonic mean of precision and recall. -/
theorem f1_harmonic (hits k gold : ℚ) (hk : k ≠ 0) (hg : gold ≠ 0)
    (hd : k + gold ≠ 0) :
    2 * hits / (k + gold) =
      2 * (hits / k) * (hits / gold) / (hits / k + hits / gold) := by
  by_cases h : hits = 0
  · simp [h]
  rw [div_add_div _ _ hk hg, div_div_eq_mul_div]
  have denom : hits * gold + k * hits ≠ 0 := by
    rw [show hits * gold + k * hits = hits * (k + gold) by ring]
    exact mul_ne_zero h hd
  apply (div_eq_div_iff hd denom).mpr
  rw [mul_div_assoc' 2 hits k, div_mul_div_comm, div_mul_cancel₀ _ (mul_ne_zero hk hg)]
  ring

end Retrieval

namespace Retrieval

/-- One pass over documents computes every field sum, including implicit zeros. -/
theorem field_totals {Field : Type} (rows : List (Field → ℕ)) (initial : Field → ℕ)
    (field : Field) :
    rows.foldl (fun totals row f => totals f + row f) initial field =
      initial field + (rows.map (fun row => row field)).sum := by
  induction rows generalizing initial with
  | nil => simp
  | cons row rest ih =>
    simp only [List.foldl_cons, List.map_cons, List.sum_cons]
    rw [ih]
    exact Nat.add_assoc _ _ _

/-- Preparing the background probability once per term preserves the score list. -/
theorem prepare_terms {Doc Term Weight Score : Type} (docs : List Doc)
    (terms : List Term) (background : Term → Weight)
    (score : Doc → Term → Weight → Score) :
    let prepared := terms.map fun t => (t, background t)
    docs.map (fun d => prepared.map fun p => score d p.1 p.2) =
      docs.map (fun d => terms.map fun t => score d t (background t)) := by
  simp [Function.comp_def]

end Retrieval

namespace Retrieval

/-- An ordered parallel map followed by one serial fold per batch is equivalent
    to a single fold over successfully analyzed files. This assumes the analyzer
    is pure and that each batch preserves input order. -/
theorem ordered_batches {File Doc Index : Type}
    (batches : List (List File)) (analyze : File → Option Doc)
    (insert : Index → Doc → Index) (initial : Index) :
    batches.foldl (fun idx files => (files.filterMap analyze).foldl insert idx) initial =
    (batches.flatten.filterMap analyze).foldl insert initial := by
  induction batches generalizing initial with
  | nil => rfl
  | cons batch rest ih =>
    simp only [List.foldl_cons, List.flatten_cons, List.filterMap_append, List.foldl_append]
    exact ih _

end Retrieval
