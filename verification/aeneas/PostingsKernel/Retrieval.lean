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

namespace Retrieval

/-- Sorting just the selected partition gives exactly the prefix of a full
    sort, for an antisymmetric total order including the tie-breaker. The
    partition and permutation are contracts of Rust's selection routine. -/
theorem selected_prefix {α : Type} [LinearOrder α]
    (chosen rest full : List α) (perm : (chosen ++ rest).Perm full)
    (front : chosen.Pairwise (· ≤ ·)) (sorted : full.Pairwise (· ≤ ·))
    (separated : ∀ a ∈ chosen, ∀ b ∈ rest, a ≤ b) :
    full.take chosen.length = chosen := by
  let tail := rest.mergeSort (fun a b => decide (a ≤ b))
  have reorder : tail.Perm rest := List.mergeSort_perm _ _
  have back : tail.Pairwise (· ≤ ·) := by
    simpa [tail] using List.pairwise_mergeSort (le := fun a b : α => decide (a ≤ b))
      (fun a b c => by simp only [decide_eq_true_eq]; exact le_trans)
      (fun a b => by simp only [Bool.or_eq_true, decide_eq_true_eq]; exact le_total a b) rest
  have both : (chosen ++ tail).Pairwise (· ≤ ·) :=
    List.pairwise_append.mpr ⟨front, back, fun a ha b hb => separated a ha b (reorder.subset hb)⟩
  have same : full = chosen ++ tail := List.Perm.eq_of_pairwise
    (fun _ _ _ _ => le_antisymm) sorted both
    (perm.symm.trans (List.Perm.append_left _ reorder.symm))
  rw [same]
  simp

end Retrieval
