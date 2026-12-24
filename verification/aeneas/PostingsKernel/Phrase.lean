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

namespace Retrieval.PostingPair

/-- When both lists have strictly increasing IDs, the first common
    pair found by the kernel can be emitted once and both cursors
    advanced without losing any other pair. -/
theorem advance (a b : ℕ → ℕ) (na nb startA startB i j : ℕ)
    (orderedA : ∀ x y, x < y → y < na → a x < a y)
    (orderedB : ∀ x y, x < y → y < nb → b x < b y)
    (withinA : startA ≤ i ∧ i < na) (withinB : startB ≤ j ∧ j < nb)
    (same : a i = b j)
    (first : ∀ p q, startA ≤ p → p < na → startB ≤ q → q < nb →
      a p = b q → i ≤ p ∧ j ≤ q) (p q : ℕ) :
    (startA ≤ p ∧ p < na ∧ startB ≤ q ∧ q < nb ∧ a p = b q) ↔
      (p = i ∧ q = j) ∨ (i + 1 ≤ p ∧ p < na ∧ j + 1 ≤ q ∧ q < nb ∧ a p = b q) := by
  constructor
  · rintro ⟨pa, ap, qb, bq, hit⟩
    obtain ⟨ip, jq⟩ := first p q pa ap qb bq hit
    rcases ip.eq_or_lt with eq | lt
    · left
      refine ⟨eq.symm, ?_⟩
      by_contra h
      have := orderedB j q (by omega) bq
      rw [← same, eq, hit] at this
      exact (lt_irrefl _ this)
    · right
      have := orderedA i p lt ap
      rw [same, hit] at this
      have ne : j ≠ q := ne_of_apply_ne b this.ne
      exact ⟨by omega, ap, by omega, bq, hit⟩
  · rintro (⟨rfl, rfl⟩ | ⟨ip, ap, jq, bq, hit⟩)
    · exact ⟨withinA.1, withinA.2, withinB.1, withinB.2, same⟩
    · exact ⟨by omega, ap, by omega, bq, hit⟩

end Retrieval.PostingPair

namespace Retrieval.Literal

/-- The complete-query credit is the saturation bound for one content
    field plus one filename match. Scores here use exact rationals. -/
def budget (mass : ℚ) := mass * (13 / 5 + 12 / 5)

theorem dominates_fields (s tf norm : ℚ)
    (hs : 0 ≤ s) (hf : 0 ≤ tf) (hn : 0 < norm) :
    contribution s tf norm + s * (12 / 5) ≤ budget s := by
  rw [budget, mul_add]
  exact add_le_add_left (bounded_contribution s tf norm hs hf hn).2 _

def phrase (mass : ℚ) (hits : ℕ) :=
  min (2 * (hits : ℚ)) 4 + if hits = 0 then 0 else budget mass

theorem capped (mass : ℚ) (n : ℕ) :
    phrase mass 0 = 0 ∧ phrase mass 1 = 2 + budget mass ∧
    phrase mass (n + 2) = 4 + budget mass := by
  have h : (4 : ℚ) ≤ 2 * ((n : ℚ) + 2) := by linarith [Nat.cast_nonneg (α := ℚ) n]
  norm_num [phrase, min_eq_right h]

/-- Only the code ranking bonus may stop after two occurrences. -/
theorem stop_early (mass : ℚ) (hits : ℕ) :
    phrase mass (min hits 2) = phrase mass hits := by
  match hits with
  | 0 | 1 => rfl
  | n + 2 =>
    rw [min_eq_right (by omega : 2 ≤ n + 2)]
    exact (capped mass 0).2.2.trans (capped mass n).2.2.symm

/-- In the term breakdown only content receives whole-name credit.
    Multiplying the name by a file's role still accounts for it once. -/
theorem explain_name (weight role content other mass : ℚ) :
    role * (weight * (content + other) + budget mass) =
      (weight * role * content + role * budget mass) + weight * role * other := by
  ring

/-- Crediting a whole phrase cannot invert the order of two matching
    files. A file with no match has zero positional bonus. -/
theorem preserve_matching_order (left right mass : ℚ) (a b : ℕ) :
    left + phrase mass (a + 1) ≤ right + phrase mass (b + 1) ↔
    left + phrase 0 (a + 1) ≤ right + phrase 0 (b + 1) := by
  simp [phrase, budget, ← add_assoc]

end Retrieval.Literal
