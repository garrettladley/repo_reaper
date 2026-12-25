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

/-- Resolving metadata and offering the row immediately to selection
    produces the same state as materializing all available rows first.
    This includes readers with missing metadata. -/
theorem stream {Raw Row State : Type} (resolve : Raw → Option Row)
    (offer : State → Row → State) (rows : List Raw) (state : State) :
    rows.foldl (fun s x => match resolve x with
      | some row => offer s row
      | none => s) state = (rows.filterMap resolve).foldl offer state := by
  induction rows generalizing state with
  | nil => rfl
  | cons x xs ih =>
    cases h : resolve x <;> simp [h, ih]

/-- A context that is absent, incidental in the body, or explicitly
    requested never exceeds the corresponding per-query bound. -/
theorem context_bound {role cap boost : ℚ}
    (r : role ≤ cap) (lower : 1 ≤ cap) (upper : cap ≤ 115/100)
    (lo : 0 ≤ boost) (hi : boost ≤ 18/10)
    (path body hit : Bool) :
    (if path && hit then (if body then role * boost else boost) else role) ≤
      (if path then (if body then cap * (18/10) else 18/10) else cap) := by
  have rb := (mul_le_mul_of_nonneg_right r lo).trans
    (mul_le_mul_of_nonneg_left hi (show 0 ≤ cap by linarith))
  cases path <;> cases body <;> cases hit <;> simp <;> linarith

/-- Choose a strict cutoff before resolving metadata. The floating-point
    implementation additionally keeps unordered and negative inputs. -/
theorem raw_bound {raw context cap prior : ℚ}
    (nonnegative : 0 ≤ raw) (h : context ≤ cap) (p : prior ≤ 11/10) :
    raw * context + prior ≤ raw * cap + 11/10 :=
  add_le_add (mul_le_mul_of_nonneg_left h nonnegative) p

/-- Phrase credit is applied after the context multiplier. Both the
    candidate and its upper bound use the same per-row credit. -/
theorem phrase_bound {raw context cap bonus prior : ℚ}
    (nonnegative : 0 ≤ raw) (h : context ≤ cap) (p : prior ≤ 11/10) :
    raw * context + bonus + prior ≤ raw * cap + bonus + 11/10 :=
  add_le_add (add_le_add_left (mul_le_mul_of_nonneg_left h nonnegative) _) p

/-- Stop within a phrase or between phrases at the same limit. -/
def collectHits (cap : ℕ) : List ℕ → ℕ → ℕ
  | [], seen => min cap seen
  | n :: ns, seen =>
    let next := seen + min cap n
    if cap ≤ next then cap else collectHits cap ns next

theorem capped_hits (cap : ℕ) (hits : List ℕ) (seen : ℕ) :
    collectHits cap hits seen = min cap (seen + hits.sum) := by
  induction hits generalizing seen with
  | nil => simp [collectHits]
  | cons n ns ih =>
    rw [collectHits, List.sum_cons]
    split
    · omega
    · rw [ih]
      omega

/-- Collecting hits for unfiltered rows and then resolving metadata
    agrees with looking up each retained row's own phrase credit.
    Rows that fail to resolve do not shift a later hit. -/
theorem aligned_credit {Raw Bonus Row : Type} (rows : List Raw)
    (credit : Raw → Bonus) (resolve : Raw → Option Row) (applyCredit : Row → Bonus → Row) :
    (rows.zip (rows.map credit)).filterMap
      (fun p => (resolve p.1).map (fun r => applyCredit r p.2)) =
    rows.filterMap (fun x => (resolve x).map (fun r => applyCredit r (credit x))) := by
  induction rows with
  | nil => rfl
  | cons x xs ih =>
    cases h : resolve x <;> simpa [List.zip, h] using ih

/-- For one posting list with distinct document IDs, the accumulator
    takes only the append branch. Mapping each score directly keeps the
    same order, even when some rows are later dropped by the reader. -/
theorem single_list {Row Key : Type} (key : Row → Key)
    (add : List Row → Row → List Row)
    (fresh : ∀ l r, key r ∉ l.map key → add l r = l ++ [r])
    (rows seen : List Row)
    (unique : ((seen ++ rows).map key).Nodup) :
    rows.foldl add seen = seen ++ rows := by
  induction rows generalizing seen with
  | nil => simp
  | cons x xs ih =>
    have dis := List.disjoint_of_nodup_append (List.map_append ▸ unique :
      (seen.map key ++ (x :: xs).map key).Nodup)
    have h : key x ∉ seen.map key := fun hx => dis hx (by simp)
    rw [List.foldl_cons, fresh seen x h, ih]
    · simp
    · simpa using unique

end Retrieval.TopK

namespace Retrieval.ScoreSlots

/-- A table with a word-sized key has at most `max` entries if any key
    is absent. Therefore appending that key still fits a word-sized row
    index and the unused-slot marker is out of bounds when read. -/
theorem vacant {max : ℕ} (ids : List (Fin (max + 1))) (id : Fin (max + 1))
    (unique : ids.Nodup) (missing : id ∉ ids) :
    ids.length ≤ max ∧ ids[max]? = none := by
  have distinct : (id :: ids).Nodup := List.nodup_cons.mpr ⟨missing, unique⟩
  have le := Finset.card_le_univ (id :: ids).toFinset
  rw [List.toFinset_card_of_nodup distinct, Fintype.card_fin, List.length_cons] at le
  have bound : ids.length ≤ max := by omega
  exact ⟨bound, List.getElem?_eq_none bound⟩

/-- Once the final possible ID has been inserted, even the last row
    remains addressable. A checked access distinguishes presence from
    absence without subtracting a key from the usable ID space. -/
theorem lookup {max : ℕ} (ids : List (Fin (max + 1))) (id : Fin (max + 1))
    (unique : ids.Nodup) (slot : ℕ)
    (empty : id ∉ ids → slot = max)
    (present : id ∈ ids → ids[slot]? = some id) :
    ids[slot]? = if id ∈ ids then some id else none := by
  split
  · exact present ‹_›
  · rename_i missing
    rw [empty missing]
    exact (vacant ids id unique missing).2

end Retrieval.ScoreSlots
