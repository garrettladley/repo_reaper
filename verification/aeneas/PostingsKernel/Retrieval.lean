import PostingsKernel.Generated

/-! Exact file-level metric specification. Floating-point rounding is outside this model. -/
namespace Retrieval

namespace Evidence

abbrev Hit := ℕ × ℕ

/-- The oracle drops a whole query if its file or line budget is exceeded. -/
def bounded (files lines : ℕ) (seen : Finset Hit) : Option (Finset Hit) :=
  if seen.card ≤ lines ∧ (seen.image Prod.fst).card ≤ files then some seen else none

def observe (files lines : ℕ) (state : Option (Finset Hit)) (hit : Hit) :=
  state.bind (fun seen => bounded files lines (insert hit seen))

theorem extend (files lines : ℕ) (seen : Finset Hit) (hit : Hit) :
    observe files lines (bounded files lines seen) hit =
      bounded files lines (insert hit seen) := by
  by_cases fits : seen.card ≤ lines ∧ (seen.image Prod.fst).card ≤ files
  · rw [show bounded files lines seen = some seen from ite_eq_left fits]
    rfl
  · have over : ¬ ((insert hit seen : Finset Hit).card ≤ lines ∧
        ((insert hit seen : Finset Hit).image Prod.fst).card ≤ files) := by
      intro h
      have sub : seen ⊆ insert hit seen := Finset.subset_insert _ _
      exact fits ⟨(Finset.card_le_card sub).trans h.1,
        (Finset.card_le_card (Finset.image_mono Prod.fst sub)).trans h.2⟩
    rw [show bounded files lines seen = none from ite_eq_right fits,
      show bounded files lines (insert hit seen) = none from ite_eq_right over]
    rfl

/-- On a complete stream of matches, a bounded pass returns every distinct
    file/line pair or rejects the query. Repetitions and order are irrelevant. -/
theorem complete (files lines : ℕ) (hits : List Hit) (prior : Finset Hit) :
    hits.foldl (observe files lines) (bounded files lines prior) =
      bounded files lines (prior ∪ hits.toFinset) := by
  induction hits generalizing prior with
  | nil => simp
  | cons hit rest ih =>
    rw [List.foldl_cons, extend, ih, List.toFinset_cons]
    congr 1
    ext
    simp

end Evidence

namespace Groups

/-- Count one pair per distinct query and relevant file. Queries may
    contribute to several projects or extensions. -/
def observe (key : ℕ → ℕ) (hit : ℕ → Bool)
    (state : ℕ → ℕ × ℕ) (pair group : ℕ) : ℕ × ℕ :=
  if key pair = group then
    ((state group).1 + (hit pair).toNat, (state group).2 + 1)
  else state group

theorem totals (key : ℕ → ℕ) (hit : ℕ → Bool)
    (pairs : List ℕ) (state : ℕ → ℕ × ℕ) (group : ℕ) :
    pairs.foldl (observe key hit) state group =
      ((state group).1 + (pairs.filter (fun p => key p == group && hit p)).length,
       (state group).2 + (pairs.filter (fun p => key p == group)).length) := by
  induction pairs generalizing state with
  | nil => simp
  | cons p tail ih =>
    rw [List.foldl_cons, ih]
    by_cases same : key p = group <;> cases h : hit p <;>
      simp [observe, same, h, Nat.add_assoc, Nat.add_comm]

/-- Replicating a project's entire sample at the same success rate has
    no effect on the unweighted mean across projects. -/
theorem equal_weight (hits count copies others projects : ℚ) (hc : 0 < copies) :
    ((hits * copies) / (count * copies) + others) / projects =
      (hits / count + others) / projects := by
  rw [mul_div_mul_right _ _ hc.ne']

end Groups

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

theorem ordered_replacements {File Doc Index : Type}
    (batches : List (List File)) (analyze : File → Doc)
    (insert : Index → Doc → Index) (initial : Index) :
    batches.foldl (fun idx files => (files.map analyze).foldl insert idx) initial =
    (batches.flatten.map analyze).foldl insert initial := by
  induction batches generalizing initial with
  | nil => rfl
  | cons batch rest ih =>
    simp only [List.foldl_cons, List.flatten_cons, List.map_append, List.foldl_append]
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

namespace Retrieval

/-- The field contribution over the rationals. Frequency is nonnegative,
    the document normalization is positive, and all weights are nonnegative. -/
def contribution (scale frequency norm : ℚ) :=
  scale * (13/5 * frequency / (frequency + norm))

theorem bounded_contribution (s f n : ℚ) (hs : 0 ≤ s) (hf : 0 ≤ f) (hn : 0 < n) :
    0 ≤ contribution s f n ∧ contribution s f n ≤ s * (13 / 5) := by
  unfold contribution
  constructor
  · exact mul_nonneg hs (div_nonneg (mul_nonneg (by norm_num) hf) (add_nonneg hf hn.le))
  · apply mul_le_mul_of_nonneg_left _ hs
    rw [div_le_iff₀ (by positivity : 0 < f + n)]
    rw [mul_add]
    exact le_add_of_nonneg_right (by positivity)

theorem increasing_frequency (s f g n : ℚ) (hs : 0 ≤ s) (hf : 0 ≤ f) (hfg : f ≤ g)
    (hn : 0 < n) : contribution s f n ≤ contribution s g n := by
  have hg : 0 ≤ g := hf.trans hfg
  unfold contribution
  apply mul_le_mul_of_nonneg_left _ hs
  rw [div_le_div_iff₀ (by positivity : 0 < f + n) (by positivity : 0 < g + n)]
  have h := mul_le_mul_of_nonneg_right hfg hn.le
  calc
    _ = 13 / 5 * (f * g + f * n) := by ring
    _ ≤ 13 / 5 * (f * g + g * n) :=
      mul_le_mul_of_nonneg_left (add_le_add_right h _) (by norm_num)
    _ = _ := by ring

theorem sum_explanations (scale : ℚ) (terms : List ℚ) :
    (terms.map (scale * ·)).sum = scale * terms.sum := by
  induction terms with
  | nil => simp
  | cons term tail ih => simp [ih, mul_add]

/-- Normalization as a function of length divided by the corpus mean. -/
def normFor (base slope ratio : ℚ) := 8 / 5 * (base / 100 + slope / 100 * ratio)

/-- The keyword profile moves the normalization two thirds of the way
    toward the value for a mean-length file, preserving positivity. -/
theorem list_normalization (ratio : ℚ) (h : 0 ≤ ratio) :
    0 < normFor 94 6 ratio ∧ 0 < normFor 82 18 ratio ∧
    3 * (normFor 94 6 ratio - 8/5) = normFor 82 18 ratio - 8/5 := by
  unfold normFor
  exact ⟨by positivity, by positivity, by ring⟩

/-- Holding all other evidence fixed, a document at least as long as
    the mean cannot lose term credit from this change of normalization. -/
theorem long_file_term (scale freq ratio : ℚ)
    (hs : 0 ≤ scale) (hf : 0 ≤ freq) (hr : 1 ≤ ratio) :
    contribution scale freq (normFor 82 18 ratio) ≤
      contribution scale freq (normFor 94 6 ratio) := by
  obtain ⟨hl, hg, _⟩ := list_normalization ratio (by linarith)
  unfold contribution
  apply mul_le_mul_of_nonneg_left _ hs
  apply div_le_div_of_nonneg_left (by positivity) (by positivity)
  unfold normFor
  linarith

end Retrieval

namespace Retrieval

/-- Broad queries mix the raw field sum with a saturating contribution. The
    exact expression is monotone and is applied equally to all explanations. -/
def blended (x : ℚ) := (1/5 + (4/5) * (13/5) / (8/5 + x)) * x

theorem blend_eq (x : ℚ) : blended x = x / 5 + contribution (4 / 5) x (8 / 5) := by
  unfold blended contribution
  rw [add_comm (8 / 5 : ℚ) x]
  simp only [div_eq_mul_inv]
  ring

theorem blend_monotone (x y : ℚ) (hx : 0 ≤ x) (h : x ≤ y) :
    blended x ≤ blended y := by
  rw [blend_eq, blend_eq]
  exact add_le_add (div_le_div_of_nonneg_right h (by norm_num))
    (increasing_frequency _ _ _ _ (by norm_num) hx h (by norm_num))

end Retrieval

namespace Retrieval

/-- Restoring each stored ID directly (including gaps) makes every original
    document addressable, independently of serialization order. -/
def restore {α : Type} : List (ℕ × α) → ℕ → Option α
  | [], _ => none
  | (id, doc) :: rest, key => if id = key then some doc else restore rest key

theorem restore_sparse {α : Type} (docs : List (ℕ × α))
    (unique : (docs.map Prod.fst).Nodup) (id : ℕ) (doc : α)
    (mem : (id, doc) ∈ docs) : restore docs id = some doc := by
  induction docs with
  | nil => simp at mem
  | cons head tail ih =>
    obtain ⟨key, value⟩ := head
    simp only [List.map_cons, List.nodup_cons] at unique
    rcases List.mem_cons.mp mem with e | hm
    · cases e
      simp [restore]
    · have h : key ≠ id := by
        intro eq
        exact unique.1 (List.mem_map.mpr ⟨(id, doc), hm, eq.symm⟩)
      simp only [restore, ite_eq_right h]
      exact ih unique.2 hm

/-- Every restored ID is below the new allocation frontier. -/
theorem next_after_restore (ids : List ℕ) (start key : ℕ) (mem : key ∈ ids) :
    key < ids.foldl (fun next id => max next (id + 1)) start := by
  suffices both : ∀ start : ℕ, start ≤ ids.foldl (fun next id => max next (id + 1)) start ∧
      (∀ key ∈ ids, key < ids.foldl (fun next id => max next (id + 1)) start) from
    (both start).2 key mem
  clear mem
  induction ids with
  | nil => simp
  | cons head tail ih =>
    intro n
    simp only [List.foldl_cons]
    obtain ⟨bound, rest⟩ := ih (max n (head + 1))
    refine ⟨le_trans (le_max_left _ _) bound, ?_⟩
    intro i member
    rcases List.mem_cons.mp member with same | member
    · omega
    · exact rest i member

end Retrieval

namespace Retrieval

/-- A ranker which reads a fixed set of term blocks and the original document
    statistics observes the same inputs after projection. Consequently any
    deterministic scoring and tie-breaking function of those inputs agrees. -/
theorem query_projection {Term Block Stats Result : Type} [DecidableEq Term]
    (get : Term → Option Block) (terms : List Term) (kept : Finset Term)
    (needed : ∀ t ∈ terms, t ∈ kept) (stats : Stats)
    (rank : Stats → List (Option Block) → Result) :
    rank stats (terms.map (fun t => if t ∈ kept then get t else none)) =
      rank stats (terms.map get) := by
  have same : terms.map (fun t => if t ∈ kept then get t else none) = terms.map get :=
    List.map_congr_left fun t ht => by simp [needed t ht]
  rw [same]

/-- Adding other presentations of an issue to the batch can enlarge its
    shared vocabulary. It cannot change a previous ranking when document
    statistics and term blocks are independent of the batch. -/
theorem extend_queries {Term Block Stats Result : Type} [DecidableEq Term]
    (get : Term → Option Block) (terms : List Term) (kept extra : Finset Term)
    (needed : ∀ t ∈ terms, t ∈ kept) (stats : Stats)
    (rank : Stats → List (Option Block) → Result) :
    rank stats (terms.map (fun t => if t ∈ kept ∪ extra then get t else none)) =
      rank stats (terms.map (fun t => if t ∈ kept then get t else none)) := by
  exact (query_projection get terms (kept ∪ extra)
      (fun t h => Finset.mem_union_left extra (needed t h)) stats rank).trans
    (query_projection get terms kept needed stats rank).symm

/-- After comparing the manifest, exactly unchanged rows are reused. A path
    absent from the new tree is dropped. Hash equality implies content equality
    is an assumption, as are a stable input tree and deterministic analysis. -/
theorem reconcile {Path Source Row : Type}
    (old current : Path → Option Source) (unchanged : Path → Bool)
    (sound : ∀ p, unchanged p = true → old p = current p)
    (analyze : Source → Row) :
    (fun p => if unchanged p then (old p).map analyze else (current p).map analyze) =
      (fun p => (current p).map analyze) := by
  funext p
  by_cases h : unchanged p = true
  · simp [h, sound p h]
  · simp [h]

end Retrieval

namespace Retrieval.Passage

/-- Value at index s after accumulating +weight at lo and -weight at hi. -/
def interval (lo hi s : ℕ) (weight : ℤ) : ℤ :=
  (if lo ≤ s then weight else 0) - (if hi ≤ s then weight else 0)

/-- Sorted line occurrences use one-based ends and zero-based window starts. -/
def coverage (s width : ℕ) (weight : ℤ) : ℕ → List ℕ → ℤ
  | _, [] => 0
  | prev, e :: rest =>
      interval (max prev (e - width)) e s weight + coverage s width weight e rest

/-- Each term contributes its weight exactly once iff present in the window.
    In particular duplicate hits and repeated lines never increase its score. -/
theorem distinct (s width : ℕ) (weight : ℤ) (ends : List ℕ)
    (sorted : ends.Pairwise (· ≤ ·)) (prev : ℕ)
    (lower : ∀ e ∈ ends, prev ≤ e) :
    coverage s width weight prev ends =
      if prev ≤ s ∧ ∃ e ∈ ends, s < e ∧ e ≤ s + width then weight else 0 := by
  induction ends generalizing prev with
  | nil => simp [coverage]
  | cons e tail ih =>
    have bound := lower e (by simp)
    obtain ⟨later, ordered⟩ := List.pairwise_cons.mp sorted
    rw [coverage, ih ordered e later]
    unfold interval
    by_cases first : e ≤ s
    · have l : max prev (e - width) ≤ s := by omega
      simp [first, l, show prev ≤ s by omega, show ¬s < e by omega]
    · by_cases far : s + width < e
      · have missing : ¬ ∃ i ∈ e :: tail, s < i ∧ i ≤ s + width := by
          rintro ⟨i, mem, _, hw⟩
          rcases List.mem_cons.mp mem with he | ht
          · omega
          · have := later i ht
            omega
        simp only [missing, and_false, ite_false]
        simp [first, show ¬max prev (e - width) ≤ s by omega]
      · have present : ∃ i ∈ e :: tail, s < i ∧ i ≤ s + width :=
          ⟨e, by simp, by omega, by omega⟩
        simp only [present, and_true]
        simp [first, show (max prev (e - width) ≤ s) ↔ prev ≤ s by omega]

end Retrieval.Passage

namespace Retrieval

/-- For a nonzero combined term frequency, allocating its score in
    proportion to normalized field frequencies conserves the total. -/
theorem apportioned_terms (score : ℚ) (fields : List ℚ) (nz : fields.sum ≠ 0) :
    (fields.map (fun f => score * (f / fields.sum))).sum = score := by
  have eq : (fun f : ℚ => score * (f / fields.sum)) = (score / fields.sum * ·) := by
    funext f
    ring
  rw [eq, sum_explanations, div_mul_cancel₀ _ nz]

end Retrieval

namespace Retrieval.Rows

/-- A dense row needs no entry in the auxiliary map. -/
def locate (data moved : ℕ → Option ℕ) (id : ℕ) : Option ℕ :=
  if data id = some id then some id else moved id

theorem lookup (data moved : ℕ → Option ℕ)
    (map_ok : ∀ id slot, moved id = some slot ↔ data slot = some id ∧ slot ≠ id)
    (unique : ∀ i j id, data i = some id → data j = some id → i = j)
    (id slot : ℕ) : locate data moved id = some slot ↔ data slot = some id := by
  unfold locate
  split
  next h =>
    constructor
    · intro eq
      cases eq
      exact h
    · intro atSlot
      rw [unique id slot id h atSlot]
  next h =>
    rw [map_ok]
    exact ⟨And.left, fun found => ⟨found, fun eq => h (eq ▸ found)⟩⟩

def swapRemove (data : ℕ → Option ℕ) (hole last i : ℕ) :=
  if i = last then none else if i = hole then data last else data i

/-- Moving the last record into a hole invalidates only the removed ID.
    Its replacement is entered into the map only if it is displaced. -/
theorem preserve_index (data moved : ℕ → Option ℕ) (hole last victim tail : ℕ)
    (victim_at : data hole = some victim) (tail_at : data last = some tail)
    (map_ok : ∀ id slot, moved id = some slot ↔ data slot = some id ∧ slot ≠ id)
    (unique : ∀ i j id, data i = some id → data j = some id → i = j)
    (id slot : ℕ) :
    (if id = victim then none else
      if id = tail then (if hole = tail then none else some hole) else moved id) = some slot ↔
      swapRemove data hole last slot = some id ∧ slot ≠ id := by
  unfold swapRemove
  by_cases hv : id = victim
  · subst id
    simp only [ite_true, reduceCtorEq, false_iff]
    intro h
    split at h
    · simp at h
    next ne =>
      split at h
      next he => exact ne (he.trans (unique hole last victim victim_at h.1))
      next he => exact he (unique slot hole victim h.1 victim_at)
  by_cases ht : id = tail
  · subst id
    have ne : hole ≠ last := by intro eq; subst hole; rw [tail_at] at victim_at; simp_all
    have uniqueSlot : data slot = some tail ↔ slot = last :=
      ⟨fun h => unique slot last tail h tail_at, fun h => h ▸ tail_at⟩
    simp only [ite_eq_right hv]
    by_cases hl : slot = last
    · subst slot
      simp [ne]
    by_cases hs : slot = hole
    · subst slot
      simp [tail_at, ne]
    simp [hl, hs, uniqueSlot, Ne.symm hs]
  simp only [ite_eq_right hv, ite_eq_right ht, map_ok]
  by_cases hl : slot = last
  · subst slot
    simp [tail_at, Ne.symm ht]
  by_cases hs : slot = hole
  · subst slot
    simp [hl, tail_at, victim_at, Ne.symm ht, Ne.symm hv]
  simp [hl, hs]

end Retrieval.Rows

namespace Retrieval.Passage

/-- The inclusive overlap test used for pre-edit and returned line spans. -/
theorem intersects (lo hi start stop : ℕ) (a : lo ≤ hi) (b : start ≤ stop) :
    lo ≤ stop ∧ start ≤ hi ↔ ∃ line, lo ≤ line ∧ line ≤ hi ∧ start ≤ line ∧ line ≤ stop := by
  constructor
  · rintro ⟨left, right⟩
    exact ⟨max lo start, by omega⟩
  · rintro ⟨line, bounds⟩
    omega

end Retrieval.Passage

namespace Retrieval.Passage

/-- Shifting context toward the following code preserves the entire scoring
    window before the independent byte cap is applied. -/
theorem display_bounds (count lines width best : ℕ)
    (fit : lines ≤ count) (narrow : width ≤ lines) (valid : best + width ≤ count) :
    let first := min (best - (lines / 4 - width / 2)) (count - lines)
    first = min (min (best + width / 2 - lines / 4) best) (count - lines) ∧
      first ≤ best ∧ best + width ≤ first + lines ∧ first + lines ≤ count := by
  dsimp
  omega

/-- Of all displays that fit the file and contain the scoring window, the
    chosen display puts its midpoint closest to the quarter mark. -/
theorem display_optimal (count lines width best other : ℕ)
    (before : other ≤ best) (fits : other + lines ≤ count) :
    let first := min (best - (lines / 4 - width / 2)) (count - lines)
    let center := best + width / 2
    let gap := fun start => (center - (start + lines / 4)) + (start + lines / 4 - center)
    other ≠ first → gap first < gap other := by
  dsimp
  omega

end Retrieval.Passage

namespace Retrieval.Passage

/-- Sorted half-open regions may be joined through overlap or adjacency
    exactly when every line of the merged region came from an input. -/
theorem join_coverage (a b c d : ℕ) (sorted : a ≤ c) (left : a < b) (nonempty : c < d) :
    c ≤ b ↔ ∀ i, a ≤ i ∧ i < max b d ↔ (a ≤ i ∧ i < b) ∨ (c ≤ i ∧ i < d) := by
  constructor
  · intro noGap i
    omega
  · intro exactLines
    by_contra h
    have := exactLines b
    omega

/-- A local slice is translated into the same global source indices by
    adding its block's offset. -/
theorem rebase (base len start stop : ℕ) (valid : start ≤ stop ∧ stop ≤ len) :
    base ≤ base + start ∧ base + start ≤ base + stop ∧ base + stop ≤ base + len ∧
      (base + stop) - (base + start) = stop - start := by omega

end Retrieval.Passage

namespace Retrieval

/-- If a query's normalized tokens occur contiguously in the field stream,
    their original order and offsets survive the prefix. This assumes the
    same normalization in both streams and whole-lexeme boundaries. -/
theorem field_phrase {Term : Type} (before query after : List Term)
    (i : ℕ) (bound : i < query.length) :
    (before ++ query ++ after)[before.length + i]? = query[i]? := by
  rw [List.getElem?_append_left (by simp [bound])]
  rw [List.getElem?_append_right (by omega)]
  simp

end Retrieval

namespace Retrieval.Passage

/-- One reference is stronger than all lexical evidence, regardless of
    how often it appears. Among windows with a reference, term scores
    determine the ordering. -/
theorem location_priority (a b limit : ℕ) (bounded : b ≤ limit) :
    b < a + (limit + 1) ∧
      (a + (limit + 1) ≤ b + (limit + 1) ↔ a ≤ b) := by omega

/-- A focus window covering an explicit line contains no text farther
    than width - 1 lines away from that line. -/
theorem location_halo (start width line i : ℕ)
    (covers : start < line ∧ line ≤ start + width)
    (inWindow : start < i ∧ i ≤ start + width) :
    line - width < i ∧ i < line + width := by omega

end Retrieval.Passage

namespace Retrieval.Passage

/-- The bounded scan fits a full focus window and contains every
    candidate that can win by covering a valid location. -/
theorem location_scan (count width first last hint start : ℕ)
    (nonempty : 0 < width) (fit : width ≤ count)
    (hints : 0 < first ∧ first ≤ hint ∧ hint ≤ last ∧ last ≤ count)
    (covers : start < hint ∧ hint ≤ start + width)
    (valid : start + width ≤ count) :
    let lo := first - width
    let hi := min (last + (width - 1)) count
    lo ≤ start ∧ start + width ≤ hi ∧ width ≤ hi - lo ∧ hi ≤ count := by
  dsimp
  omega

end Retrieval.Passage

namespace Retrieval.Packed

/-- Model of a nonempty field. The finite word bounds and validity of the
    prefix sums are checked in the executable kernel. -/
structure Run where
  tag : ℕ
  last : ℕ
  first : ℕ
  gaps : List ℕ

def words (r : Run) := r.tag :: r.last :: r.gaps.length :: r.first :: r.gaps

def read? : List ℕ → Option (Run × List ℕ)
  | id :: last :: n :: first :: rest =>
    if n ≤ rest.length then some (⟨id, last, first, rest.take n⟩, rest.drop n)
    else none
  | _ => none

/-- Decoding a run cannot consume a following field's first word. -/
theorem read_append (r : Run) (tail : List ℕ) :
    read? (words r ++ tail) = some (r, tail) := by
  cases r
  simp [read?, words]

def unpack : ℕ → List ℕ → Option (List Run)
  | 0, data => if data.isEmpty then some [] else none
  | fuel + 1, data => do
    let (field, rest) ← read? data
    return field :: (← unpack fuel rest)

/-- Combining every field into one word buffer preserves field order, lengths,
    first positions and deltas, including distinct fields with identical gaps. -/
theorem unpack_words (rs : List Run) :
    unpack rs.length (rs.flatMap words) = some rs := by
  induction rs with
  | nil => rfl
  | cons first rest ih => simp [unpack, read_append, ih]

end Retrieval.Packed

namespace Retrieval

/-- Projecting a relative path once per file and comparing the cached keys
    yields exactly the original comparison at every valid pair of indices. -/
theorem sort_keys {Path Key : Type} (files : List Path) (key : Path → Key)
    (cmp : Key → Key → Ordering) (i j : ℕ)
    (hi : i < files.length) (hj : j < files.length) :
    let keyed := files.map fun p => (p, key p)
    cmp (keyed[i]'(by simpa [keyed] using hi)).2 (keyed[j]'(by simpa [keyed] using hj)).2 =
      cmp (key files[i]) (key files[j]) := by simp

end Retrieval

namespace Retrieval

/-- A ranking update consumes the analyzed document and ranking state alone.
    Retaining arbitrary extra capture information after each update, including
    edits and removals, then projecting produces the same ranking state. -/
theorem drop_captures {State Captures Change : Type}
    (apply : State → Change → State)
    (retain : Captures → State → Change → Captures)
    (changes : List Change) (s : State) (c : Captures) :
    (changes.foldl
      (fun (prev : State × Captures) event =>
        (apply prev.1 event, retain prev.2 prev.1 event)) (s, c)).1 =
      changes.foldl apply s := by
  induction changes generalizing s c with
  | nil => rfl
  | cons head tail ih =>
    simp only [List.foldl_cons]
    apply ih

end Retrieval

namespace Retrieval

/-- Count keys present in both manifests. Equal total file counts alone
    would miss a simultaneous deletion and insertion. The walker visits
    each key once within a fixed root. -/
theorem no_removals {Path : Type} [DecidableEq Path] (old current : Finset Path) :
    (old ∩ current).card = old.card ↔ old ⊆ current := by
  constructor
  · intro same
    have h : old ∩ current = old :=
      Finset.eq_of_subset_of_card_le Finset.inter_subset_left same.symm.le
    exact Finset.inter_eq_left.mp h
  · intro subset
    rw [Finset.inter_eq_left.mpr subset]

/-- Inserting the next changed document is within both budgets exactly
    when its size fits the remaining space and a file slot remains. -/
theorem overlay_budget (n bytes extra maxFiles maxBytes : ℕ)
    (used : bytes ≤ maxBytes) :
    (n + 1 ≤ maxFiles ∧ bytes + extra ≤ maxBytes) ↔
      (n < maxFiles ∧ extra ≤ maxBytes - bytes) := by omega

end Retrieval

namespace Retrieval

/-- A query's capture names never change after compilation. Mapping the
    capture names to fields once preserves each subsequent lookup. -/
theorem capture_table {Name Field : Type} (resolve : Name → Option Field)
    (names : List Name) (indices : List ℕ) :
    (indices.filterMap fun i => ((names.map resolve)[i]?).join) =
      indices.filterMap fun i => names[i]?.bind resolve := by
  apply List.filterMap_congr
  intro i _
  rw [List.getElem?_map]
  cases names[i]? <;> rfl

end Retrieval

namespace Retrieval

/-- Lowercasing can expand a component. Its range in the joined buffer uses
    lengths after conversion and remains intact as more components arrive. -/
theorem converted_range {α : Type} (convert : α → List UInt8)
    (before after : List α) (part : α) :
    let start := (before.flatMap convert).length
    let stop := (before.flatMap convert ++ convert part).length
    (((before ++ part :: after).flatMap convert).drop start).take (stop - start) =
        convert part := by
  simp

end Retrieval

namespace Retrieval

/-- On a fixed catalog the ith full-index response equals the ith separately
    projected response for every prefix, including an empty batch. The rank
    function sees only its query's terms and the complete corpus statistics. -/
theorem batch_projection {Query Term Block Stats Answer : Type} [DecidableEq Term]
    (queries : List Query) (budget : ℕ) (get : Term → Option Block)
    (terms : Query → List Term) (kept : Query → Finset Term)
    (needed : ∀ q, ∀ t ∈ terms q, t ∈ kept q) (stats : Stats)
    (rank : Query → Stats → List (Option Block) → Answer) :
    ((queries.map (fun q => rank q stats ((terms q).map get))).take budget) =
      (queries.take budget).map (fun q => rank q stats
        ((terms q).map (fun t => if t ∈ kept q then get t else none))) := by
  rw [← List.map_take]
  apply List.map_congr_left
  intro q _
  exact (query_projection get (terms q) (kept q) (needed q) stats (rank q)).symm

/-- One shared projection for the entire buffered prefix, followed by an
    arbitrary unrestricted tail. Terms include phrase components. The
    projection changes neither positions in the output nor duplicates. -/
theorem buffered_batch {Query Term Block Stats Answer : Type} [DecidableEq Term]
    (buffer tail : List Query) (get : Term → Option Block)
    (terms : Query → List Term) (stats : Stats)
    (rank : Query → Stats → List (Option Block) → Answer) :
    let kept := (buffer.flatMap terms).toFinset
    let full := fun q => rank q stats ((terms q).map get)
    (buffer.map (fun q => rank q stats
        ((terms q).map (fun t => if t ∈ kept then get t else none)))) ++
      tail.map full = (buffer ++ tail).map full := by
  intro kept full
  rw [List.map_append]
  refine congrArg (fun answers => answers ++ tail.map full) ?_
  apply List.map_congr_left
  intro q member
  refine query_projection get (terms q) kept ?_ stats (rank q)
  intro t needed
  exact List.mem_toFinset.mpr (List.mem_flatMap.mpr ⟨q, member, needed⟩)

end Retrieval

namespace Retrieval

/-- A cache hit avoids decoding. A miss consults the pinned snapshot only
    for requested keys. The result is exactly the union projection, even
    for absent terms and overlapping requests. -/
theorem include_terms {Term Block : Type} [DecidableEq Term]
    (get : Term → Option Block) (old requested : Finset Term)
    (resident : Term → Option Block)
    (correct : ∀ t, resident t = if t ∈ old then get t else none) :
    (fun t => (resident t).or (if t ∈ requested then get t else none)) =
      (fun t => if t ∈ old ∪ requested then get t else none) := by
  funext t
  rw [correct]
  by_cases h : t ∈ old <;> by_cases r : t ∈ requested <;>
    cases get t <;> simp [h, r]

end Retrieval

namespace Retrieval

/-- In multi-line navigation the largest incidental path boost does not
    lift a low-priority file over source with at least as much raw evidence.
    Explicit file queries and requests for that role bypass this bound. -/
theorem incidental_path (role boost low source : ℚ)
    (hr : 0 ≤ role) (cap : role ≤ 3 / 10) (hb : boost ≤ 9 / 5)
    (hl : 0 < low) (more : low ≤ source) :
    low * (role * boost) < source := by
  have lt : role * boost < 1 := calc
    _ ≤ role * (9 / 5) := mul_le_mul_of_nonneg_left hb hr
    _ ≤ (3 / 10) * (9 / 5) := mul_le_mul_of_nonneg_right cap (by norm_num)
    _ < 1 := by norm_num
  exact lt_of_lt_of_le (mul_lt_of_lt_one_right hl lt) more

end Retrieval

namespace Retrieval

/-- Annotate each emitted token once. Reading all tokens and then just
    flagged ones preserves both independent streams with multiplicity and
    order, hence also the ordinal positions in both posting lists. -/
theorem fused_source {Word Term : Type} (words : List Word)
    (eligible : Word → Bool) (emit : Word → List Term) :
    let tagged := words.flatMap fun w => (emit w).map fun t => (t, eligible w)
    tagged.map Prod.fst = words.flatMap emit ∧
    (tagged.filter Prod.snd).map Prod.fst = (words.filter eligible).flatMap emit := by
  induction words with
  | nil => simp
  | cons w ws ih =>
    dsimp only at ih ⊢
    cases e : eligible w <;> simp [e, List.filter_map, Function.comp_def, ih.1, ih.2]

end Retrieval

namespace Retrieval

/-- For a fixed set of relevant files, no ordering or truncation can
    increase the recall ceiling of the returned candidate pool. -/
theorem candidate_ceiling {File : Type} [DecidableEq File]
    (hits candidates gold : Finset File) (inside : hits ⊆ candidates) :
    (hits ∩ gold).card ≤ (candidates ∩ gold).card := by
  apply Finset.card_le_card
  intro f hf
  obtain ⟨h, g⟩ := Finset.mem_inter.mp hf
  exact Finset.mem_inter.mpr ⟨inside h, g⟩

end Retrieval

namespace Retrieval

/-- Normalized keys in priority order, with first occurrence winning. -/
def unseen {Key : Type} [DecidableEq Key] (seen : Finset Key) : List Key → List Key
  | [] => []
  | k :: ks => if k ∈ seen then unseen seen ks else k :: unseen (insert k seen) ks

theorem unseen_spec {Key : Type} [DecidableEq Key] (seen : Finset Key) (ks : List Key) :
    (unseen seen ks).Nodup ∧ ∀ k, k ∈ unseen seen ks ↔ k ∈ ks ∧ k ∉ seen := by
  induction ks generalizing seen with
  | nil => simp [unseen]
  | cons x xs ih =>
    by_cases h : x ∈ seen
    · rw [unseen, ite_eq_left h]
      refine ⟨(ih seen).1, fun k => ?_⟩
      rw [(ih seen).2, List.mem_cons]
      grind
    · rw [unseen, ite_eq_right h]
      obtain ⟨unique, members⟩ := ih (insert x seen)
      refine ⟨List.nodup_cons.mpr ⟨by simp [members], unique⟩, fun k => ?_⟩
      simp only [List.mem_cons, members, Finset.mem_insert]
      grind

theorem probe_budget {Key : Type} [DecidableEq Key] (ks : List Key) (n : ℕ) :
    let selected := (unseen ∅ ks).take n
    selected.Nodup ∧ selected.length ≤ n ∧ ∀ k ∈ selected, k ∈ ks := by
  dsimp only
  obtain ⟨unique, members⟩ := unseen_spec ∅ ks
  exact ⟨unique.sublist (List.take_sublist _ _), by simp,
    fun k h => ((members k).mp (List.mem_of_mem_take h)).1⟩

end Retrieval

namespace Retrieval

/-- An indexed region is translated by a constant. Within-region distances
and phrase positions are unchanged, even when earlier regions are absent. -/
theorem region_distance (base first last step : ℕ) :
    (base + first + step = base + last ↔ first + step = last) ∧
    base + last - (base + first) = last - first := by
  omega

/-- No valid proximity window (or adjacent phrase pair) can contain a
position on each side of a positive, sufficiently wide gap. -/
theorem separated_regions {used left right gap window : ℕ}
    (before : left < used) (after : used + gap ≤ right)
    (positive : 0 < gap) (bounded : window ≤ gap) :
    right - left > window ∧ left + 1 ≠ right := by
  omega

end Retrieval

namespace Retrieval

/-- Every emitted token consumes a field position, including a token
whose posting can be omitted for a fixed set of queries. -/
def positionsFor {Key : Type} [DecidableEq Key] (kept : Key → Bool)
    (needle : Key) (offset : ℕ) : List Key → List ℕ
  | [] => []
  | word :: rest =>
    let tail := positionsFor kept needle (offset + 1) rest
    if kept word && word == needle then offset :: tail else tail

theorem sparse_positions {Key : Type} [DecidableEq Key] (kept : Key → Bool)
    (needle : Key) (offset : ℕ) (words : List Key) :
    positionsFor kept needle offset words =
      if kept needle then positionsFor (fun _ => true) needle offset words else [] := by
  induction words generalizing offset with
  | nil => simp [positionsFor]
  | cons w ws ih =>
    by_cases same : w = needle
    · subst w
      cases h : kept needle <;> simp [positionsFor, ih, h]
    · cases h : kept needle <;> simp [positionsFor, ih, h, same]

/-- Ordered traversal gives identical per-document reductions without
assuming associativity, commutativity or exact floating-point arithmetic. -/
theorem ordered_norms {Key State : Type} [LinearOrder Key]
    (a b : List Key) (ha : a.Pairwise (· ≤ ·)) (hb : b.Pairwise (· ≤ ·))
    (same : a.Perm b) (step : State → Key → State) (start : State) :
    a.foldl step start = b.foldl step start := by
  have eq : a = b := List.Perm.eq_of_pairwise' ha hb same
  rw [eq]

end Retrieval

namespace Retrieval

/-- Pad missing hits with zero gain. Each observed hit is at least as
late as the corresponding ideal hit, so a decreasing discount bounds its
gain. The concrete floating-point logarithm is outside this model. -/
theorem ndcg_bounds {n : ℕ} (ideal actual : Fin n → ℚ)
    (nonneg : ∀ i, 0 ≤ actual i) (bounded : ∀ i, actual i ≤ ideal i)
    (positive : 0 < ∑ i, ideal i) :
    0 ≤ (∑ i, actual i) / (∑ i, ideal i) ∧
    (∑ i, actual i) / (∑ i, ideal i) ≤ 1 := by
  constructor
  · exact div_nonneg (Finset.sum_nonneg fun i _ => nonneg i) positive.le
  · have upper : (∑ i, actual i) ≤ (∑ i, ideal i) :=
      Finset.sum_le_sum fun i _ => bounded i
    simpa [div_self positive.ne'] using div_le_div_of_nonneg_right upper positive.le

end Retrieval

namespace Retrieval

/-- Offsets in a later text buffer are rebased by the length of the
earlier one. No additional bound is needed for a truncated final slice. -/
theorem appended_text {α : Type} (a b : List α) (start size : ℕ) :
    ((a ++ b).drop (a.length + start)).take size = (b.drop start).take size := by
  rw [← List.drop_drop]
  simp

/-- Combining adjacent records preserves byte equality when their split
is a source boundary. A preceding newline supplies that boundary. -/
theorem combined_lines {α : Type} (a b expectedA expectedB : List α)
    (boundary : a.length = expectedA.length) :
    a ++ b = expectedA ++ expectedB ↔ a = expectedA ∧ b = expectedB := by
  constructor
  · intro h
    have h₁ := congrArg (List.take a.length) h
    have h₂ := congrArg (List.drop a.length) h
    rw [List.take_left, boundary, List.take_left] at h₁
    rw [List.drop_left, boundary, List.drop_left] at h₂
    exact ⟨h₁, h₂⟩
  · rintro ⟨rfl, rfl⟩
    rfl

end Retrieval

namespace Retrieval

/-- An overapproximating filter can skip exact lookups on negatives.
False positives, including collisions, cannot change the surviving stream. -/
theorem guarded_lookup {Key Value : Type} (words : List Key)
    (lookup : Key → Option Value) (mayContain : Key → Bool)
    (covers : ∀ k, (lookup k).isSome → mayContain k) :
    (words.filterMap (fun k => if mayContain k then lookup k else none)) =
      words.filterMap lookup := by
  induction words with
  | nil => rfl
  | cons w ws ih =>
    cases h : lookup w with
    | none => simp [List.filterMap, ih, h]
    | some v =>
      have h₁ : mayContain w := covers w (by simp [h])
      simp [List.filterMap, ih, h, h₁]

end Retrieval

namespace Retrieval

/-- If each child's paths are ordered and sibling prefixes separate all
their descendants, flattening those visits already gives global order. -/
theorem ordered_subtrees {Path : Type} [LinearOrder Path] (children : List (List Path))
    (inside : ∀ child ∈ children, child.Pairwise (· ≤ ·))
    (between : children.Pairwise (fun a b => ∀ x ∈ a, ∀ y ∈ b, x ≤ y)) :
    children.flatten.Pairwise (· ≤ ·) := by
  induction children with
  | nil => simp
  | cons child rest ih =>
    obtain ⟨le, tail⟩ := List.pairwise_cons.mp between
    rw [List.flatten_cons, List.pairwise_append]
    refine ⟨inside child (by simp), ih (fun c hc => inside c (by simp [hc])) tail, ?_⟩
    intro x hx y hy
    obtain ⟨other, mem, hit⟩ := List.mem_flatten.mp hy
    exact le other mem x hx y hit

end Retrieval

namespace Retrieval.Heading

/-- Filename is field zero. Strictly sorted packed rows can answer the
    membership test from the first tag, without decoding positions. -/
theorem first_tag (tags : List ℕ) (sorted : tags.Pairwise (· < ·)) :
    tags.head? = some 0 ↔ 0 ∈ tags := by
  cases tags with
  | nil => simp
  | cons a rest =>
    have h := (List.pairwise_cons.mp sorted).1
    simp only [List.head?_cons, Option.some.injEq, List.mem_cons]
    constructor
    · exact fun eq => Or.inl eq.symm
    · rintro (eq | mem)
      · exact eq.symm
      · have := h 0 mem
        omega

/-- For one document, restrict the distinct query terms to those occurring
    in both the heading and the filename. The deferred update for its
    normalized stem fires at most once, even for a repeated heading word. -/
theorem unique_stem {α : Type} [DecidableEq α] (stem : α) (terms : List α)
    (unique : terms.Nodup) :
    terms.filter (· == stem) = if stem ∈ terms then [stem] else [] := by
  induction terms with
  | nil => simp
  | cons t rest ih =>
    obtain ⟨fresh, tail⟩ := List.nodup_cons.mp unique
    by_cases same : t = stem
    · subst t
      simp [ih tail, fresh]
    · simp [ih tail, same, Ne.symm same]

/-- Distributing the heading multiplier across explanation terms conserves
    the final score over exact rationals. -/
theorem score_explained (terms : List ℚ) (role prior : ℚ) :
    (terms.map (fun t => t * (role * (4/3)))).sum + prior =
      terms.sum * (4/3) * role + prior := by
  induction terms with
  | nil => simp
  | cons a rest ih =>
    simp only [List.map_cons, List.sum_cons]
    linarith

end Retrieval.Heading

namespace Retrieval.Paths

variable {Raw Path : Type} [DecidableEq Path]

/-- The resolver includes scope and source checks against a fixed tree.
    Any invalid record rejects the entire result. -/
def collect (resolve : Raw → Option Path) : List Raw → Option (Finset Path)
  | [] => some ∅
  | raw :: rest => do
    let p ← resolve raw
    let ps ← collect resolve rest
    pure (insert p ps)

theorem accepted (resolve : Raw → Option Path) (xs : List Raw) :
    (collect resolve xs).isSome ↔ ∀ x ∈ xs, (resolve x).isSome := by
  induction xs with
  | nil => simp [collect]
  | cons x xs ih =>
    cases r : resolve x with
    | none => simp [collect, r]
    | some p =>
      cases t : collect resolve xs <;> simp [collect, r, t, ← ih]

theorem exact_files (resolve : Raw → Option Path) (xs : List Raw) (s : Finset Path)
    (ok : collect resolve xs = some s) (p : Path) :
    p ∈ s ↔ ∃ x ∈ xs, resolve x = some p := by
  induction xs generalizing s with
  | nil => simp [collect] at ok; simp [← ok]
  | cons x xs ih =>
    cases r : resolve x with
    | none => simp [collect, r] at ok
    | some q =>
      cases t : collect resolve xs with
      | none => simp [collect, r, t] at ok
      | some rest =>
        simp [collect, r, t] at ok
        rw [← ok, Finset.mem_insert, ih rest t]
        simp [r, eq_comm]

/-- Spelling aliases, duplicates and input order do not change membership. -/
theorem same_set (resolve : Raw → Option Path) (xs ys : List Raw) (s t : Finset Path)
    (left : collect resolve xs = some s) (right : collect resolve ys = some t)
    (same : ∀ p, (∃ x ∈ xs, resolve x = some p) ↔ ∃ y ∈ ys, resolve y = some p) :
    s = t := by
  ext p
  rw [exact_files resolve xs s left, exact_files resolve ys t right, same]

end Retrieval.Paths

namespace Retrieval.Literals

/-- Building the stop set in input order makes the same exclusions as
    merging the words in any worker completion order. -/
theorem stop_order {Word : Type} [DecidableEq Word]
    (input workers candidates : List Word) (order : input.Perm workers) :
    candidates.filter (fun w => decide (w ∉ input.toFinset)) =
    candidates.filter (fun w => decide (w ∉ workers.toFinset)) := by
  have h : input.toFinset = workers.toFinset := by
    ext w
    simp only [List.mem_toFinset]
    exact order.mem_iff
  rw [h]

/-- At fixed priorities, increasing the probe budget never changes an
    earlier choice. The keys of the sorted candidates are normalized. -/
theorem extend_limit {Word : Type} (unique : List Word) (n m : ℕ) (le : n ≤ m) :
    (unique.take m).take n = unique.take n := by
  simp [List.take_take, min_eq_left le]

end Retrieval.Literals

namespace Retrieval.Query

/-- Each step can update term weights or add feedback. The text those
    weights came from is immutable. Both ordinary and cached consumers
    still observe each step's current weights. -/
theorem reuse_analysis {Text Hints Weights Output : Type}
    (parse : Text → Hints) (analysis : Hints)
    (steps : List (Text × Weights → Text × Weights))
    (preserve : ∀ update ∈ steps, ∀ state, (update state).1 = state.1)
    (consume : Hints → Weights → Output) (start : Text × Weights)
    (fresh : analysis = parse start.1) :
    ((steps.scanl (fun state update => update state) start).map
      (fun state => consume analysis state.2)) =
    ((steps.scanl (fun state update => update state) start).map
      (fun state => consume (parse state.1) state.2)) := by
  induction steps generalizing start with
  | nil => simp [fresh]
  | cons step rest ih =>
    have keep := preserve step (by simp) start
    have tail := ih (fun u hu => preserve u (by simp [hu])) (step start)
      (by rw [keep, fresh])
    simp only [List.scanl_cons, List.map_cons]
    exact congrArg₂ List.cons (by rw [fresh]) tail

end Retrieval.Query

namespace Retrieval.Query

/-- Streaming bounded counts of normalized tokens. It suffices to own
    the first copy of a key. Lookups need only agree on key equality. -/
def record {Word : Type} [DecidableEq Word] (cap : ℕ) (counts : Word → ℕ)
    (seen target : Word) : ℕ :=
  if seen = target then min cap (counts target + 1) else counts target

theorem stream_counts {Word : Type} [DecidableEq Word] (cap : ℕ) (words : List Word)
    (target : Word) (start : Word → ℕ) (bounded : start target ≤ cap) :
    words.foldl (record cap) start target = min cap (start target + words.count target) := by
  induction words generalizing start with
  | nil => simp [min_eq_right bounded]
  | cons first rest ih =>
    have next : record cap start first target ≤ cap := by
      unfold record
      split <;> omega
    rw [List.foldl_cons, ih _ next, List.count_cons]
    by_cases eq : first = target
    · simp [eq, record]
      omega
    · simp [eq, record]

end Retrieval.Query

namespace Retrieval.Nearby

/-- Intersection by probing a second list visits exactly the same IDs
    whichever list is shorter. No document can receive two boosts. -/
theorem intersect_once {Id : Type} [DecidableEq Id] (a b : List Id)
    (unique : a.Nodup) :
    (a.filter (· ∈ b)).Nodup ∧
    (a.filter (· ∈ b)).toFinset = (b.filter (· ∈ a)).toFinset := by
  refine ⟨unique.filter _, ?_⟩
  ext
  simp [and_comm]

def extra (gap width : ℕ) : ℚ :=
  if width ≤ gap then 4 / (16 + width : ℚ) else 0

theorem bounded (gap w : ℕ) : 0 ≤ extra gap w ∧ extra gap w ≤ 1 / 4 := by
  unfold extra
  split
  · constructor
    · exact div_nonneg (by norm_num) (by positivity)
    · rw [div_le_div_iff₀ (by positivity : 0 < (16 + w : ℚ)) (by norm_num : (0:ℚ) < 4)]
      linarith [(Nat.cast_nonneg w : (0:ℚ) ≤ w)]
  · norm_num

theorem narrower (gap a b : ℕ) (h : a ≤ b) : extra gap b ≤ extra gap a := by
  by_cases fits : b ≤ gap
  · simp only [extra, ite_eq_left fits, ite_eq_left (h.trans fits)]
    exact div_le_div_of_nonneg_left (by norm_num) (by positivity) (by gcongr)
  · simpa [extra, fits] using (bounded gap a).1

/-- A missing range has a gap after the last indexed token.
    Pairs straddling the break get zero extra weight. -/
theorem no_crossing (gap used left right : ℕ) (l : left < used)
    (r : used + gap ≤ right) : extra gap (right - left) = 0 := by
  exact ite_eq_right (by omega : ¬right - left ≤ gap)

theorem explained (gap w : ℕ) (terms : List ℚ) (stem role prior : ℚ) :
    let parts := (terms.map ((stem * role) * ·)).sum
    parts + extra gap w * parts + prior =
      terms.sum * stem * (1 + extra gap w) * role + prior := by
  dsimp
  rw [Retrieval.sum_explanations]
  ring

end Retrieval.Nearby

namespace Retrieval.Component

/-- For a fixed term, the streaming flag agrees with intersecting the
    standalone words and the token stream of named symbols. Repeated
    occurrences set the same flag, independent of the source order. -/
theorem mark {α : Type} [DecidableEq α] (plain seen : Bool) (term : α)
    (stream : List α) :
    stream.foldl (fun found part => found || (plain && decide (term = part))) seen = true ↔
    seen = true ∨ (plain = true ∧ term ∈ stream) := by
  induction stream generalizing seen with
  | nil => simp
  | cons part rest ih =>
    rw [List.foldl_cons, ih]
    simp only [Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq, List.mem_cons]
    tauto

/-- In exact arithmetic, recognizing the same word in an identifier raises
    its file contribution once, by half. Explicit symbols retain priority. -/
theorem ordered (weight : ℚ) (positive : 0 < weight) :
    weight < weight * (3 / 2) ∧ weight * (3 / 2) < weight * (19 / 10) ∧
    weight * (3 / 2) - weight = weight / 2 := by
  constructor
  · linarith
  constructor
  · linarith
  · ring

end Retrieval.Component

namespace Retrieval.Issue

/-- Additional file weight for backticked words absent from the heading. -/
def rarity (idf : ℚ) : ℚ := min 2 (max (1 / 2) (idf / 3))

theorem rarity_bounds (x : ℚ) : 1 / 2 ≤ rarity x ∧ rarity x ≤ 2 := by
  exact ⟨le_min (by norm_num) (le_max_left _ _), min_le_left _ _⟩

theorem rarity_pivot : rarity 3 = 1 := by norm_num [rarity]

/-- A rarer term cannot get a smaller factor. Even after discounting
    common terms, backticks still increase their unquoted weight. -/
theorem quoted_weight (x y weight : ℚ) (h : x ≤ y) (hw : 0 < weight) :
    weight < weight * (5/2) * rarity x ∧
    weight * (5/2) * rarity x ≤ weight * (5/2) * rarity y ∧
    weight * (5/2) * rarity y ≤ 5 * weight := by
  have pos : 0 ≤ weight * (5/2) := by positivity
  have inc : rarity x ≤ rarity y := by
    unfold rarity
    exact min_le_min (by rfl) (max_le_max (by rfl) (by linarith))
  refine ⟨?_, mul_le_mul_of_nonneg_left inc pos, ?_⟩
  · linarith [mul_le_mul_of_nonneg_left (rarity_bounds x).1 pos]
  · linarith [mul_le_mul_of_nonneg_left (rarity_bounds y).2 pos]

/-- Only a single heading occurrence moves to the component tier. -/
theorem heading_name (frequency : ℕ) (weight : ℚ) (hw : 0 < weight) :
    let credit := weight * (if frequency = 1 then 3 / 2 else 19 / 10)
    weight < credit ∧ credit ≤ weight * (19 / 10) ∧
      (credit < weight * (19 / 10) ↔ frequency = 1) := by
  have a : weight < weight * (3 / 2) := by linarith
  have b : weight * (3 / 2) < weight * (19 / 10) := by linarith
  by_cases h : frequency = 1 <;> simp [h, a, b, b.le, a.trans b]

end Retrieval.Issue

namespace Retrieval

/-- Three 10-bit extensions occupy the redundant count of an inline posting.
    The bias separates these from counts 1..3. The tag fits below the opening
    bit, and removing the bias and consuming three slots recovers the inputs. -/
theorem three_extensions (x y z : ℕ) (hx : x < 1024) (hy : y < 1024)
    (hz : z < 1024) :
    let tag := 3 + x + 1024 * (y + 1024 * z)
    3 ≤ tag ∧ tag < 2147483648 ∧ (tag = 3 ↔ x = 0 ∧ y = 0 ∧ z = 0) ∧
      (tag - 3) % 1024 = x ∧ (tag - 3) / 1024 % 1024 = y ∧
      (tag - 3) / 1024 / 1024 = z := by
  dsimp
  omega

/-- A partially consumed three-slot iterator observes the same suffix
    whether it stops at its remaining length or first caps that length. -/
theorem three_slot_fold {α β : Type} (hits : List α) (n : ℕ)
    (init : β) (visit : β → α → β) (h : hits.length ≤ 3) :
    ((hits.drop n).take 3).foldl visit init = (hits.drop n).foldl visit init := by
  have len : (hits.drop n).length ≤ 3 := by simp only [List.length_drop]; omega
  rw [List.take_of_length_le len]

end Retrieval

namespace Retrieval

/-- Given identical buckets for equal keys and exact equality within a
    bucket, the first matching ID is independent of the choice of bucket
    function. No assumption about collisions or the seed is needed. -/
theorem bucket_lookup {Key Bucket : Type} [DecidableEq Key] [DecidableEq Bucket]
    (bucket : Key → Bucket) (rows : List (Key × ℕ)) (key : Key) :
    (rows.filter (fun row => decide (bucket row.1 = bucket key))).find?
      (fun row => decide (row.1 = key)) =
    rows.find? (fun row => decide (row.1 = key)) := by
  induction rows with
  | nil => rfl
  | cons row rows ih =>
    by_cases same : row.1 = key
    · simp [same]
    · by_cases collision : bucket row.1 = bucket key <;>
        simp [List.find?, same, collision, ih]

end Retrieval

namespace Retrieval.TermBuffer

/-- Byte ranges emitted by successive pushes, starting after an arbitrary
    prefix. Empty words and coincident boundaries need no special case. -/
def ranges {α : Type} (offset : ℕ) : List (List UInt8 × α) → List ((ℕ × ℕ) × α)
  | [] => []
  | (word, value) :: rest =>
    let stop := offset + word.length
    ((offset, stop), value) :: ranges stop rest

def read {α : Type} (bytes : List UInt8) (row : (ℕ × ℕ) × α) : List UInt8 × α :=
  (((bytes.drop row.1.1).take (row.1.2 - row.1.1)), row.2)

/-- After arbitrary subsequent appends and any transformation of the builders,
    visiting the saved ranges recovers exactly the original keys and order. -/
theorem recover {α β : Type} (rows : List (List UInt8 × α)) (pre post : List UInt8)
    (finish : α → β) :
    let bytes := pre ++ (rows.map Prod.fst).flatten ++ post
    ((ranges pre.length rows).map (Prod.map id finish)).map (read bytes) =
      rows.map (Prod.map id finish) := by
  induction rows generalizing pre with
  | nil => rfl
  | cons item rest ih =>
    obtain ⟨word, value⟩ := item
    have tail := ih (pre ++ word)
    simp only [List.length_append, List.append_assoc] at tail
    simp only [ranges, List.map_cons, List.flatten_cons, List.append_assoc, tail]
    simp [read]

end Retrieval.TermBuffer

namespace Retrieval.Context

/-- A hit gets its guaranteed line and all extras except the share
    reserved for the other hits. Model only nonempty rankings. -/
def grant (budget later : ℕ) : ℕ :=
  if budget = 0 then 0
  else
    let extra := budget - (later + 1)
    1 + (extra - 2 * extra * later / (5 * (later + 1)))

theorem bounds (budget later : ℕ) :
    grant budget later ≤ budget ∧
    (0 < budget → 0 < grant budget later) ∧
    (later < budget → grant budget later + later ≤ budget) := by
  unfold grant
  split
  · omega
  · dsimp
    generalize 2 * (budget - (later + 1)) * later / (5 * (later + 1)) = reserve
    omega

/-- The cast to natural subtraction in the formula never truncates. -/
theorem deferred_le (extra later : ℕ) :
    2 * extra * later / (5 * (later + 1)) ≤ extra := by
  apply Nat.le_of_lt_succ
  rw [Nat.div_lt_iff_lt_mul (by omega : 0 < 5 * (later + 1))]
  nlinarith

theorem last (budget : ℕ) : grant budget 0 = budget := by
  simp [grant]
  split <;> omega

/-- Each entry is a capacity after source and byte clipping. The next
    request uses the actual remainder, regardless of the last grant. -/
def allocate : ℕ → List ℕ → List ℕ
  | _, [] => []
  | budget, cap :: rest =>
    let used := min cap (grant budget rest.length)
    used :: allocate (budget - used) rest

theorem within (budget : ℕ) (caps : List ℕ) :
    (allocate budget caps).sum ≤ budget := by
  induction caps generalizing budget with
  | nil => simp [allocate]
  | cons cap rest ih =>
    have bound := (bounds budget rest.length).1
    specialize ih (budget - min cap (grant budget rest.length))
    rw [allocate, List.sum_cons]
    omega

/-- If there are enough lines and each hit has at least one line of
    source, no hit is starved. -/
theorem covered (budget : ℕ) (caps : List ℕ) (enough : caps.length ≤ budget)
    (available : ∀ x ∈ caps, 0 < x) :
    ∀ x ∈ allocate budget caps, 0 < x := by
  induction caps generalizing budget with
  | nil => simp [allocate]
  | cons cap rest ih =>
    simp only [List.length_cons] at enough
    have h := bounds budget rest.length
    have pos := available cap (by simp)
    rw [allocate]
    simp only [List.forall_mem_cons]
    exact ⟨by omega, ih _ (by omega) (fun x hx => available x (by simp [hx]))⟩

/-- A nonempty answer with no clipping consumes the exact budget. -/
theorem full (budget cap n : ℕ) (room : budget ≤ cap) :
    (allocate budget (List.replicate (n + 1) cap)).sum = budget := by
  induction n generalizing budget with
  | zero => simp [allocate, last, min_eq_right room]
  | succ n ih =>
    rw [List.replicate_succ, allocate, List.sum_cons, List.length_replicate]
    rw [ih _ (by omega)]
    have h := (bounds budget (n + 1)).1
    omega

end Retrieval.Context

namespace Retrieval.Sample

/-- A scan restricted to unique paths in a fixed prepared tree cannot
    omit a path if its document count agrees with the prepared count. -/
theorem complete_scan (indexed prepared : Finset α)
    (inside : indexed ⊆ prepared) (count : indexed.card = prepared.card) :
    indexed = prepared := by
  exact Finset.eq_of_subset_of_card_le inside count.ge

/-- In each repository the two cohorts preserve the full issue order
    and share no issue identifiers, even when the repository is small. -/
theorem partition (ids : List α) (unique : ids.Nodup) (cap : ℕ) :
    ids.take cap ++ ids.drop cap = ids ∧
    List.Disjoint (ids.take cap) (ids.drop cap) := by
  have joined := List.take_append_drop cap ids
  exact ⟨joined, List.disjoint_of_nodup_append (by rwa [joined])⟩

/-- When sessions without probes score zero, the whole-cohort mean
    is the conditional mean scaled by the fraction with probes. -/
theorem coverage (whole active : Finset α) (sub : active ⊆ whole)
    (answered : active.card ≠ 0) (score : α → ℚ)
    (miss : ∀ i ∈ whole, i ∉ active → score i = 0) :
    (∑ i ∈ whole, score i) / (whole.card : ℚ) =
      (∑ i ∈ active, score i) / (active.card : ℚ) * (active.card / (whole.card : ℚ)) := by
  have h : (active.card : ℚ) ≠ 0 := by exact_mod_cast answered
  rw [← Finset.sum_subset sub miss, ← mul_div_assoc, div_mul_cancel₀ _ h]

end Retrieval.Sample

namespace Retrieval.Passage

def credit (terms : Finset α) (hits : α → Finset ℕ) (weight : α → ℕ)
    (width start : ℕ) : ℕ :=
  ∑ t ∈ terms, if ∃ e ∈ hits t, start < e ∧ e ≤ start + width then weight t else 0

/-- A noninitial window can first attain a maximum only when a term
    arrives at its right edge. Empty gaps require no work. -/
theorem right_edge (terms : Finset α) (hits : α → Finset ℕ) (weight : α → ℕ)
    (width start : ℕ) (pos : 0 < start)
    (increased : credit terms hits weight width (start-1) < credit terms hits weight width start) :
    ∃ t ∈ terms, start + width ∈ hits t := by
  by_contra missed
  apply Nat.not_le_of_lt increased
  unfold credit
  apply Finset.sum_le_sum
  intro t ht
  split
  · rename_i present
    obtain ⟨e, member, after, before⟩ := present
    have ne : e ≠ start + width := fun eq => missed ⟨t, ht, eq ▸ member⟩
    have prev : ∃ e ∈ hits t, start - 1 < e ∧ e ≤ start - 1 + width :=
      ⟨e, member, by omega, by omega⟩
    simp [prev]
  · exact Nat.zero_le _

/-- At a given right edge, superseded events can be discarded as long as
    each term retains its newest event. This applies both to expiration
    and to repeated occurrences on the same line. -/
theorem latest (seen : Finset ℕ) (start width last : ℕ) (member : last ∈ seen)
    (newest : ∀ e ∈ seen, e ≤ last) (before : last ≤ start + width) :
    (∃ e ∈ seen, start < e ∧ e ≤ start + width) ↔ start < last := by
  constructor
  · rintro ⟨e, he, lower, _⟩
    exact lt_of_lt_of_le lower (newest e he)
  · intro lower
    exact ⟨last, member, lower, before⟩

/-- If a term was already present, renewing its final occurrence cannot
    be the first time the score increases. All other live terms at this
    step were live at the preceding cut as well. -/
theorem renewed (before after : α → Finset ℕ) (terms : Finset α)
    (weight : α → ℕ) (width a b : ℕ) (forward : a ≤ b)
    (seen : ∀ t ∈ terms, ∀ e ∈ after t, b < e →
      ∃ prior ∈ before t, b < prior ∧ prior ≤ a + width) :
    credit terms after weight width b ≤ credit terms before weight width a := by
  unfold credit
  apply Finset.sum_le_sum
  intro t ht
  split
  · rename_i present
    obtain ⟨e, member, lower, _⟩ := present
    obtain ⟨p, hp, lo, hi⟩ := seen t ht e member lower
    have earlier : ∃ i ∈ before t, a < i ∧ i ≤ a + width := ⟨p, hp, by omega, hi⟩
    simp [earlier]
  · exact Nat.zero_le _

/-- Once the best window contains every scoring term including the optional
    location, continuing to tokenize cannot reveal a strictly better one. -/
theorem ceiling (terms : Finset α) (observed full : α → Finset ℕ) (weight : α → ℕ)
    (width best other : ℕ)
    (complete : credit terms observed weight width best = ∑ t ∈ terms, weight t) :
    credit terms full weight width other ≤ credit terms observed weight width best := by
  rw [complete]
  unfold credit
  exact Finset.sum_le_sum fun _ _ => by split <;> simp

/-- Restriction to a clipping interval preserves a global earliest peak
    whenever the peak is inside. Candidates at earlier byte offsets must
    have strictly less weight. -/
theorem reuse_peak (weight : ℕ → ℕ) (lo hi a b peak : ℕ)
    (inside : lo ≤ a ∧ a ≤ peak ∧ peak < b ∧ b ≤ hi)
    (largest : ∀ i, lo ≤ i → i < hi → weight i ≤ weight peak)
    (earliest : ∀ i, lo ≤ i → i < peak → weight i < weight peak) :
    a ≤ peak ∧ peak < b ∧
    (∀ i, a ≤ i → i < b → weight i ≤ weight peak) ∧
    (∀ i, a ≤ i → i < peak → weight i < weight peak) := by
  exact ⟨by omega, by omega, fun i left right => largest i (by omega) (by omega),
    fun i left right => earliest i (by omega) right⟩

end Retrieval.Passage

namespace Retrieval.Opening

/-- A nonempty sorted position list contributes once when a source token
    falls in the opening window, regardless of how many matches follow. -/
theorem first_only (first width : ℕ) (tail : List ℕ)
    (least : ∀ p ∈ tail, first ≤ p) :
    (∃ p ∈ (first :: tail), p < width) ↔ first < width := by
  constructor
  · rintro ⟨p, member, lt⟩
    rcases List.mem_cons.mp member with rfl | later
    · exact lt
    · exact Nat.lt_of_le_of_lt (least p later) lt
  · exact fun lt => ⟨first, by simp, lt⟩

/-- Recording occurrences as they arrive gives the same presence flag
    as testing the first position of the sorted content field at load. -/
theorem stream (ps : List ℕ) (seen : Bool) :
    ps.foldl (fun hit p => hit || decide (p < 32)) seen = true ↔
    seen = true ∨ ∃ p ∈ ps, p < 32 := by
  induction ps generalizing seen with
  | nil => simp
  | cons p ps ih =>
    rw [List.foldl_cons, ih]
    simp [or_assoc]

theorem packed_flag (freq : ℕ) (positive : 0 < freq) (fits : freq < 2^31)
    (flag : Bool) :
    let word := freq + if flag then 2^31 else 0
    (0 < word ∧ word < 2^32) ∧ word % 2^31 = freq ∧ (2^31 ≤ word ↔ flag = true) := by
  cases flag <;> simp <;> omega

/-- This is the raw per-term adjustment, before the file-level multipliers.
    An incomplete source or single-line query receives no credit. -/
theorem contribution (body total weight : ℚ) (issue complete : Bool) (first : ℕ)
    (positive : 0 ≤ weight) :
    let credit : ℚ := if issue && complete && decide (first < 32) then 1 / 4 else 0
    let score := weight * (total + (body + credit))
    weight * (total + body) ≤ score ∧ score ≤ weight * (total + body) + weight / 4 ∧
    (issue = false ∨ complete = false ∨ 32 ≤ first → score = weight * (total + body)) := by
  dsimp only
  split
  · rename_i h
    simp at h
    refine ⟨by linarith, by linarith, ?_⟩
    intro disabled
    rcases disabled with h' | h' | h'
    · simp_all
    · simp_all
    · omega
  · simp
    linarith

end Retrieval.Opening

namespace Retrieval.Component

private def keep (seen : List (List UInt8)) (token : List UInt8) :=
  if token ∈ seen then seen else seen ++ [token]

/-- Appending the exact token, the concatenation and each distinct part
    is equivalent to first-occurrence deduplication. The third component
    is empty for a pair. The width bound follows from ordered slices. -/
theorem short_stream (word a b c : List UInt8) (left : 0 < a.length)
    (right : 0 < b.length) (fits : (a ++ b ++ c).length ≤ word.length) :
    let joined := a ++ b ++ c
    let tail := if c = [] then [] else [c]
    ([word, joined, a, b] ++ tail).foldl keep [] =
      [word] ++ (if joined = word then [] else [joined]) ++ [a] ++
        (if b = a then [] else [b]) ++
        (if c = [] ∨ c = a ∨ c = b then [] else [c]) := by
  let j := a ++ b ++ c
  have shorter {p q : List UInt8} (h : p.length < q.length) : p ≠ q :=
    fun eq => (Nat.ne_of_lt h) (congrArg List.length eq)
  have width : j.length = a.length + b.length + c.length := by simp [j, Nat.add_assoc]
  change j.length ≤ word.length at fits
  have aw : a ≠ word := shorter (by omega)
  have aj : a ≠ j := shorter (by omega)
  have bw : b ≠ word := shorter (by omega)
  have bj : b ≠ j := shorter (by omega)
  have cw : c ≠ word := shorter (by omega)
  have cj : c ≠ j := shorter (by omega)
  dsimp only
  generalize h : a ++ b ++ c = joined
  change j = joined at h
  subst joined
  by_cases same : j = word <;> by_cases ab : b = a <;>
    by_cases empty : c = [] <;> simp_all [keep] <;> split <;> rfl

end Retrieval.Component

namespace Retrieval.Export

/-- A buffered writer can flush at any fragment boundary, including
    within a record. Model only successful writes. An error must be
    reported by the Rust caller, including at the final flush. -/
def send {Byte : Type} (state : List Byte × List Byte) (piece : List Byte × Bool) :
    List Byte × List Byte :=
  if piece.2 then (state.1 ++ state.2 ++ piece.1, [])
  else (state.1, state.2 ++ piece.1)

theorem flush {Byte : Type} (parts : List (List Byte × Bool))
    (written pending : List Byte) :
    let final := parts.foldl send (written, pending)
    final.1 ++ final.2 = written ++ pending ++ parts.flatMap Prod.fst := by
  induction parts generalizing written pending with
  | nil => simp
  | cons p ps ih =>
    rcases p with ⟨bytes, ready⟩
    cases ready <;> simp [send, ih, List.append_assoc]

end Retrieval.Export
