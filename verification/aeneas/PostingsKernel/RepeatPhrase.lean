import PostingsKernel.TopK

/-! A key is a sequence of analyzed terms with resolved posting lists.
    Missing lists and singletons have already been filtered out. -/
namespace Retrieval.RepeatPhrase

variable {Key : Type}

/-- The per-phrase hit limit and saturating multiplication cannot change
    credit below the final cutoff. This includes zero copies. -/
theorem product (cap bound n copies : ℕ) (fits : cap ≤ bound) :
    min cap (min bound (min cap n * copies)) = min cap (n * copies) := by
  rcases Nat.eq_zero_or_pos copies with zero | pos
  · simp [zero]
  by_cases small : n ≤ cap
  · rw [min_eq_right small]
    omega
  · rw [min_eq_left (show cap ≤ n by omega)]
    have hn := Nat.le_mul_of_pos_right n pos
    have hc := Nat.le_mul_of_pos_right cap pos
    omega

/-- Code ranking accumulates one count per key and can return early. -/
def gather (cap bound : ℕ) (hits copies : Key → ℕ) : List Key → ℕ → ℕ
  | [], seen => min cap seen
  | k :: ks, seen =>
    let term := min bound (min cap (hits k) * copies k)
    let next := min bound (seen + term)
    if cap ≤ next then cap else gather cap bound hits copies ks next

theorem gather_sum (cap bound : ℕ) (hits copies : Key → ℕ) (table : List Key)
    (seen : ℕ) (fits : cap ≤ bound) :
    gather cap bound hits copies table seen =
      min cap (seen + (table.map (fun k => hits k * copies k)).sum) := by
  induction table generalizing seen with
  | nil => simp [gather]
  | cons k ks ih =>
    have eq := product cap bound (hits k) (copies k) fits
    rw [gather, List.map_cons, List.sum_cons]
    split
    · omega
    · rw [ih]
      omega

/-- If the repetition probe declines to group, independent slots with
    unit multiplicity give exactly the ungrouped credit. -/
theorem independent (cap bound : ℕ) (fits : cap ≤ bound) (hits : Key → ℕ)
    (keys : List Key) :
    gather cap bound hits (fun _ => 1) keys 0 = TopK.collectHits cap (keys.map hits) 0 := by
  rw [gather_sum _ _ _ _ _ _ fits, TopK.capped_hits]
  simp

/-- A run of identical keys needs only a count and one bonus. -/
theorem run {Value : Type} (n : ℕ) (key : Key) (bonus : Key → Value) :
    (List.replicate n key).map bonus = List.replicate n (bonus key) := by
  simp

variable [DecidableEq Key]

/-- The table may store keys in any order. Multiplicity preserves all
    capped hits, including overlapping windows in the original stream. -/
theorem capped (cap bound : ℕ) (fits : cap ≤ bound) (hits : Key → ℕ)
    (keys table : List Key) (unique : table.Nodup) (all : table.toFinset = keys.toFinset) :
    gather cap bound hits (fun k => keys.count k) table 0 =
      TopK.collectHits cap (keys.map hits) 0 := by
  rw [gather_sum _ _ _ _ _ _ fits, TopK.capped_hits,
    Finset.sum_list_map_count keys hits, ← all, List.sum_toFinset _ unique]
  simp only [smul_eq_mul, Nat.mul_comm]

/-- Proximity ranking looks up one cached bonus per original key and
    adds in query order. The step need not be associative or commutative. -/
theorem replay {Value State : Type} (keys table : List Key) (cover : keys ⊆ table)
    (bonus : Key → Value) (add : State → Value → State) (init : State) (missing : Value) :
    (((keys.map table.idxOf).map fun i => ((table.map bonus)[i]?).getD missing).foldl add init) =
      (keys.map bonus).foldl add init := by
  rw [List.map_map]
  congr 1
  apply List.map_congr_left
  intro k hk
  simp [List.getElem?_idxOf (cover hk)]

end Retrieval.RepeatPhrase
