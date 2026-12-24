import Std

/-! A distance bonus is observable only if a position from every term
    lies in one interval of width at most the query window. Positions
    are decoded natural numbers bounded by the unsigned position limit. -/
namespace Retrieval.BoundProximity

structure Row where
  first : Nat
  rest : List Nat
  sorted : ∀ x ∈ rest, first ≤ x

def Row.hit (r : Row) (floor lo hi : Nat) : Prop :=
  ∃ x ∈ r.first :: r.rest, floor ≤ x ∧ lo ≤ x ∧ x ≤ hi

def step (window : Nat) (bounds : Nat × Nat) (r : Row) : Nat × Nat :=
  (max bounds.1 r.first, if r.rest.isEmpty then min bounds.2 (r.first + window) else bounds.2)

def bounds (rows : List Row) (window cap : Nat) :=
  rows.foldl (step window) (0, cap)

/-- The upper bound starts at the largest representable position.
    Taking a minimum with it subsumes saturating the addition. -/
theorem saturation (limit cap p window : Nat) (fits : limit ≤ cap) :
    min limit (min cap (p + window)) = min limit (p + window) := by omega

/-- Any admissible interval satisfies the accumulated bounds, even when
    only an initial segment of the rows has been examined. -/
theorem constrain (rows : List Row) (b : Nat × Nat) {lo hi window : Nat}
    (within : b.1 ≤ hi ∧ hi ≤ b.2) (narrow : hi - lo ≤ window)
    (hits : ∀ r ∈ rows, r.hit 0 lo hi) :
    (rows.foldl (step window) b).1 ≤ hi ∧ hi ≤ (rows.foldl (step window) b).2 := by
  induction rows generalizing b with
  | nil => exact within
  | cons r rs ih =>
    rw [List.foldl_cons]
    apply ih _ _ (fun s hs => hits s (List.mem_cons_of_mem _ hs))
    obtain ⟨x, hx, _, left, right⟩ := hits r (List.mem_cons_self ..)
    have first : r.first ≤ x := by
      rcases List.mem_cons.mp hx with eq | mem
      · exact Nat.le_of_eq eq.symm
      · exact r.sorted x mem
    simp only [step]
    split
    · rename_i empty
      have same : x = r.first := by simpa [List.isEmpty_iff.mp empty] using hx
      omega
    · omega

def feasible (rows : List Row) (floor cap width : Nat) : Prop :=
  ∃ lo hi, lo ≤ hi ∧ hi ≤ cap ∧ hi - lo = width ∧ ∀ r ∈ rows, r.hit floor lo hi

theorem conflict (prefixRows tail : List Row) {window cap width : Nat}
    (bad : (bounds prefixRows window cap).2 < (bounds prefixRows window cap).1)
    (narrow : width ≤ window) :
    ¬ feasible (prefixRows ++ tail) 0 cap width := by
  rintro ⟨lo, hi, _, fits, rfl, hits⟩
  have h := constrain prefixRows (0, cap) ⟨Nat.zero_le hi, fits⟩ narrow
    (fun r hr => hits r (List.mem_append_left _ hr))
  exact Nat.not_lt_of_ge (Nat.le_trans h.1 h.2) bad

def threshold (rows : List Row) (window cap : Nat) :=
  (bounds rows window cap).1 - window

/-- Seeking each row to the threshold preserves every admissible width.
    The retained occurrence can be strictly greater than the threshold. -/
theorem retain (rows : List Row) {window cap width : Nat} (narrow : width ≤ window) :
    feasible rows 0 cap width ↔ feasible rows (threshold rows window cap) cap width := by
  constructor
  · rintro ⟨lo, hi, ordered, fits, rfl, hits⟩
    have lower := (constrain rows (0, cap) ⟨Nat.zero_le hi, fits⟩ narrow hits).1
    refine ⟨lo, hi, ordered, fits, rfl, fun r hr => ?_⟩
    obtain ⟨x, hx, _, left, right⟩ := hits r hr
    exact ⟨x, hx, by unfold threshold bounds; omega, left, right⟩
  · rintro ⟨lo, hi, ordered, fits, rfl, hits⟩
    refine ⟨lo, hi, ordered, fits, rfl, fun r hr => ?_⟩
    obtain ⟨x, hx, _, left, right⟩ := hits r hr
    exact ⟨x, hx, Nat.zero_le x, left, right⟩

theorem exhausted (rows : List Row) (r : Row) (mem : r ∈ rows)
    {window cap width : Nat} (narrow : width ≤ window)
    (empty : ∀ x ∈ r.first :: r.rest, x < threshold rows window cap) :
    ¬ feasible rows 0 cap width := by
  intro cover
  obtain ⟨_, _, _, _, _, hits⟩ := (retain rows narrow).mp cover
  obtain ⟨x, hx, ge, _, _⟩ := hits r mem
  exact Nat.not_lt_of_ge ge (empty x hx)

def optimal (rows : List Row) (floor cap width : Nat) : Prop :=
  feasible rows floor cap width ∧ ∀ w, feasible rows floor cap w → width ≤ w

/-- The two minimum spans either agree exactly or both contribute zero.
    No arithmetic properties of the scoring function are required. -/
theorem observable {Score : Type} (bonus : Nat → Score) (zero : Score)
    {rows : List Row} {window cap before after : Nat}
    (old : optimal rows 0 cap before)
    (new : optimal rows (threshold rows window cap) cap after) :
    (if before ≤ window then bonus before else zero) =
      (if after ≤ window then bonus after else zero) := by
  by_cases small : before ≤ window
  · have h := new.2 before ((retain rows small).mp old.1)
    have k := old.2 after ((retain rows (Nat.le_trans h small)).mpr new.1)
    rw [Nat.le_antisymm k h]
  · have large : ¬ after ≤ window :=
      fun fit => small (Nat.le_trans (old.2 after ((retain rows fit).mpr new.1)) fit)
    simp [small, large]

/-- The reused list vector is in query order at score time. Folding in
    that order needs no associativity assumption about floating point. -/
theorem reuse {Key Posting State : Type} (keys : List Key) (resolve : Key → Posting)
    (score : State → Key → Posting → State) (init : State) :
    (keys.zip (keys.map resolve)).foldl (fun acc p => score acc p.1 p.2) init =
      keys.foldl (fun acc k => score acc k (resolve k)) init := by
  induction keys generalizing init with
  | nil => rfl
  | cons k ks ih => exact ih _

end Retrieval.BoundProximity
