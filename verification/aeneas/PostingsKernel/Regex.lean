import PostingsKernel.Retrieval

/-! Results of an ordered exact scan on a fixed checkout. -/
namespace Retrieval.Regex

/-- A match whose language excludes LF belongs wholly to one side of
    every line separator. The matcher supplies the candidate windows. -/
theorem no_crossing (left right : List UInt8) (start width : ℕ)
    (clean : 10 ∉ ((left ++ 10 :: right).drop start).take width) :
    start + width ≤ left.length ∨ left.length < start := by
  by_contra! both
  have offset : start + (left.length - start) = left.length := by omega
  have inside : left.length - start < (((left ++ 10 :: right).drop start).take width).length := by
    simp
    omega
  apply clean
  have atLF : (((left ++ 10 :: right).drop start).take width)[left.length - start] = 10 := by
    simp [List.getElem_take, List.getElem_drop, offset]
  have member := List.getElem_mem inside
  rw [atLF] at member
  exact member

/-- Candidates are supplied in the engine's preference order. Each pair
    holds a start and exclusive end in global byte coordinates. -/
def nonoverlap (cursor : ℕ) : List (ℕ × ℕ) → List (ℕ × ℕ)
  | [] => []
  | m :: ms => if cursor ≤ m.1 then m :: nonoverlap m.2 ms else nonoverlap cursor ms

/-- With no boundary-dependent assertions, candidates in the two blocks
    retain their order. A hit before the boundary cannot suppress a later
    hit. In particular, the emitted list is identical including ties. -/
theorem separate (l r : List (ℕ × ℕ)) (cursor cut : ℕ)
    (before : cursor ≤ cut) (ends : ∀ m ∈ l, m.2 ≤ cut) (starts : ∀ m ∈ r, cut ≤ m.1) :
    nonoverlap cursor (l ++ r) = nonoverlap cursor l ++ nonoverlap cut r := by
  induction l generalizing cursor with
  | nil =>
    cases r with
    | nil => rfl
    | cons h t =>
      have begins := starts h (by simp)
      simp [nonoverlap, begins, before.trans begins]
  | cons h t ih =>
    have last := ends h (by simp)
    have rest : ∀ m ∈ t, m.2 ≤ cut := fun m hm => ends m (by simp [hm])
    by_cases eligible : cursor ≤ h.1
    · simp [nonoverlap, eligible, ih h.2 last rest]
    · simp [nonoverlap, eligible, ih cursor before rest]

variable {Doc Hit Query : Type}

/-- Skipping a file with no hits preserves the entire sequence, including
    order, duplicates and empty matches. A positive candidate can be a miss. -/
theorem verified_scan (matchesFor : Doc → List Hit) (keep : Doc → Bool)
    (docs : List Doc) (sound : ∀ d ∈ docs, matchesFor d ≠ [] → keep d) :
    (docs.filter keep).flatMap matchesFor = docs.flatMap matchesFor := by
  induction docs with
  | nil => rfl
  | cons d ds ih =>
    have tail := ih (fun x hx => sound x (List.mem_cons_of_mem d hx))
    by_cases pos : keep d
    · simp [pos, tail]
    · have empty : matchesFor d = [] := by
        by_contra ne
        exact pos (sound d (by simp) ne)
      simp [pos, tail, empty]

/-- Each request has its own plan. Filtering once per request on the same
    checkout yields exactly the independent scans in input order. -/
theorem batch (run : Query → Doc → List Hit) (keep : Query → Doc → Bool)
    (docs : List Doc) (requests : List Query)
    (sound : ∀ q ∈ requests, ∀ d ∈ docs, run q d ≠ [] → keep q d) :
    requests.map (fun q => (docs.filter (keep q)).flatMap (run q)) =
    requests.map (fun q => docs.flatMap (run q)) := by
  apply List.map_congr_left
  intro q hq
  exact verified_scan _ _ _ (sound q hq)

end Retrieval.Regex

namespace Retrieval.Regex

/-- Binary folds include both the empty intersection (true) and union
    (false). The shape proof supplies the exact requirements on grams. -/
inductive Formula (Gram : Type)
  | yes | no | test (g : Gram)
  | both (l r : Formula Gram)
  | either (l r : Formula Gram)

variable {Gram : Type}

def holds (present : Gram → Prop) : Formula Gram → Prop
  | .yes => True
  | .no => False
  | .test g => present g
  | .both l r => holds present l ∧ holds present r
  | .either l r => holds present l ∨ holds present r

theorem conservative (actual possible : Gram → Prop)
    (includes : ∀ g, actual g → possible g) (plan : Formula Gram) :
    holds actual plan → holds possible plan := by
  induction plan with
  | yes => exact id
  | no => exact id
  | test g => exact includes g
  | both _ _ l r => exact fun h => ⟨l h.1, r h.2⟩
  | either _ _ l r => exact fun h => Or.imp l r h

/-- Three consecutive characters have three consecutive encoded bytes at
    their start for any per-character encoding with nonempty codewords. -/
theorem triple_prefix {C B : Type} (encode : C → List B)
    (nonempty : ∀ c, 0 < (encode c).length) (before after : List C) (x y z : C) :
    ∃ left right : List B,
      let gram := [x,y,z].flatMap encode
      (gram.take 3).length = 3 ∧
      (before ++ [x,y,z] ++ after).flatMap encode = left ++ gram.take 3 ++ right := by
  let gram := [x,y,z].flatMap encode
  have bound : 3 ≤ gram.length := by
    simp [gram]
    have := nonempty x
    have := nonempty y
    have := nonempty z
    omega
  refine ⟨before.flatMap encode, gram.drop 3 ++ after.flatMap encode, ?_⟩
  change (gram.take 3).length = 3 ∧ _ = _ ++ gram.take 3 ++ _
  constructor
  · rw [List.length_take, min_eq_left bound]
  · rw [List.flatMap_append, List.flatMap_append, ← List.append_assoc _ (gram.drop 3),
      List.append_assoc _ (gram.take 3) (gram.drop 3), List.take_append_drop]
end Retrieval.Regex

namespace Retrieval.Regex

/-- Any byte window taken from a required run, at any offset and width,
    occurs in the encoded source. The premise factors encoding over the
    character concatenation. -/
theorem run_windows {C B : Type} (encode : C → List B)
    (before run after : List C) (start width : ℕ) :
    ∃ left right : List B,
      (before ++ run ++ after).flatMap encode =
        left ++ ((run.flatMap encode).drop start).take width ++ right := by
  let bytes := run.flatMap encode
  refine ⟨before.flatMap encode ++ bytes.take start,
          (bytes.drop start).drop width ++ after.flatMap encode, ?_⟩
  rw [List.flatMap_append, List.flatMap_append, ← List.append_assoc _ ((bytes.drop start).drop width),
      List.append_assoc _ _ ((bytes.drop start).drop width), List.take_append_drop,
      List.append_assoc _ (bytes.take start), List.take_append_drop]

end Retrieval.Regex
