import PostingsKernel.Retrieval

/-! Results of an ordered exact scan on a fixed checkout. -/
namespace Retrieval.Regex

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
