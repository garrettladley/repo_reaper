import PostingsKernel.Retrieval

/-! Correctness of lazy reads against a fixed snapshot. An edit can create,
replace, delete or leave a file untouched. The analyzer and document IDs
must be consistent between the snapshot and the replacement postings. -/
namespace Retrieval.Overlay

variable {Id Term Doc Row : Type}

inductive Edit (Doc : Type)
  | keep
  | delete
  | write (doc : Doc)

def update (base : Option Doc) : Edit Doc → Option Doc
  | .keep => base
  | .delete => none
  | .write d => some d

def merge (retired : Bool) (base changes : Option Row) : Option Row :=
  match changes with
  | some row => some row
  | none => if retired then none else base

def retired : Edit Doc → Bool
  | .keep => false
  | _ => true

def additions (extract : Doc → Term → Option Row) (t : Term) : Edit Doc → Option Row
  | .write doc => extract doc t
  | _ => none

/-- Filtering stale IDs and upserting replacements is equivalent to indexing
    the edited documents. In particular a replacement that omits a term
    cannot leave an old hit behind. -/
theorem edit_then_project (base : Id → Option Doc) (edits : Id → Edit Doc)
    (extract : Doc → Term → Option Row) (t : Term) :
    (fun id => merge (retired (edits id)) ((base id).bind (extract · t))
      (additions extract t (edits id))) =
    (fun id => (update (base id) (edits id)).bind (extract · t)) := by
  funext id
  cases edits id with
  | keep => simp [update, merge, retired, additions]
  | delete => simp [update, merge, retired, additions]
  | write d => cases h : extract d t <;> simp [update, merge, retired, additions, h]

/-- The resident row and pending replacement are both optional. In
    particular, repeated requests for a deleted term may still miss. -/
def resolve (removed : Bool) (base : Option Row) (state : Option Row × Option Row) :
    Option Row × Option Row :=
  if state.1.isSome then state else (merge removed base state.2, none)

theorem consume_once (removed : Bool) (base pending : Option Row) (n : ℕ) :
    (resolve removed base)^[n + 1] (none, pending) =
      (merge removed base pending, none) := by
  induction n with
  | zero => simp [resolve]
  | succ i ih =>
    rw [Function.iterate_succ_apply', ih]
    cases pending with
    | some row => simp [resolve, merge]
    | none => cases removed <;> cases base <;> simp [resolve, merge]

variable [DecidableEq Term]

/-- Resolving a new term moves its value to the resident map. A cached term
    can be requested repeatedly after consuming its pending changes. -/
def includeTerm (source cache : Term → Option Row) (t q : Term) : Option Row :=
  if q = t then source q else cache q

theorem extend (source cache : Term → Option Row) (requests : List Term) (q : Term) :
    requests.foldl (includeTerm source) cache q =
      if q ∈ requests then source q else cache q := by
  induction requests generalizing cache with
  | nil => simp
  | cons t rest ih =>
    rw [List.foldl_cons, ih]
    by_cases same : q = t <;> simp [same, includeTerm]

/-- With an unchanged checkout, paging in just the requested terms from
    one snapshot gives the same answer as a validated zero-edit overlay.
    The ranking function may depend on arbitrary shared corpus statistics. -/
theorem frozen {Stats Result : Type} (base : Id → Option Doc)
    (extract : Doc → Term → Option Row) (requests : List Term)
    (stats : Stats) (rank : Stats → List (Id → Option Row) → Result) :
    let source := fun id t => (base id).bind (extract · t)
    let resident := fun id =>
      requests.foldl (includeTerm (source id)) (fun _ => none)
    rank stats (requests.map (fun t id => resident id t)) =
      rank stats (requests.map (fun t id =>
        merge (retired (Edit.keep (Doc := Doc))) (source id t) (additions extract t .keep))) := by
  intro source resident
  apply congrArg (rank stats)
  apply List.map_congr_left
  intro t present
  funext id
  simp [resident, extend, present, retired, additions, merge]

end Retrieval.Overlay
