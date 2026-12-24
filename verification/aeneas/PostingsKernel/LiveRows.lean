import PostingsKernel.Overlay

/-! A forward posting map is indexed by document ID and term. Its reverse
    membership stores exactly the terms of each row. Edits below are the
    analyzer output after path deduplication and ID assignment. -/
namespace Retrieval.LiveRows

variable {Id Term Row : Type} [DecidableEq Id] [DecidableEq Term]

structure State (Id Term Row : Type) where
  atTerm : Id → Term → Option Row
  keys : Id → Finset Term

def consistent (s : State Id Term Row) : Prop :=
  ∀ id t, t ∈ s.keys id ↔ (s.atTerm id t).isSome

structure Edit (Id Term Row : Type) where
  id : Id
  values : Term → Option Row
  keys : Finset Term
  exactKeys : ∀ t, t ∈ keys ↔ (values t).isSome

/-- Remove each freshly encountered spelling from the retirement set. -/
theorem stale (keys : Finset Term) (terms : List Term) :
    terms.foldl (fun ks t => ks.erase t) keys = keys \ terms.toFinset := by
  induction terms generalizing keys with
  | nil => simp
  | cons t rest ih =>
    rw [List.foldl_cons, ih]
    ext w
    simp [and_assoc, and_left_comm]

/-- Update individual surviving postings and remove only stale memberships. -/
def applyEdit (s : State Id Term Row) (e : Edit Id Term Row) : State Id Term Row where
  atTerm i t := if i = e.id then
    if t ∈ s.keys i \ e.keys then none else (e.values t).or (s.atTerm i t)
    else s.atTerm i t
  keys i := if i = e.id then e.keys else s.keys i

def overwrite (old : Id → Term → Option Row) (e : Edit Id Term Row) : Id → Term → Option Row :=
  fun id => if id = e.id then e.values else old id

theorem replace (s : State Id Term Row) (ok : consistent s) (e : Edit Id Term Row) :
    (applyEdit s e).atTerm = overwrite s.atTerm e := by
  funext id t
  by_cases changed : id = e.id
  · subst id
    cases h : e.values t <;> cases old : s.atTerm e.id t <;>
      simp [applyEdit, overwrite, ok e.id, e.exactKeys, h, old, Option.or]
  · simp [applyEdit, overwrite, changed]

theorem preserve (s : State Id Term Row) (ok : consistent s) (e : Edit Id Term Row) :
    consistent (applyEdit s e) := by
  intro id t
  rw [replace s ok]
  by_cases changed : id = e.id
  · simp [applyEdit, overwrite, changed, e.exactKeys]
  · simp [applyEdit, overwrite, changed, ok id]

/-- Induct over arbitrary sequences, including repeated changes to one ID.
    An empty set of new postings models deletion. -/
theorem changes (steps : List (Edit Id Term Row)) (s : State Id Term Row) (ok : consistent s) :
    consistent (steps.foldl applyEdit s) ∧
    (steps.foldl applyEdit s).atTerm = steps.foldl overwrite s.atTerm := by
  induction steps generalizing s with
  | nil => exact ⟨ok, rfl⟩
  | cons e rest ih =>
    rw [List.foldl_cons, List.foldl_cons]
    obtain ⟨valid, equal⟩ := ih (applyEdit s e) (preserve s ok e)
    exact ⟨valid, equal.trans (by rw [replace s ok])⟩

def load (s : State Id Term Row) (w : Term) (values : Id → Option Row) : State Id Term Row where
  atTerm i t := if t = w then values i else s.atTerm i t
  keys i := if (values i).isSome then insert w (s.keys i) else s.keys i

omit [DecidableEq Id] in
/-- A projection can admit a previously absent term between edits. -/
theorem load_preserves (s : State Id Term Row) (ok : consistent s)
    (w : Term) (absent : ∀ i, s.atTerm i w = none) (values : Id → Option Row) :
    consistent (load s w values) := by
  intro id t
  by_cases same : t = w <;> cases found : values id <;>
    simp [load, same, ok id, absent, found]

/-- Copying a spelling between a shared dictionary and a document-local
    dictionary uses byte endpoints. Later appends preserve its exact bytes. -/
theorem spelling (before word after : List UInt8) :
    ((before ++ word ++ after).drop before.length).take
      ((before ++ word).length - before.length) = word := by
  simp [List.append_assoc]

/-- A merge can upsert directly whenever every retired old row
    either was absent already or has a replacement. -/
theorem skip_discard (retired : Bool) (base changes : Option Row)
    (covered : retired → base.isSome → changes.isSome) :
    Overlay.merge false base changes = Overlay.merge retired base changes := by
  cases retired <;> cases base <;> cases changes <;> simp_all [Overlay.merge]

end Retrieval.LiveRows
