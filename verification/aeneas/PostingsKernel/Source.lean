import PostingsKernel.Retrieval

/-! The source reader receives ordered blocks from the file. Model byte
    concatenation, scanning just the new block for NUL and the early UTF-8
    check. Operating system reads and the UTF-8 decoder are trusted. -/
namespace Retrieval.Source

abbrev Bytes := List UInt8

def extend (prior : Option Bytes) (block : Bytes) : Option Bytes :=
  if 0 ∈ block then none else prior.map (· ++ block)

theorem rejected (blocks : List Bytes) : blocks.foldl extend none = none := by
  induction blocks with
  | nil => rfl
  | cons block blocks ih =>
    have drop : extend none block = none := by simp [extend]
    rw [List.foldl_cons, drop, ih]

/-- No unread suffix can rescue a file after the first NUL. Otherwise
    arbitrary short reads leave the bytes in their original order. -/
theorem collected (blocks : List Bytes) (acc : Bytes) :
    blocks.foldl extend (some acc) =
      if 0 ∈ blocks.flatten then none else some (acc ++ blocks.flatten) := by
  induction blocks generalizing acc with
  | nil => simp
  | cons block blocks ih =>
    by_cases nul : 0 ∈ block
    · simp [List.foldl_cons, extend, nul, rejected]
    · simp [List.foldl_cons, extend, nul, ih, List.append_assoc]

/-- A truncated scalar at the boundary must be left for the final check.
    Only errors that exclude every suffix permit the early return. -/
theorem probe (valid definiteError : Bytes → Bool)
    (sound : ∀ p rest, definiteError p = true → valid (p ++ rest) = false)
    (first : Bytes) (rest : List Bytes) :
    (if definiteError first then none else
        ((first :: rest).foldl extend (some [])).filter valid) =
    (if 0 ∈ first ++ rest.flatten then none else
        (some (first ++ rest.flatten)).filter valid) := by
  rw [collected, List.flatten_cons, List.nil_append]
  by_cases nul : 0 ∈ first ++ rest.flatten
  · simp only [ite_eq_left nul]
    split <;> rfl
  · simp only [ite_eq_right nul]
    split
    next bad => simp [Option.filter, sound first rest.flatten bad]
    next => rfl

end Retrieval.Source

namespace Retrieval.Paths

/-- Check the number of distinct resolved keys before removing any
    context-only groups. An unchanged count rules out split aliases. -/
theorem distinct_groups {Raw Path : Type} [DecidableEq Path]
    (input : Finset Raw) (resolve : Raw → Path)
    (count : (input.image resolve).card = input.card) :
    Set.InjOn resolve input := by
  exact Finset.card_image_iff.mp count

variable {Part : Type}

/-- Paths are sequences of OS-normalized components. The descriptor path,
    type check and prohibition on following symlinks are OS assumptions. -/
def permitted (normal : Part → Prop) (root : List Part) (single : Option Part)
    (requested actual : List Part) : Prop :=
  actual.take root.length = root ∧
  actual.drop root.length = requested ∧
  (∀ part ∈ actual.drop root.length, normal part) ∧
  (∀ leaf, single = some leaf → actual = root ++ [leaf])

/-- Preflight the relative name, then check the complete path of the
    opened file. This authorizes exactly the same names as first checking
    the observed prefix and then comparing the stripped components. -/
theorem opened_path (normal : Part → Prop) (root : List Part) (single : Option Part)
    (requested actual : List Part) :
    permitted normal root single requested actual ↔
      (∀ part ∈ requested, normal part) ∧
      (∀ leaf, single = some leaf → requested = [leaf]) ∧
      actual = root ++ requested := by
  constructor
  · rintro ⟨head, tail, ok, file⟩
    have eq : actual = root ++ requested := by
      have h := List.take_append_drop root.length actual
      rw [head, tail] at h
      exact h.symm
    rw [tail] at ok
    refine ⟨ok, ?_, eq⟩
    intro leaf fixed
    have h := file leaf fixed
    rw [eq] at h
    exact List.append_cancel_left h
  · rintro ⟨ok, file, rfl⟩
    simpa [permitted] using And.intro ok file

end Retrieval.Paths

namespace Retrieval.Paths

/-- Treat an unsuccessful checked read as an absent fast resolution.
    A successful read must confirm the canonical name. Any incomplete
    or failed build is discarded before the canonical retry. -/
theorem checked_retry {Raw Path Result : Type} [DecidableEq Path]
    (fast canonical : Raw → Option Path) (input : List Raw)
    (build : Finset Path → Option Result)
    (checked : ∀ x ∈ input, ∀ p, fast x = some p → canonical x = some p) :
    ((collect fast input).bind build).or ((collect canonical input).bind build) =
      (collect canonical input).bind build := by
  have complete : ∀ xs : List Raw, (∀ x ∈ xs, x ∈ input) →
      ∀ s, collect fast xs = some s → collect canonical xs = some s := by
    intro xs
    induction xs with
    | nil => simp [collect]
    | cons x xs ih =>
      intro sub s success
      cases f : fast x with
      | none => simp [collect, f] at success
      | some p =>
        have c := checked x (sub x (by simp)) p f
        cases rest : collect fast xs with
        | none => simp [collect, f, rest] at success
        | some tail =>
          have same := ih (fun y h => sub y (by simp [h])) tail rest
          simpa [collect, c, same] using
            (show some (insert p tail) = some s from by
              simpa [collect, f, rest] using success)
  cases found : collect fast input with
  | none => simp
  | some s =>
    rw [complete input (fun _ h => h) s found]
    cases h : build s <;> simp [h]

end Retrieval.Paths
