import PostingsKernel.Retrieval

/-! Query heading selection. The classifier is a parameter so a change
    to markup recognition cannot discard or reorder search terms. -/
namespace Retrieval.Heading
variable {Line : Type} (prefixLine : Line → Bool)

/-- Streaming with a single pending flag and one line of lookahead. -/
def mark : List Line → Bool → List (Line × Bool)
  | [], _ => []
  | x :: xs, pending =>
    let title := pending && (xs.isEmpty || !prefixLine x)
    (x, title) :: mark xs (pending && !title)

/-- The first non-introductory line, falling back to the last line. -/
def choose (x : Line) : List Line → Line
  | [] => x
  | y :: ys => if prefixLine x then choose y ys else x

theorem preserve (xs : List Line) (pending : Bool) :
    (mark prefixLine xs pending).map Prod.fst = xs := by
  induction xs generalizing pending with
  | nil => rfl
  | cons x xs ih => simp [mark, ih]

theorem selected (x : Line) (xs : List Line) (pending : Bool) :
    ((mark prefixLine (x :: xs) pending).filter Prod.snd).map Prod.fst =
      if pending then [choose prefixLine x xs] else [] := by
  induction xs generalizing x pending with
  | nil => cases pending <;> simp [mark, choose]
  | cons y ys ih =>
    rw [mark, List.filter_cons]
    cases pending <;> cases p : prefixLine x <;> simp [choose, p, ih]

theorem words {Word : Type} (tokenize : Line → List Word) (xs : List Line) :
    (mark prefixLine xs true).flatMap (fun p => tokenize p.1) = xs.flatMap tokenize := by
  have h := congrArg (List.flatMap tokenize) (preserve prefixLine xs true)
  simpa [List.flatMap_map, Function.comp_def] using h

end Retrieval.Heading

namespace Retrieval.Inline

/-- Count whitespace-separated words before the section. When a marker
    comes late, keep a short lead. The split is between complete words.
    Tokenization within each word is arbitrary. -/
theorem split {Word Token : Type} (words : List Word) (tokens : Word → List Token)
    (lead marker : ℕ) (enough : 2 * lead ≤ words.length)
    (minimum : 2 ≤ lead) (after : 2 ≤ marker) (inside : marker < words.length) :
    let atWord := if 2 * lead < marker then lead else marker
    let title := words.take atWord
    let body := words.drop atWord
    2 ≤ title.length ∧ title.length ≤ 2 * lead ∧ body ≠ [] ∧
      title.flatMap tokens ++ body.flatMap tokens = words.flatMap tokens := by
  dsimp only
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [List.length_take]; split <;> omega
  · rw [List.length_take]; split <;> omega
  · intro empty
    have h := congrArg List.length empty
    rw [List.length_drop, List.length_nil] at h
    split at h <;> omega
  · rw [← List.flatMap_append, List.take_append_drop]

end Retrieval.Inline

namespace Retrieval.SourceSymbol

/-- The reuse test need only imply equal inputs, so comparing the address
    and length of live immutable slices may miss a hit without changing
    classification. Both true and false results can be reused. -/
def memo {α : Type} (same : α → α → Bool) (classify : α → Bool) :
    Option (α × Bool) → List α → List Bool
  | _, [] => []
  | prev, x :: xs =>
    let value := match prev with
      | none => classify x
      | some (y, cached) => if same y x then cached else classify x
    value :: memo same classify (some (x,value)) xs

theorem exact_results {α : Type} (same : α → α → Bool) (classify : α → Bool)
    (sound : ∀ a b, same a b = true → a = b) (xs : List α) (before : Option (α × Bool))
    (valid : ∀ y v, before = some (y,v) → v = classify y) :
    memo same classify before xs = xs.map classify := by
  induction xs generalizing before with
  | nil => rfl
  | cons x xs ih =>
    have tail := ih (some (x,classify x)) (by simp +contextual)
    cases before with
    | none => simp [memo, tail]
    | some pair =>
      rcases pair with ⟨y,v⟩
      have h := valid y v rfl
      by_cases hit : same y x = true
      · have eq := sound y x hit
        subst y
        simp [memo, hit, h, tail]
      · simp [memo, hit, tail]

end Retrieval.SourceSymbol
