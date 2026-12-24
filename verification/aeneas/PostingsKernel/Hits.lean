import PostingsKernel.Retrieval

/-! Each slot holds one (field, extent, position) triple. The local bit
    bounds and slot inverse are verified in the Rust kernel. This model
    composes slots, including the high count and the low-to-high order. -/
namespace Retrieval.Hits

def pack (base tag : ℕ) : List ℕ → ℕ
  | [] => tag
  | x :: xs => x + base * pack base tag xs

def read (base : ℕ) : ℕ → ℕ → List ℕ
  | 0, _ => []
  | k + 1, w => w % base :: read base k (w / base)

theorem roundtrip (base tag : ℕ) (xs : List ℕ) (pos : 0 < base)
    (valid : ∀ x ∈ xs, x < base) :
    pack base tag xs / (base ^ xs.length) = tag ∧
    read base xs.length (pack base tag xs) = xs := by
  induction xs with
  | nil => simp [pack, read]
  | cons x xs ih =>
    have bound := valid x (by simp)
    obtain ⟨hi, slots⟩ := ih (fun y hy => valid y (by simp [hy]))
    have step : pack base tag (x :: xs) / base = pack base tag xs := by
      rw [pack, Nat.add_mul_div_left _ _ pos, Nat.div_eq_of_lt bound, zero_add]
    constructor
    · rw [List.length_cons, pow_succ', ← Nat.div_div_eq_div_mul, step, hi]
    · rw [List.length_cons, read, step, slots, pack, Nat.add_mul_mod_self_left,
          Nat.mod_eq_of_lt bound]

/-- Reading the tag from the high nibble gives exactly the original number
    of fields, so every projection of the decoded list is preserved. -/
theorem inline_fields {α : Type} (base : ℕ) (xs : List ℕ) (pos : 0 < base)
    (fits : base ^ xs.length = 2 ^ 60) (valid : ∀ x ∈ xs, x < base)
    (project : List ℕ → α) :
    let w := pack base xs.length xs
    project (read base (w / 2 ^ 60) w) = project xs := by
  obtain ⟨tag, values⟩ := roundtrip base xs.length xs pos valid
  rw [fits] at tag
  dsimp only
  rw [tag, values]

/-- A header contains the field and extent, followed by a logical count.
    Its payload is the first position followed by the remaining gaps. -/
structure Run (Meta Word : Type) where
  info : Meta
  payload : List Word

variable {Meta Word Acc : Type}

def visit (header : List Word → Option (Meta × ℕ × List Word))
    (step : Acc → Meta → ℕ → Acc) : ℕ → Acc → List Word → Option Acc
  | 0, acc, ws => if ws.isEmpty then some acc else none
  | k + 1, acc, ws => do
    let (m, n, rest) ← header ws
    if n ≤ rest.length then
      visit header step k (step acc m n) (rest.drop n)
    else none

/-- When each header describes the exact following payload, a summary
    fold may skip it entirely. The accumulator and folding function are
    arbitrary, so this preserves order even for non-associative scoring. -/
theorem visit_summary (rows : List (Run Meta Word)) (write : Run Meta Word → List Word)
    (header : List Word → Option (Meta × ℕ × List Word))
    (exact : ∀ r ∈ rows, ∀ tail, header (write r ++ tail) =
      some (r.info, r.payload.length, r.payload ++ tail))
    (step : Acc → Meta → ℕ → Acc) (initial : Acc) :
    visit header step rows.length initial (rows.flatMap write) =
      some (rows.foldl (fun acc r => step acc r.info r.payload.length) initial) := by
  induction rows generalizing initial with
  | nil => rfl
  | cons r rs ih =>
    have first := exact r (by simp) (rs.flatMap write)
    have tail := ih (fun r' mem => exact r' (by simp [mem]))
    simp [List.flatMap_cons, visit, first, tail]

end Retrieval.Hits
