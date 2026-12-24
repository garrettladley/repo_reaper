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

end Retrieval.Hits
