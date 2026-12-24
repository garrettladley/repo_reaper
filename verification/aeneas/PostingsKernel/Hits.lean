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

def pairs : List ℕ → List ℕ
  | [] => []
  | [x] => [x]
  | x :: y :: xs => (x + 65536 * y) :: pairs xs

def halves (w : ℕ) : List ℕ := [w % 65536, w / 65536]

/-- Padding the final odd value with zero preserves all logical digits. -/
theorem pairs_exact (xs : List ℕ) (small : ∀ x ∈ xs, x < 65536) :
    (pairs xs).length = (xs.length + 1) / 2 ∧
      ((pairs xs).flatMap halves).take xs.length = xs := by
  induction xs using pairs.induct with
  | case1 => simp [pairs]
  | case2 x =>
    have h := small x (by simp)
    simp [pairs, halves, Nat.mod_eq_of_lt h]
  | case3 x y xs ih =>
    obtain ⟨len, restore⟩ := ih (fun v mem => small v (by simp [mem]))
    have h := small x (by simp)
    have low : (x + 65536 * y) % 65536 = x := by omega
    have high : (x + 65536 * y) / 65536 = y := by omega
    constructor
    · simp only [pairs, List.length_cons, len]
      omega
    · simp only [pairs, List.flatMap_cons, halves, low, high, List.cons_append,
        List.nil_append, List.length_cons, List.take_succ_cons]
      exact congrArg (fun l => x :: y :: l) restore

/-- A header contains the field and extent, followed by a logical count.
    Its payload is the first position followed by the remaining gaps. -/
structure Run (Meta Word : Type) where
  info : Meta
  payload : List Word

variable {Meta Word Acc : Type}

def visit (header : List Word → Option (Meta × ℕ × ℕ × List Word))
    (step : Acc → Meta → ℕ → Acc) : ℕ → Acc → List Word → Option Acc
  | 0, acc, ws => if ws.isEmpty then some acc else none
  | k + 1, acc, ws => do
    let (m, n, physical, rest) ← header ws
    if physical ≤ rest.length then
      visit header step k (step acc m n) (rest.drop physical)
    else none

/-- When each header describes the exact following payload, a summary
    fold may skip it entirely. The accumulator and folding function are
    arbitrary, so this preserves order even for non-associative scoring. -/
theorem visit_summary (rows : List (Run Meta Word)) (write : Run Meta Word → List Word)
    (packed : Run Meta Word → List Word)
    (header : List Word → Option (Meta × ℕ × ℕ × List Word))
    (exact : ∀ r ∈ rows, ∀ tail, header (write r ++ tail) =
      some (r.info, r.payload.length, (packed r).length, packed r ++ tail))
    (step : Acc → Meta → ℕ → Acc) (initial : Acc) :
    visit header step rows.length initial (rows.flatMap write) =
      some (rows.foldl (fun acc r => step acc r.info r.payload.length) initial) := by
  induction rows generalizing initial with
  | nil => rfl
  | cons r rs ih =>
    have first := exact r (by simp) (rs.flatMap write)
    have tail := ih (fun r' mem => exact r' (by simp [mem]))
    simp [List.flatMap_cons, visit, first, tail]

/-- Counting the observations across runs recovers the frequency. -/
theorem frequency (rows : List (Run Meta Word)) (n : ℕ) :
    rows.foldl (fun acc r => acc + r.payload.length) n =
      n + (rows.flatMap Run.payload).length := by
  induction rows generalizing n with
  | nil => simp
  | cons x xs ih => simp [ih, Nat.add_assoc]

end Retrieval.Hits

namespace Retrieval.Lengths

variable {Field : Type} [DecidableEq Field]

/-- The bounded representation uses zero for absence, so a real length of
    zero is stored as one. The executable kernel checks the word bounds. -/
inductive Table (Field : Type)
  | compact (slots : Field → ℕ)
  | wide (counts : Field → Option ℕ)

def unpack : ℕ → Option ℕ
  | 0 => none
  | n + 1 => some n

def view : Table Field → Field → Option ℕ
  | .compact slots => fun f => unpack (slots f)
  | .wide counts => counts

def put (s : Table Field) (item : Field × ℕ) : Table Field :=
  match s with
  | .compact slots =>
    if item.2 < 65535 then
      .compact (Function.update slots item.1 (item.2 + 1))
    else .wide (Function.update (view s) item.1 (some item.2))
  | .wide counts => .wide (Function.update counts item.1 (some item.2))

theorem put_eq (s : Table Field) (item : Field × ℕ) :
    view (put s item) = Function.update (view s) item.1 (some item.2) := by
  cases s with
  | wide counts => rfl
  | compact slots =>
    simp only [put]
    split
    · funext f
      by_cases same : f = item.1 <;> simp [view, same, Function.update, unpack]
    · rfl

/-- Replacing a wide value with a short value need not repack the table.
    Observations agree with a map after every sequence of writes. -/
theorem map_equivalence (items : List (Field × ℕ)) (s : Table Field) :
    view (items.foldl put s) =
      items.foldl (fun (m : Field → Option ℕ) p => Function.update m p.1 (some p.2)) (view s) := by
  induction items generalizing s with
  | nil => rfl
  | cons a rest ih => rw [List.foldl_cons, ih, put_eq, List.foldl_cons]

end Retrieval.Lengths
