import PostingsKernel.Retrieval

/-! A fallback field scan first locates the next block opener. Search for
    line comments only through its first slash. Byte positions are relative
    to the current suffix. The block offset is shared by both scans. -/
namespace Retrieval.Comments

abbrev Bytes := List UInt8

/-- ASCII "#" or "//". The latter may end on the first slash of "/*". -/
def lineAt (bytes : Bytes) (i : ℕ) : Prop :=
  bytes[i]? = some 35 ∨ (bytes[i]? = some 47 ∧ bytes[i + 1]? = some 47)

def candidate (bytes : Bytes) (block : Option ℕ) (i : ℕ) : Prop :=
  lineAt bytes i ∨ block = some i

def earliest (eligible : ℕ → Prop) : Option ℕ → Prop
  | none => ∀ i, ¬ eligible i
  | some i => eligible i ∧ ∀ j < i, ¬ eligible j

def before (bytes : Bytes) : Option ℕ → Bytes
  | none => bytes
  | some b => bytes.take (b + 1)

theorem agree_through_block (bytes : Bytes) (b i : ℕ) (inside : i ≤ b) :
    candidate (before bytes (some b)) (some b) i ↔ candidate bytes (some b) i := by
  by_cases last : i = b
  · simp [last, candidate]
  · unfold candidate before lineAt
    rw [List.getElem?_take_of_lt (show i < b + 1 by omega),
        List.getElem?_take_of_lt (show i + 1 < b + 1 by omega)]

/-- The earliest start and the test for whether it is a block opener are
    unchanged. The result includes the case where no comment exists. -/
theorem preserve (bytes : Bytes) (block result : Option ℕ) :
    earliest (candidate (before bytes block) block) result ↔
      earliest (candidate bytes block) result := by
  cases block with
  | none => rfl
  | some b =>
    cases result with
    | none => constructor <;> intro absent <;> exact False.elim (absent b (Or.inr rfl))
    | some i =>
      by_cases inside : i ≤ b
      · simp only [earliest, agree_through_block bytes b i inside]
        apply and_congr_right
        intro _
        exact forall_congr' fun j => forall_congr' fun lt =>
          not_congr (agree_through_block bytes b j (by omega))
      · constructor <;> intro h <;> exact False.elim (h.2 b (by omega) (Or.inr rfl))

/-- After consuming the block opener, neither line-marker search can
    revisit the prefix in subsequent iterations on the same line. -/
theorem disjoint (bytes : Bytes) (b consumed : ℕ)
    (advanced : b + 2 ≤ consumed) :
    (before bytes (some b)).length + (bytes.drop consumed).length ≤ bytes.length := by
  simp only [before, List.length_take, List.length_drop]
  omega

end Retrieval.Comments
