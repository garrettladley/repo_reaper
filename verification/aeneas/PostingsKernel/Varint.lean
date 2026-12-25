import PostingsKernel.Retrieval

/-! Canonical variable-byte words. The machine range checks and the short
    header reader are verified on the executable Rust in the position kernel. -/
namespace Retrieval.Varint

def encode (n : ℕ) : List ℕ :=
  if n < 128 then [n]
  else (128 + n % 128) :: encode (n / 128)
termination_by n
decreasing_by omega

def read : List ℕ → Option (ℕ × List ℕ)
  | [] => none
  | b :: tail =>
    if b < 128 then some (b, tail)
    else (read tail).map fun (n, rest) => (b - 128 + 128 * n, rest)

/-- The next word starts at precisely the returned suffix. -/
theorem read_encode (n : ℕ) (suffix : List ℕ) :
    read (encode n ++ suffix) = some (n, suffix) := by
  induction n using Nat.strong_induction_on with
  | ind n ih =>
    rw [encode]
    split
    · rename_i small
      simp [read, small]
    · have large : ¬128 + n % 128 < 128 := by omega
      rw [List.cons_append, read, ite_eq_right large, ih (n / 128) (by omega)]
      simp [Nat.mod_add_div]

theorem length_bound (k n : ℕ) (fits : n < 128 ^ (k + 1)) :
    (encode n).length ≤ k + 1 := by
  induction k generalizing n with
  | zero =>
    have small : n < 128 := by simpa using fits
    rw [encode, ite_eq_left small]
    simp
  | succ k ih =>
    rw [encode]
    split
    · simp
    · rw [List.length_cons]
      apply Nat.succ_le_succ
      apply ih
      rw [Nat.div_lt_iff_lt_mul (by decide)]
      simpa only [pow_succ] using fits

theorem u32_fits (n : ℕ) (fits : n < 2^32) : (encode n).length ≤ 5 :=
  length_bound 4 n (by norm_num at *; omega)

end Retrieval.Varint
