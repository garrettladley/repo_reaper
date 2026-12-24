import Std

/-! The implicit row cursor returns a byte count and the number of line
    feeds still needed. Model a validated read window as a list of bytes.
    A split may occur inside a multibyte character. -/
namespace Retrieval.EventRanges

abbrev Bytes := List UInt8

def shift (n : Nat) (result : Nat × Nat) : Nat × Nat :=
  (n + result.1, result.2)

/-- Reference cursor, advancing one byte at a time. -/
def scan : Bytes → Nat → Nat × Nat
  | [], n => (0, n)
  | _ :: _, 0 => (0, 0)
  | b :: rest, n + 1 => shift 1 (scan rest (if b = 10 then n else n + 1))

@[simp] theorem scan_zero (bs : Bytes) : scan bs 0 = (0, 0) := by
  cases bs <;> rfl

theorem shift_one (n : Nat) (r : Nat × Nat) :
    shift 1 (shift n r) = shift (n + 1) r := by
  simp [shift, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]

/-- Both the growing probes and the bisections use this same rule.
    Equality keeps the left half, even when it ends in non-LF bytes. -/
theorem split_scan (left right : Bytes) (n : Nat) :
    scan (left ++ right) n =
      if left.count 10 < n then
        shift left.length (scan right (n - left.count 10))
      else scan left n := by
  induction left generalizing n with
  | nil =>
    cases n <;> simp [shift]
  | cons b bs ih =>
    cases n with
    | zero => simp
    | succ n =>
      by_cases lf : b = 10
      · subst b
        simp only [List.cons_append, scan, ite_true, List.count_cons_self, List.length_cons,
          Nat.add_lt_add_iff_right, Nat.add_sub_add_right, ih]
        split
        · apply shift_one
        · rfl
      · simp only [List.cons_append, scan, ite_eq_right lf, List.count_cons_of_ne lf,
          List.length_cons, ih]
        split
        · apply shift_one
        · rfl

theorem missing (bs : Bytes) (n : Nat) (short : bs.count 10 < n) :
    scan bs n = (bs.length, n - bs.count 10) := by
  simpa [short, scan, shift] using split_scan bs [] n

/-- The (n+1)st LF occurs exactly after a prefix containing n LFs. -/
theorem at_lf (before after : Bytes) :
    scan (before ++ 10 :: after) (before.count 10 + 1) = (before.length + 1, 0) := by
  rw [split_scan, ite_eq_left (by omega), Nat.add_sub_cancel_left]
  simp [scan, shift]

/-- If the count equals the ordinal, a reverse search for the final LF
    returns exactly the byte after the requested LF. -/
theorem last_lf (before after : Bytes) (last : 10 ∉ after) :
    scan (before ++ 10 :: after) ((before ++ 10 :: after).count 10) =
      (before.length + 1, 0) := by
  rw [List.count_append, List.count_cons_self, List.count_eq_zero.mpr last]
  exact at_lf before after

/-- Reusing the count of the parent when moving right gives the true
    count of the surviving interval and keeps a positive, valid ordinal. -/
theorem move_right (left right : Bytes) (n count : Nat)
    (total : count = (left ++ right).count 10)
    (target : left.count 10 < n) (fits : n ≤ count) :
    count - left.count 10 = right.count 10 ∧
    0 < n - left.count 10 ∧ n - left.count 10 ≤ right.count 10 := by
  rw [List.count_append] at total
  omega

inductive Parts where
  | leaf (bytes : Bytes)
  | split (left right : Parts)

def Parts.bytes : Parts → Bytes
  | .leaf bs => bs
  | .split left right => left.bytes ++ right.bytes

def Parts.seek : Parts → Nat → Nat × Nat
  | .leaf bs, n => scan bs n
  | .split left right, n =>
    let count := left.bytes.count 10
    if count < n then shift left.bytes.length (right.seek (n - count))
    else left.seek n

/-- Any finite sequence of prefix skips and subdivisions produces
    the same consumed bytes and remaining ordinal as a linear scan. -/
theorem seek_eq_scan (tree : Parts) (n : Nat) :
    tree.seek n = scan tree.bytes n := by
  induction tree generalizing n with
  | leaf => rfl
  | split left right ihl ihr =>
    simp only [Parts.seek, Parts.bytes, split_scan, ihl, ihr]

/-- Charge each left count its length and each final forward or reverse
    search at most the length of the leaf. -/
def Parts.cost : Parts → Nat → Nat
  | .leaf bs, _ => bs.length
  | .split left right, n =>
    let count := left.bytes.count 10
    left.bytes.length + if count < n then right.cost (n - count) else left.cost n

def Parts.halved : Parts → Prop
  | .leaf _ => True
  | .split left right =>
    left.bytes.length ≤ right.bytes.length ∧ left.halved ∧ right.halved

/-- The midpoint rounds down. Counting the left side costs no more
    than the part discarded, whichever side contains the target. -/
theorem bisection_cost (tree : Parts) (n : Nat) (h : tree.halved) :
    tree.cost n ≤ tree.bytes.length := by
  induction tree generalizing n with
  | leaf => exact Nat.le_refl _
  | split left right ihl ihr =>
    obtain ⟨small, hl, hr⟩ := h
    simp only [Parts.cost, Parts.bytes, List.length_append]
    split
    · exact Nat.add_le_add_left (ihr _ hr) _
    · exact Nat.add_le_add_left (Nat.le_trans (ihl n hl) small) _

/-- Before finding the LF, each complete probe is skipped once.
    The first probe estimates four bytes per LF with a 128-byte floor.
    Later probes double the previous width, already included in lo.
    Total bytes examined do not depend on the buffered suffix length. -/
theorem probe_cost (lo n gap : Nat) (tree : Parts) (h : tree.halved)
    (ordinal : n ≤ gap) (prior : lo < gap)
    (width : (lo = 0 ∧ tree.bytes.length ≤ max (4 * n) 128) ∨
      tree.bytes.length ≤ 2 * lo) :
    lo + tree.bytes.length + tree.cost n ≤ max (8 * gap) 256 := by
  have := bisection_cost tree n h
  omega

end Retrieval.EventRanges
