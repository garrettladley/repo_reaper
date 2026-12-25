import PostingsKernel.Retrieval

/-! The source reader receives ordered blocks from the file. Model byte
    concatenation, scanning just the new block for NUL and the early UTF-8
    check. Operating system reads and the UTF-8 decoder are trusted. -/
namespace Retrieval.Source

abbrev Bytes := List UInt8

/-- The hint scanner carries open quotes and block comments across lines.
    The independent quality accumulator also includes a line number.
    Advancing both once per line preserves each entire final state. -/
theorem analyze_once {Line H Q : Type} (hint : H → Line → H) (quality : Q → Line → Q)
    (lines : List Line) (h : H) (q : Q) :
    lines.foldl (fun (s : H × Q) line => (hint s.1 line, quality s.2 line)) (h, q) =
      (lines.foldl hint h, lines.foldl quality q) := by
  induction lines generalizing h q with
  | nil => rfl
  | cons line rest ih => exact ih (hint h line) (quality q line)

/-- Reuse the ASCII prefix already removed by lexical analysis before
    trimming the remaining Unicode whitespace for the quality flags. -/
theorem share_trim {Char : Type} (ascii white : Char → Bool)
    (sub : ∀ c, ascii c = true → white c = true) (line : List Char) :
    (line.dropWhile ascii).dropWhile white = line.dropWhile white := by
  induction line with
  | nil => rfl
  | cons c cs ih =>
    cases a : ascii c with
    | false => simp [List.dropWhile, a]
    | true => simp [List.dropWhile, a, sub c a, ih]

/-- Advancing past a block without an opener preserves the absolute
    position of the first candidate. This includes the one-past-end
    sentinel and a candidate that needs the preceding byte for context. -/
theorem skip_ordinary (opens : UInt8 → Bool) (block rest : Bytes)
    (ordinary : ∀ b ∈ block, opens b = false) :
    (block ++ rest).findIdx opens = block.length + rest.findIdx opens ∧
      (block ++ rest).drop ((block ++ rest).findIdx opens) =
        rest.drop (rest.findIdx opens) := by
  have same : (block ++ rest).findIdx opens = block.length + rest.findIdx opens := by
    induction block with
    | nil => simp
    | cons b bs ih =>
      have tail := ih (fun c h => ordinary c (by simp [h]))
      simp [List.findIdx_cons, ordinary b (by simp), tail, Nat.add_right_comm]
  refine ⟨same, ?_⟩
  rw [same, ← List.drop_drop]
  simp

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

/-- A short first block can finish at EOF. A full block is followed by
    more reads, with an incomplete scalar deferred to the final decoder.
    Grouping short reads in a probe buffer preserves the accepted text. -/
theorem staged_read (valid definiteError : Bytes → Bool)
    (sound : ∀ p rest, definiteError p = true → valid (p ++ rest) = false)
    (first rest : List Bytes) (cap : ℕ)
    (eof : first.flatten.length < cap → rest = []) :
    (if first.flatten.length < cap then (first.foldl extend (some [])).filter valid
      else if definiteError first.flatten then none
      else ((first.flatten :: rest).foldl extend (some [])).filter valid) =
    ((first ++ rest).foldl extend (some [])).filter valid := by
  by_cases short : first.flatten.length < cap
  · rw [ite_eq_left short, eof short, List.append_nil]
  · rw [ite_eq_right short, probe valid definiteError sound, collected, List.flatten_append,
        List.nil_append]
    split <;> rfl

/-- Each entry maps a block of 256 code points to a shared 64-byte page.
    Given equality of the stored and generated pages, indexing by byte
    and lane recovers the original code point's category. The bit-level
    unpacking is checked separately in the Rust kernel. -/
theorem unicode_page {Byte Class : Type} (category : Nat → Class)
    (unpack : Byte → Nat → Class) (page : Nat → Nat) (data : Nat → Byte)
    (blocks : Nat) (valid : ∀ p, p < 4352 → page p < blocks)
    (generated : ∀ p, p < 4352 → ∀ b, b < 64 → ∀ lane, lane < 4 →
      unpack (data (page p * 64 + b)) lane = category (p * 256 + b * 4 + lane))
    (code : Nat) (scalar : code < 1114112) :
    let p := code / 256
    let b := code % 256 / 4
    p * 2 + 1 < 8704 ∧ page p * 64 + b < blocks * 64 ∧
      unpack (data (page p * 64 + b)) (code % 4) = category code := by
  dsimp only
  have p : code / 256 < 4352 := by omega
  have b : code % 256 / 4 < 64 := by omega
  have bound := valid _ p
  refine ⟨by omega, by omega, ?_⟩
  rw [generated _ p _ b _ (by omega)]
  congr 1
  omega

end Retrieval.Source

namespace Retrieval.Paths

/-- On paths whose last component occupies the final encoded bytes, a
    suffix check before basename equality preserves the first matching
    group. The statement allows arbitrary order and common suffixes. -/
theorem hint_suffix {Ref : Type} (raw : List UInt8) (base : Option (List UInt8))
    (groups : List (List UInt8 × Ref))
    (last : ∀ leaf, base = some leaf → leaf <:+ raw) :
    groups.findSome? (fun g =>
      if g.1 <:+ raw ∧ base = some g.1 then some g.2 else none) =
    groups.findSome? (fun g => if base = some g.1 then some g.2 else none) := by
  congr 1
  funext g
  have equivalent : (g.1 <:+ raw ∧ base = some g.1) ↔ base = some g.1 :=
    ⟨And.right, fun h => ⟨last g.1 h, h⟩⟩
  simp only [equivalent]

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

namespace Retrieval.Source

/-- Combining pieces verified against the same source yields exactly
    their union, whether the new piece is nested, touches or extends it. -/
theorem append_uncovered (source : Bytes) (covered start width : ℕ)
    (touch : start ≤ covered) :
    source.take covered ++ ((source.drop start).take width).drop (min (covered-start) width) =
      source.take (max covered (start+width)) := by
  by_cases inside : width ≤ covered - start
  · rw [min_eq_right inside, max_eq_left (by omega), List.drop_take]
    simp
  · rw [min_eq_left (by omega), max_eq_right (by omega), List.drop_take, List.drop_drop]
    have split := List.take_append_drop covered (source.take (start + width))
    rw [List.take_take, min_eq_left (by omega), List.drop_take] at split
    rw [show start + (covered-start) = covered by omega,
        show width - (covered-start) = start + width - covered by omega]
    exact split

/-- Consuming whole windows before a requested line preserves the
    global line number, including windows with no newline at all. -/
theorem skip_window (before window rest : Bytes) (line : ℕ)
    (remaining : window.count 10 ≤ line) :
    (before ++ window ++ rest).count 10 = before.count 10 + line ↔
    rest.count 10 = line - window.count 10 := by
  simp only [List.count_append]
  omega

/-- A byte hint immediately following a line feed is the unique start
    with this line number. A later such hint crosses another line feed. -/
theorem unique_start (prior gap : Bytes) :
    prior.count 10 < (prior ++ gap ++ [10]).count 10 := by
  simp only [List.count_append, List.count_singleton_self]
  omega

/-- Selecting the computed zero-based newline within its block recovers
    the global one-based newline, including after blocks with zero breaks. -/
theorem checkpoint (prior localBytes : Bytes) (row ordinal : ℕ)
    (whereInBlock : prior.count 10 + ordinal + 1 = row)
    (selected : localBytes.count 10 = ordinal) :
    (prior ++ localBytes).count 10 + 1 = row ∧
    (prior ++ localBytes ++ [10]).count 10 = row := by
  simp only [List.count_append, List.count_singleton_self]
  omega

/-- After scanning complete windows from left to right, a start that
    can still use new input must fit entirely in the retained suffix
    followed by that input. Discarding settled starts preserves both the
    bytes and the absolute offsets of all remaining windows. -/
theorem literal_suffix (block more : Bytes) (through width i : ℕ)
    (matched : through ≤ block.length) (positive : 0 < width) :
    let cut := if block.length - through < width then through else block.length - width + 1
    block.length - cut < width ∧ cut ≤ block.length ∧
    (i < cut ↔ i < through ∨ i + width ≤ block.length) ∧
    (cut ≤ i →
      cut + (i - cut) = i ∧
      ((block.drop cut ++ more).drop (i - cut)).take width =
        ((block ++ more).drop i).take width) := by
  intro cut
  have bounds : cut ≤ block.length := by dsimp [cut]; split <;> omega
  refine ⟨?_, bounds, ?_, ?_⟩
  · dsimp [cut]; split <;> omega
  · dsimp [cut]; split <;> omega
  · intro eligible
    have atStart : cut + (i - cut) = i := by omega
    refine ⟨atStart, ?_⟩
    rw [← List.drop_append_of_le_length bounds, List.drop_drop, atStart]

end Retrieval.Source
