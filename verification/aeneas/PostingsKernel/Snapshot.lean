import PostingsKernel.Retrieval

/-! Dictionary order, overflow retry and absolute block offsets. The serializer
    and digest are opaque pure functions. I/O correctness is tested separately. -/
namespace Retrieval.Snapshot

variable {Key Byte Digest : Type}

structure State (Key Byte Digest : Type) where
  bytes : List Byte
  blocks : List (Key × ℕ × Digest)

def write (digest : List Byte → Digest) (s : State Key Byte Digest)
    (entry : Key × List Byte) : State Key Byte Digest :=
  ⟨s.bytes ++ entry.2, s.blocks ++ [(entry.1, s.bytes.length + entry.2.length, digest entry.2)]⟩

/-- The catalog offset covers exactly the bytes written by this block. -/
theorem block_range (digest : List Byte → Digest) (s : State Key Byte Digest)
    (k : Key) (payload : List Byte) :
    let out := write digest s (k, payload)
    out.bytes.drop s.bytes.length = payload ∧
    out.blocks.getLast? = some (k, out.bytes.length, digest payload) := by
  simp [write]

/-- Each sorted key occurs once in the dictionary. Repartitioning keys and
    retrying oversized blocks with the serial encoder result in the same
    data, end offsets and digests as the reference writer. -/
theorem parallel_eq [LinearOrder Key] (serial : List Key) (chunks : List (List Key))
    (permutation : serial.Perm chunks.flatten)
    (left : serial.Pairwise (· ≤ ·)) (right : chunks.flatten.Pairwise (· ≤ ·))
    (encode : Key → List Byte) (bounded : Key → Option (List Byte))
    (faithful : ∀ k b, bounded k = some b → b = encode k)
    (digest : List Byte → Digest) (initial : State Key Byte Digest) :
    chunks.foldl (fun s rows =>
      (rows.map (fun k => (k, (bounded k).getD (encode k)))).foldl (write digest) s) initial =
    (serial.map (fun k => (k, encode k))).foldl (write digest) initial := by
  have same : (fun k => (bounded k).getD (encode k)) = encode := by
    funext k
    cases h : bounded k with
    | none => rfl
    | some bytes => exact faithful k bytes h
  have keys : serial = chunks.flatten := List.Perm.eq_of_pairwise' left right permutation
  rw [keys, Retrieval.ordered_replacements]
  simp only [show ∀ k, (bounded k).getD (encode k) = encode k from congrFun same]

end Retrieval.Snapshot

namespace Retrieval.Dictionary

structure Page (Key : Type) where
  last : Key
  keys : List Key

variable {Key : Type} [LinearOrder Key]

/-- The boundary found by partitioning the upper bounds at `(< query)`. -/
def candidate (query : Key) : List (Page Key) → List Key
  | [] => []
  | p :: rest => if p.last < query then candidate query rest else p.keys

/-- Checking membership on the candidate page is exact, including gaps,
    an empty directory and any size of the final page. -/
theorem lookup (pages : List (Page Key)) (q : Key)
    (upper : ∀ p ∈ pages, ∀ k ∈ p.keys, k ≤ p.last)
    (ordered : pages.Pairwise (fun a b => ∀ k ∈ b.keys, a.last < k)) :
    q ∈ candidate q pages ↔ q ∈ pages.flatMap Page.keys := by
  induction pages with
  | nil => simp [candidate]
  | cons p rest ih =>
    rw [List.pairwise_cons] at ordered
    have restUpper : ∀ b ∈ rest, ∀ k ∈ b.keys, k ≤ b.last :=
      fun b member => upper b (List.mem_cons_of_mem p member)
    rw [candidate, List.flatMap_cons, List.mem_append]
    split
    next before =>
      have absent : q ∉ p.keys :=
        fun h => (not_le.mpr before) (upper p (by simp) q h)
      simp only [absent, false_or]
      exact ih restUpper ordered.2
    next atOrAfter =>
      have absent : q ∉ rest.flatMap Page.keys := by
        intro h
        obtain ⟨b, member, found⟩ := List.mem_flatMap.mp h
        exact atOrAfter (ordered.1 b member q found)
      simp [absent]

end Retrieval.Dictionary
