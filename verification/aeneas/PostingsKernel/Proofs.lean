import PostingsKernel.Generated

/-! Proofs about `intersect` and `union` in `crates/postings-kernel`. -/

open Aeneas Aeneas.Std Result ControlFlow Error

namespace repo_reaper_postings_kernel

/-- Loop invariant: `out` is emitted, `a` and `b` are unread, all sorted, `out` below both. -/
structure Merging (out a b : List U32) : Prop where
  out_sorted : out.Pairwise (· < ·)
  a_sorted : a.Pairwise (· < ·)
  b_sorted : b.Pairwise (· < ·)
  out_lt_a : ∀ x ∈ out, ∀ y ∈ a, x < y
  out_lt_b : ∀ x ∈ out, ∀ y ∈ b, x < y

namespace Merging

variable {out a b : List U32} {x y : U32}

theorem start (ha : a.Pairwise (· < ·)) (hb : b.Pairwise (· < ·)) : Merging [] a b :=
  ⟨.nil, ha, hb, by simp, by simp⟩

theorem skip_left (h : Merging out (x :: a) b) : Merging out a b := by
  obtain ⟨h1, h2, h3, h4, h5⟩ := h
  constructor <;> grind [List.pairwise_cons]

theorem skip_right (h : Merging out a (y :: b)) : Merging out a b := by
  obtain ⟨h1, h2, h3, h4, h5⟩ := h
  constructor <;> grind [List.pairwise_cons]

theorem emit_left (h : Merging out (x :: a) b) (hb : ∀ z ∈ b, x < z) :
    Merging (out ++ [x]) a b := by
  obtain ⟨h1, h2, h3, h4, h5⟩ := h
  constructor <;> grind [List.pairwise_cons]

theorem emit_right (h : Merging out a (y :: b)) (ha : ∀ z ∈ a, y < z) :
    Merging (out ++ [y]) a b := by
  obtain ⟨h1, h2, h3, h4, h5⟩ := h
  constructor <;> grind [List.pairwise_cons]

theorem emit_both (h : Merging out (x :: a) (x :: b)) : Merging (out ++ [x]) a b := by
  obtain ⟨h1, h2, h3, h4, h5⟩ := h
  constructor <;> grind [List.pairwise_cons]

end Merging

/-- The unread suffix of `s`, split at a cursor that is in bounds. -/
theorem drop_cursor {s : Slice U32} {i : Usize} {x : U32} (h : i < s.len)
    (hx : x = s.val[i.val]'(by scalar_tac)) :
    s.val.drop i.val = x :: s.val.drop (i.val + 1) := by
  rw [hx]; exact List.drop_eq_getElem_cons _

/-- A cursor at the end has nothing left to read. -/
theorem drop_done {s : Slice U32} {i : Usize} (h : ¬ i < s.len) : s.val.drop i.val = [] := by
  apply List.drop_eq_nil_of_le; scalar_tac

theorem intersect_loop_spec (left right : Slice U32)
    (hl : left.val.Pairwise (· < ·)) (hr : right.val.Pairwise (· < ·)) :
    intersect_loop left right (alloc.vec.Vec.new U32) 0#usize 0#usize ⦃ out =>
      out.val.Pairwise (· < ·) ∧ ∀ x, x ∈ out.val ↔ x ∈ left.val ∧ x ∈ right.val ⦄ := by
  unfold intersect_loop
  apply loop.spec_decr_nat
    (measure := fun (_, i, j) => (left.val.length - i.val) + (right.val.length - j.val))
    (inv := fun (out, i, j) =>
      out.val.length ≤ i.val ∧ i.val ≤ left.val.length ∧ j.val ≤ right.val.length ∧
      Merging out.val (left.val.drop i.val) (right.val.drop j.val) ∧
      ∀ x, (x ∈ left.val ∧ x ∈ right.val) ↔
        x ∈ out.val ∨ (x ∈ left.val.drop i.val ∧ x ∈ right.val.drop j.val))
  · rintro ⟨out, i, j⟩ ⟨hlen, hi, hj, hm, hmem⟩
    dsimp only at *
    unfold intersect_loop.body
    dsimp only
    split <;> rename_i hil
    · split <;> rename_i hjl
      · step as ⟨l, hlv⟩
        step as ⟨r, hrv⟩
        have hA := drop_cursor hil hlv
        have hB := drop_cursor hjl hrv
        rw [hA, hB] at hm hmem
        have hsA := List.pairwise_cons.1 hm.a_sorted
        have hsB := List.pairwise_cons.1 hm.b_sorted
        split <;> rename_i hlt
        · step as ⟨i', hi'⟩
          rw [hi', hB]
          exact ⟨by scalar_tac, by scalar_tac, by scalar_tac, hm.skip_left, by grind, by scalar_tac⟩
        · split <;> rename_i hgt
          · step as ⟨j', hj'⟩
            rw [hj', hA]
            exact ⟨by scalar_tac, by scalar_tac, by scalar_tac, hm.skip_right, by grind,
              by scalar_tac⟩
          · obtain rfl : l = r := by scalar_tac
            step as ⟨out', hout'⟩
            step as ⟨i', hi'⟩
            step as ⟨j', hj'⟩
            rw [hi', hj', hout']
            exact ⟨by simp; scalar_tac, by scalar_tac, by scalar_tac, hm.emit_both, by grind,
              by scalar_tac⟩
      · rw [drop_done hjl] at hmem
        simp only [WP.spec_ok]
        exact ⟨hm.out_sorted, by grind⟩
    · rw [drop_done hil] at hmem
      simp only [WP.spec_ok]
      exact ⟨hm.out_sorted, by grind⟩
  · simpa using Merging.start hl hr

/-- `intersect` succeeds and returns the shared values, strictly increasing. -/
theorem intersect_spec (left right : Slice U32)
    (hl : left.val.Pairwise (· < ·)) (hr : right.val.Pairwise (· < ·)) :
    intersect left right ⦃ out =>
      out.val.Pairwise (· < ·) ∧ ∀ x, x ∈ out.val ↔ x ∈ left.val ∧ x ∈ right.val ⦄ :=
  intersect_loop_spec left right hl hr

/-- The values in `out` and in the unread suffixes are exactly the union. -/
theorem union_loop_spec (left right : Slice U32)
    (hl : left.val.Pairwise (· < ·)) (hr : right.val.Pairwise (· < ·))
    (hcap : left.val.length + right.val.length ≤ Usize.max) :
    union_loop left right (alloc.vec.Vec.new U32) 0#usize 0#usize ⦃ out i j =>
      out.val.length ≤ i.val + j.val ∧ i.val ≤ left.val.length ∧ j.val ≤ right.val.length ∧
      (left.val.drop i.val = [] ∨ right.val.drop j.val = []) ∧
      Merging out.val (left.val.drop i.val) (right.val.drop j.val) ∧
      ∀ x, (x ∈ left.val ∨ x ∈ right.val) ↔
        x ∈ out.val ∨ x ∈ left.val.drop i.val ∨ x ∈ right.val.drop j.val ⦄ := by
  unfold union_loop
  apply loop.spec_decr_nat
    (measure := fun (_, i, j) => (left.val.length - i.val) + (right.val.length - j.val))
    (inv := fun (out, i, j) =>
      out.val.length ≤ i.val + j.val ∧ i.val ≤ left.val.length ∧ j.val ≤ right.val.length ∧
      Merging out.val (left.val.drop i.val) (right.val.drop j.val) ∧
      ∀ x, (x ∈ left.val ∨ x ∈ right.val) ↔
        x ∈ out.val ∨ x ∈ left.val.drop i.val ∨ x ∈ right.val.drop j.val)
  · rintro ⟨out, i, j⟩ ⟨hlen, hi, hj, hm, hmem⟩
    dsimp only at *
    unfold union_loop.body
    dsimp only
    split <;> rename_i hil
    · split <;> rename_i hjl
      · step as ⟨l, hlv⟩
        step as ⟨r, hrv⟩
        have hA := drop_cursor hil hlv
        have hB := drop_cursor hjl hrv
        rw [hA, hB] at hm hmem
        have hsA := List.pairwise_cons.1 hm.a_sorted
        have hsB := List.pairwise_cons.1 hm.b_sorted
        split <;> rename_i hlt
        · step as ⟨out', hout'⟩
          step as ⟨i', hi'⟩
          rw [hi', hB, hout']
          exact ⟨by simp; scalar_tac, by scalar_tac, by scalar_tac, hm.emit_left (by grind),
            by grind, by scalar_tac⟩
        · split <;> rename_i hgt
          · step as ⟨out', hout'⟩
            step as ⟨j', hj'⟩
            rw [hj', hA, hout']
            exact ⟨by simp; scalar_tac, by scalar_tac, by scalar_tac, hm.emit_right (by grind),
              by grind, by scalar_tac⟩
          · obtain rfl : l = r := by scalar_tac
            step as ⟨out', hout'⟩
            step as ⟨i', hi'⟩
            step as ⟨j', hj'⟩
            rw [hi', hj', hout']
            exact ⟨by simp; scalar_tac, by scalar_tac, by scalar_tac, hm.emit_both, by grind,
              by scalar_tac⟩
      · simp only [WP.spec_ok]
        exact ⟨hlen, hi, hj, .inr (drop_done hjl), hm, hmem⟩
    · simp only [WP.spec_ok]
      exact ⟨hlen, hi, hj, .inl (drop_done hil), hm, hmem⟩
  · simpa using Merging.start hl hr

/-- Appending from a cursor adds exactly the unread suffix. -/
theorem append_from_spec (out : alloc.vec.Vec U32) (list : Slice U32) (i : Usize)
    (hcap : out.val.length + (list.val.length - i.val) ≤ Usize.max) :
    append_from out list i ⦃ out' => out'.val = out.val ++ list.val.drop i.val ⦄ := by
  unfold append_from append_from_loop
  apply loop.spec_decr_nat
    (measure := fun (_, k) => list.val.length - k.val)
    (inv := fun (acc, k) =>
      acc.val.length + (list.val.length - k.val) ≤ Usize.max ∧
      acc.val ++ list.val.drop k.val = out.val ++ list.val.drop i.val)
  · rintro ⟨acc, k⟩ ⟨hlen, hacc⟩
    dsimp only at *
    unfold append_from_loop.body
    dsimp only
    split <;> rename_i hk
    · step as ⟨x, hx⟩
      step as ⟨acc', hacc'⟩
      step as ⟨k', hk'⟩
      rw [drop_cursor hk hx] at hacc
      rw [hacc', hk']
      exact ⟨by simp; scalar_tac, by simpa using hacc, by scalar_tac⟩
    · simp only [WP.spec_ok]
      simpa [drop_done hk] using hacc
  · exact ⟨hcap, rfl⟩

/-- `union` succeeds and returns the values of either list, strictly increasing. -/
theorem union_spec (left right : Slice U32)
    (hl : left.val.Pairwise (· < ·)) (hr : right.val.Pairwise (· < ·))
    (hcap : left.val.length + right.val.length ≤ Usize.max) :
    union left right ⦃ out =>
      out.val.Pairwise (· < ·) ∧ ∀ x, x ∈ out.val ↔ x ∈ left.val ∨ x ∈ right.val ⦄ := by
  unfold union
  step with union_loop_spec as ⟨out, i, j, hlen, hi, hj, hdone, hm, hmem⟩
  step with append_from_spec as ⟨out1, hout1⟩
  step with append_from_spec as ⟨out2, hout2⟩
  rw [hout2, hout1]
  obtain ⟨h1, h2, h3, h4, h5⟩ := hm
  refine ⟨?_, fun x => by simp only [hmem, List.mem_append, or_assoc]⟩
  rcases hdone with h | h <;> rw [h] at * <;>
    simp only [List.append_nil, List.pairwise_append] <;> grind

end repo_reaper_postings_kernel
