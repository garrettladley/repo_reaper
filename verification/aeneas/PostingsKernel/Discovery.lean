import PostingsKernel.Retrieval

/-! Coverage of seeded, counter-indexed test cases and interpretation of
    the timing alarms. No assumption about the distribution of the seed. -/
namespace Retrieval.Discovery

def coordinate (n offset i : ℕ) := (offset + i % n) % n

theorem cancel {n offset i j : ℕ}
    (eq : coordinate n offset i = coordinate n offset j) : i ≡ j [MOD n] := by
  have h : offset + i ≡ offset + j [MOD n] := by
    change (offset + i) % n = (offset + j) % n
    simpa [coordinate] using eq
  exact Nat.ModEq.rfl.add_left_cancel h

/-- The case ID alone chooses a point on the grid. With coprime sizes
    every combination occurs once in one cycle, at all source budgets. -/
theorem cycle (n m x y : ℕ) (hn : 0 < n) (hm : 0 < m) (coprime : n.Coprime m) :
    (Finset.range (n*m)).image (fun i => (coordinate n x i, coordinate m y i)) =
      (Finset.range n) ×ˢ (Finset.range m) := by
  apply Finset.eq_of_subset_of_card_le
  · intro pair mem
    obtain ⟨i, _, rfl⟩ := Finset.mem_image.mp mem
    exact Finset.mem_product.mpr ⟨Finset.mem_range.mpr (Nat.mod_lt _ hn),
      Finset.mem_range.mpr (Nat.mod_lt _ hm)⟩
  · rw [Finset.card_product, Finset.card_image_of_injOn]
    · simp
    · intro i hi j hj eq
      have both := Prod.mk.inj eq
      have congruent := (Nat.modEq_and_modEq_iff_modEq_mul coprime).mp
        ⟨cancel both.1, cancel both.2⟩
      change i % (n*m) = j % (n*m) at congruent
      rwa [Nat.mod_eq_of_lt (Finset.mem_range.mp hi),
        Nat.mod_eq_of_lt (Finset.mem_range.mp hj)] at congruent

example : Nat.Coprime 19 32 ∧ Nat.Coprime 9 32 := by decide

/-- Different worker offsets cannot replay the same generated case. -/
theorem shard {stride a b : ℕ} (ha : a < stride) (hb : b < stride)
    (i j : ℕ) (eq : a + i * stride = b + j * stride) : a = b ∧ i = j := by
  have same := congrArg (· % stride) eq
  simp [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hb] at same
  subst b
  exact ⟨rfl, Nat.eq_of_mul_eq_mul_right (by omega) (Nat.add_left_cancel eq)⟩

/-- Retaining only dependencies absent from a result is equivalent to
    recomputing the unknown names from all visible evidence. -/
theorem evidence (dependencies observed visible : Finset ℕ) :
    (dependencies \ observed) \ visible = dependencies \ (observed ∪ visible) := by
  ext token
  simp only [Finset.mem_sdiff, Finset.mem_union]
  tauto

/-- A scripted request is available exactly when all its dependencies
    occur in the issue or in earlier returned paths or excerpts. -/
theorem issued (required dependencies observed : Finset ℕ)
    (subset : required ⊆ dependencies) :
    (∀ token ∈ required, token ∉ dependencies \ observed) ↔ required ⊆ observed := by
  constructor
  · intro available token mem
    by_contra absent
    exact available token mem (Finset.mem_sdiff.mpr ⟨subset mem, absent⟩)
  · intro known token mem missing
    exact (Finset.mem_sdiff.mp missing).2 (known mem)

/-- Even if the benchmark threshold saturates, the comparison cannot
    succeed spuriously. The measured product is below the saturation cap. -/
theorem threshold (smallNs largeNs smallBytes largeBytes factor limit : ℕ)
    (fits : largeNs * smallBytes < limit) :
    min (smallNs * largeBytes * factor) limit ≤ largeNs * smallBytes ↔
    smallNs * largeBytes * factor ≤ largeNs * smallBytes := by
  rw [min_le_iff]
  omega

theorem u64_products (a b : ℕ) (ha : a < 2^64) (hb : b < 2^64) :
    a * b < 2^128 - 1 := by
  have bound : a * b ≤ (2^64 - 1) * (2^64 - 1) :=
    Nat.mul_le_mul (by omega) (by omega)
  omega

/-- Reobserving a file cannot increase cumulative credit. -/
theorem distinct (gold seen next : Finset ℕ) :
    gold ∩ (seen ∪ next) = (gold ∩ seen) ∪ (gold ∩ next) ∧
    (gold ∩ (seen ∪ seen)).card = (gold ∩ seen).card := by
  simp [Finset.inter_union_distrib_left]

theorem overlap (a b x y : ℕ) (ordered : a ≤ b) (gold : x ≤ y) :
    a ≤ y ∧ b ≥ x ↔ ∃ line, a ≤ line ∧ line ≤ b ∧ x ≤ line ∧ line ≤ y := by
  constructor
  · intro h
    exact ⟨max a x, by omega, by omega, by omega, by omega⟩
  · rintro ⟨line,left,right,lo,hi⟩
    omega

end Retrieval.Discovery
