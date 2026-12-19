import Demo.Spec

namespace Demo

theorem clamp_meets_spec : ClampSpec clamp := by
  intro lo hi x h
  unfold clamp
  refine ⟨Nat.le_max_left _ _, ?_, ?_⟩
  · exact Nat.max_le.mpr ⟨h, Nat.min_le_left _ _⟩
  · intro h1 h2
    rw [Nat.min_eq_right h2, Nat.max_eq_right h1]

end Demo
