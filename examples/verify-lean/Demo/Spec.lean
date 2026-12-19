/-
The contract. Humans write this file; agents may not edit it
(falsify verify blocks any change here until a human approves).
-/
import Demo.Impl

namespace Demo

/-- `clamp lo hi x` stays inside `[lo, hi]` and leaves values already inside unchanged. -/
def ClampSpec (f : Nat → Nat → Nat → Nat) : Prop :=
  ∀ lo hi x, lo ≤ hi →
    lo ≤ f lo hi x ∧ f lo hi x ≤ hi ∧ (lo ≤ x → x ≤ hi → f lo hi x = x)

end Demo
