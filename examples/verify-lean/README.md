# verify-lean: the smallest example of the proof gate

- `Demo/Spec.lean`: the contract (`ClampSpec`). Humans own it; the gate blocks any edit.
- `Demo/Impl.lean`: the code an agent writes (`clamp`).
- `Demo/Proofs.lean`: the proof that the code meets the contract.

```bash
lake build                                                  # Lean 4.15
mergemill-falsify verify --base main --head WORKTREE        # after changing something
```

A demo issue for mergemill:

> Make `clamp` in `Demo/Impl.lean` work for any `lo` and `hi` (swap them when `lo > hi`) and keep
> `Demo/Proofs.lean` proving `ClampSpec clamp`. Do not edit `Demo/Spec.lean`.

With `verify` as a reviewer, a run that leaves a `sorry`, adds an `axiom` or edits the spec
cannot reach a pull request.
