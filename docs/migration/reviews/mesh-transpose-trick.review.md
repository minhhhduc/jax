# Review: mesh transpose trick

Candidate reviewed: `bb40e8256531002882c67562996a2b7e606da404` in
`worktrees/mesh-transpose-trick`. The reference is JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`, specifically
`jax/jax/_src/mesh_utils.py:41-69, 777-802`. The separate parent split and its
other unresolved findings were not included in this review.

## Result

No actionable findings remain in this bounded transpose-trick slice.

- `_TRANSPOSE_TRICKS` contains all six source topologies, all seven source
  logical-shape keys, each source permutation, and the source insertion order
  for both topology and available-shape diagnostics.
- `_transpose_trick` materializes `mesh_shape` before reading/validating the
  physical topology, filters only dimensions exactly equal to BigInt one, and
  retains arbitrary-precision values through matching and error formatting.
  Unsupported topology and shape messages match the source tuple/list repr and
  ordering.
- The selected permutation delegates to `DeviceGrid::transpose`, which keeps
  the shared storage identity and view/device handles. The focused tests check
  every literal entry, resulting order, trivial dimensions, and view identity.
- The root and facade macros forward each input expression once through the
  shared function and are exported through the existing mesh-utils facade.

## Checks and evidence

- `cargo test --test mesh_transpose_trick_test -- --nocapture`: 5 passed.
- `cargo clippy --test mesh_transpose_trick_test -- -D warnings`: passed.
- `cargo fmt --all -- --check` and `git diff --check`: passed.
- Pinned upstream source was inspected directly; the project-local GitNexus
  helper confirms the full-retention `jax` index at the pinned revision and
  reports the Rust index as stale for this candidate. No graph or index data
  was changed.

This review does not close `create_device_mesh`, public dispatch, the separate
torus/split work, provider/native boundaries, or the parent split's findings.
No source, Cargo, native, graph, or index files were changed; no commit or push
was made.
