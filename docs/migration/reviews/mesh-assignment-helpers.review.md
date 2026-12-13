# Independent review: mesh assignment helpers

Status: reviewed at candidate commit
`f659240a3c5c62c5911b76773bbd646fef0b1164` (branch
`work/mesh-assignment-helpers`). This review covers only the two newly added
helpers, `_prefer_first_logical_axis_assignment` and
`_generate_logical_mesh`; it does not close the public mesh dispatcher,
feasible-assignment enumerator, torus paths, or native/provider frontiers.

## Evidence and scope

The comparison source is the pinned JAX 0.12.1
`jax/jax/_src/mesh_utils.py` at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`, lines 565--680, plus the
corresponding pinned `mesh_utils_test.py` cases. The candidate's implementation
is at `src/_src/mesh_utils.rs:1337-1494`; macro forwarding is in
`src/macros/_src/mesh_utils.rs` and tests are in
`tests/mesh_assignment_test.rs`. The primary Rust index revision
`8d7c8b0` is stale for this candidate and was not used as current evidence.
The connected GitNexus registry did not expose an indexed upstream `jax`
repository, so the pinned source and tests were audited directly; no graph was
refreshed or mutated.

For the preference helper, the three comparisons are in source order. Whole
axis products and row/candidate products use wrapping signed `i64`, empty
selections retain the product identity, the third predicate is literally
`assigned_physical_mesh_shape[i] > 1`, and the final tie is reverse lexical
order. Bounds failures occur while each corresponding source iteration is
being evaluated. The focused tests cover each criterion, signed overflow,
lexical ties, and malformed lengths.

For generation, both label arrays use ndarray broadcasting and C-order
flattening, including the source-compatible cases where a dimension is `1`
or `0` and can broadcast to the target. The physical reshape is performed
before triple construction/sorting; an empty triple sequence returns the
source-shaped unpack error. The triple sort key, transpose positions, final
reshape, negative/unknown shape handling, and typed shape errors are delegated
through the existing `DeviceGrid`/`MeshShapeInput` boundary. `DeviceGrid`
handles preserve the `Arc`/`Rc`-backed device identity through views and
reshape fallback copies. The root and source macro forms bind each argument
once before forwarding.

## Findings

No actionable regression was found in this bounded slice. In particular:

- The literal rule-3 predicate is correct despite the opposite source comment.
- The `np.int64` product adaptation wraps rather than introducing checked
  overflow, and empty products compare with the source identity.
- Candidate ordering is source order followed by reverse lexical tie-break.
- Broadcast construction is not restricted to a same-shape happy path: the
  ndarray rules accept source-equivalent singleton and zero dimensions, and
  incompatible ranks/shapes return typed `ValueError` before reshape work.
- Physical reshape precedes unpack/sort/transpose, and the empty iterator
  path is covered. Identity-bearing values remain the same handles after the
  generated mesh and transpose/reshape round trip.

## Verification

From the candidate worktree:

- `cargo test --test mesh_assignment_test`: 6 passed.
- `cargo clippy --test mesh_assignment_test -- -D warnings`: passed.
- `cargo fmt --all -- --check`: passed.
- `git diff --check`: passed; candidate worktree was clean before this
  review document.

The focused test file includes six tests, including macro evaluation-once,
BigInt shape input, negative-shape taxonomy, empty triples, all preference
criteria, and identity/order round-trip checks.

## Accepted active remainder

The source's feasible enumerator (including Python `set(combinations(...))`
ordering), unsplit/split torus callers, public dispatch, device metadata and
native boundaries remain active as recorded by the primary contract. Exact
NumPy diagnostic text for every broadcast/reshape edge is not independently
claimed beyond the typed source taxonomy exercised here; no Python runtime or
native oracle was used. The review made no source, test, Cargo, Git, index, or
graph mutation.
