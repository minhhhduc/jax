# Independent review: SourceMap generator error order

Status: reviewed at candidate commit
`85a2ba5a46296533a4a2544a39052c2ef68c22ca` (base
`6acf2d68b5674384ad2c4d0df20dd4616f3ec0ce`). Only the bounded
`MappingsGenerator::new_segment` and its SourceMap dataclass-preservation
plumbing were reviewed. JSON permissiveness, source hashing/numeric mapping,
dynamic providers, and experimental source-mapper callers remain active.

## Source and graph evidence

The pinned source is JAX 0.12.1
(`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`),
`jax/jax/_src/sourcemap.py:191-235`. The source function asserts a non-empty
segment, checks the current group, updates absolute-to-relative state by direct
indexing, and only then appends valid one-, four-, or five-field segments. The
upstream GitNexus context was queried through the project-local helper with
explicit `repo: "jax"`; its pinned response records `decode_segment`'s source
location/caller and its `decode_vlq` callee. The Rust index was not refreshed
or used as completion evidence, and no graph/index was mutated.

## Findings

No actionable finding was found.

The candidate matches the source order at `src/_src/sourcemap.rs:749-814`:

- An empty segment returns a blank `AssertionError` before current-group
  inspection.
- Every non-empty segment without a group returns a wrapped `RuntimeError`
  with `No current group. Forgot to call new_group()?` before indexing.
- Length two and three segments update the preceding fields, then return
  wrapped `IndexError("tuple index out of range")`; a later valid segment
  observes those partial updates.
- A length-four segment appends after all four state fields update.
- A length-five segment updates the name state and appends.
- A segment longer than five updates all five source states, returns wrapped
  `AssertionError("invalid segment")`, and does not append.

The new `SourceMapError::Source(SourceError)` adapter at
`src/_src/sourcemap.rs:363-450` preserves the source class and message,
formats as the underlying message, and exposes the wrapped error through
`Error::source()`/`source_error()`. These direct source failures have no Python
exception cause, so `SourceError::new` correctly carries no nested cause; the
wrapper does not erase a cause if one is supplied by a future provider path.
The retained legacy `MissingGroup` and `InvalidSegmentLength` variants do not
alter the new generator path or macro signatures.

The live `current_group: Option<SourceSequence<Segment>>` handle remains
identity-preserving: `new_group` stores the same list handle in the outer
mappings and generator state, so outer clear/remove/reorder/tuple replacement
does not redirect or invalidate subsequent appends. Existing regression tests
cover these alias cases.

The SourceMap declaration at `src/_src/sourcemap.rs:171-180` has private
fields and uses `#[dataclass(frozen, slots, init = preserve, eq = preserve,
hash = preserve, repr = preserve)]`. The macro implementation emits no
constructor, equality, hash, or Debug replacement for preserve modes; the
manual `new`, equality, hash adapter, and source-shaped Debug remain in force.
Function-like sourcemap macros are unchanged and continue forwarding to the
shared functions.

## Verification

From the candidate worktree:

- `cargo test --test sourcemap_test`: 15 passed.
- `cargo test --test dataclass_macro_test`: 4 passed.
- `cargo clippy --test sourcemap_test -- -D warnings`: passed.
- `cargo fmt --all -- --check`: passed.
- `git diff --check`: passed.

No source, test, Cargo, Git, index, or graph mutation was made by this
review. No Python runtime/oracle or native integration was used.

## Residual scope

Exact dynamic JSON behavior, source-hash numeric compatibility, provider
inputs, the broader SourceMap contract, and experimental source-mapper/native
integration remain explicitly active. This review does not claim those areas
complete.
