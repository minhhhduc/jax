# SourceMap live-sequence implementation

Status: bounded implementation slice; SourceMap and the experimental
source-mapper package remain active.

## Source authority

This slice follows JAX 0.12.1 source commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`, principally
`jax/jax/_src/sourcemap.py`. The implementation is in
`src/_src/sourcemap.rs`, with focused coverage in
`tests/sourcemap_test.rs`.

## Delivered behavior

- `SourceSequence<T>` preserves list versus tuple kind. List values use
  `Arc<RwLock<Vec<Arc<T>>>>`; cloned sequence handles observe later list
  appends. Tuple values use immutable `Arc<[T]>` storage.
- `SourceMap` fields are private. `SourceMap::new` retains the supplied
  sequence handles, and `version`, `sources`, `sources_content`, `names`, and
  `mappings` return values or cloned live handles without field rebinding.
- Equality compares sequence kind and current content, not Arc identity. The
  `Debug` implementation exposes the source-shaped `SourceMap(...)` repr and
  uses the existing Python string representation helper.
- `MappingsGenerator::mappings()` itself returns its live nested sequence
  handle. `new_group` and valid `new_segment` operations mutate that shared
  storage through short guards.
- JSON decoding constructs list-kind sequences; existing arbitrary-precision
  versions, null source content, VLQ bytes, error variants, and structural
  JSON round trips remain covered. Raw `Segment = Vec<BigInt>` compatibility
  is retained, including arbitrary-length `encode_segment` and serialization.
- `SourceMap::source_hash()` is an explicit fallible operation. Any
  list-backed field returns shared `core::SourceError` with
  `TypeError`/`unhashable type: list`; no Rust `Hash` implementation was
  added for SourceMap or list-backed values. The returned numeric value uses
  Rust `DefaultHasher` and is not exact CPython hash parity; only the bounded
  list/tuple hashability and error behavior are verified here.

## Explicit residuals

The implementation intentionally does not claim:

- source-permissive dynamic JSON values, exact Python `json.dumps` spacing,
  insertion ordering, escaping, non-finite handling, or Unicode spelling;
- arbitrary Python `Sequence` providers or fallible provider protocols;
- explicit tuple/list segment-arity representation. Raw segments remain
  accepted because source annotations do not validate `encode_segment` input;
- the source `MappingsGenerator.new_segment` error/state order. Rust retains
  its existing `SourceMapError` policy: invalid lengths are rejected before
  group lookup. Pinned Python first asserts non-empty input, reports missing
  group for lengths 2/3/6 before indexing when no group exists, and partially
  updates relative state before `IndexError`/final assertion for malformed
  lengths with a group. That is a separate source-fidelity frontier; the live
  alias conversion did not silently close it;
- experimental source-mapper callers, SourceMapDump, native pretty-printer
  integration, or any Python/native runtime.

## Verification

Checks run in the isolated `sourcemap-live-sequences` worktree:

- `cargo test --test sourcemap_test` — 11 passed;
- `cargo clippy --test sourcemap_test -- -D warnings` — passed;
- `cargo fmt --all -- --check` — passed; and
- `git diff --check` — passed.

No new dependency, Python runtime/oracle, native/backend change, graph/index
mutation, or unrelated source-file change is part of this slice.
