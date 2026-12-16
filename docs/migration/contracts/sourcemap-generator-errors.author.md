# SourceMap generator error-order implementation note

Status: bounded implementation on the SourceMap generator frontier. This
note records the translated `MappingsGenerator.new_segment` behavior; it does
not close JSON permissiveness, numeric providers, hashing, or the experimental
source-mapper callers.

## Source authority

The pinned JAX 0.12.1 source is `jax/jax/_src/sourcemap.py:191-231` at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. `new_segment` first asserts that
the variadic segment is non-empty, then checks the current group. It updates
the absolute-to-relative state incrementally through direct tuple indexing:

- an empty segment raises a blank `AssertionError` before probing the group;
- every non-empty segment without a group raises `RuntimeError` with
  `No current group. Forgot to call new_group()?`;
- lengths two and three update the preceding fields, then raise
  `IndexError('tuple index out of range')` at the missing index;
- length four appends after the four state fields are updated;
- length five updates the name state and appends five fields; and
- lengths above five update all five state fields, then raise
  `AssertionError('invalid segment')` without appending.

The Rust adapter uses `core::SourceError` inside `SourceMapError::Source` for
these source-facing classes and messages. It uses checked access to represent
Python tuple-index failures without Rust panics. The existing live current
group handle remains intact, and failures do not roll back already-applied
state.

## Verification

`tests/sourcemap_test.rs` covers the empty-before-group assertion, all
non-empty no-group lengths, partial state after two- and three-field failures,
the post-state invalid six-field assertion, and the absence of an appended
invalid segment. It also preserves the existing VLQ, JSON, live-alias, macro,
repr, and hash tests.

The source decorator is mapped through the shared macro and re-exported from
`src/_src/sourcemap.rs`:

```rust
#[dataclass(frozen, slots, init = preserve, eq = preserve,
            hash = preserve, repr = preserve)]
```

The explicit constructor, equality, fallible hash, and Python-shaped repr stay
source-specific; the macro records frozen/slots dataclass intent without
claiming general reflection or replacing those implementations.

## Remaining active boundaries

Arbitrary dynamic JSON values, exact textual JSON compatibility, tuple/list
providers, experimental source-mapper integration, and the broader
SourceMap class contract remain active. No Python runtime, external NumPy,
native backend, new dependency, graph/index mutation, or full-workspace gate
is part of this slice.
