# Fallible `ErrorEffect` projection review

Review target: commit `df0d9fc` on `work/effects-fallible`, based on accepted
commit `6d8e4fa`, compared with JAX 0.12.1 commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.

## Findings

No actionable findings in the bounded fallible string-projection slice.

`ShapeComparisonProvider` retains source-compatible defaults: the new
`error_type_display` and `dtype_display` hooks call the existing infallible
Rust display boundary unless an owner overrides them. `ErrorEffect` eagerly
constructs the complete left projection, then the complete right projection,
and only then compares the projected error text and shape/dtype metadata. Each
fallible hook is called once. A failure at any of the four projection stages
returns immediately, without probing later fields or invoking the shape
comparator; successful projection still invokes the comparator afterward.

`SourceCompareError::Source` retains the original `Arc<SourceError>`, so Clone
and equality preserve source-error identity rather than inventing value
equality. The `source_class` and `cause` accessors expose the retained class
and cause chain, while the original message remains in the retained
`SourceError`. The existing symbolic-shape variant remains equal to itself.
All new callers and matches were inspected; no generic stringification,
panic, or placeholder fallback was added. A `Display`/`std::error::Error`
implementation for `SourceCompareError` remains an explicit future frontier,
as does genuinely fallible Python `str` behavior behind a source provider.

The existing eager projection, symbolic, and total-ordering behavior remains
covered; this review does not claim completion of downstream effects users or
the broader effects module.

## Evidence and checks

- Upstream `jax/jax/_src/effects.py` was read directly at the `ErrorEffect`
  ordering implementation (`:67-76`); its `unpack` calls require full left
  and right key construction before tuple comparison.
- Rust implementation was inspected at `src/_src/effects.rs:786-1050`,
  including every `SourceCompareError` caller/match and the provider defaults.
- `cargo test --test effects_test`: **20 passed**.
- `cargo test --test core_shape_test`: **23 passed**.
- Focused Clippy for both test targets with `-D warnings`: **passed**.
- `cargo fmt --all -- --check`: **passed**.
- No Python execution was used. No source, Cargo, graph, or index files were
  changed by this review.

The canonical project graph currently records 135 deactive and 285,399 active
nodes, with 114 deactive and 355,033 active edges. The current primary Rust
index is the verified 300-file/6,480-node snapshot covering 82 Rust files at
`70c6677`; this branch is not indexed. No graph or index refresh was
performed, and these limitations do not change the direct source and
executable-test evidence above.

