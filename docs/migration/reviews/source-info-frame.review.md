# Source-info `Frame` review

Review target: commit `68ab9f777c63582bf4a6d6d6415497c296b0b441` on
`work/source-info`, compared with JAX 0.12.1 commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.

## Findings

No actionable findings in the bounded `Frame` and `_summarize_frame` slice.

The six `Frame` fields are private and immutable (`file_name`,
`function_name`, `start_line`, `start_column`, `end_line`, and `end_column`),
with matching getters. The four numeric fields retain Python's arbitrary
precision through `BigInt`; equality and hashing are structural over this
typed Rust value. This is an explicit typed adapter boundary, not an attempt
to make Rust `Frame` compare or hash against an untyped Python `tuple` at
runtime.

`Frame` debug output delegates both string fields to the existing
`python_repr` helper, so quoting, Unicode, and control-character handling are
centralized rather than guessed in this change. `_summarize_frame` tests the
source condition `start_column != 0`, preserving negative and huge columns,
and ignores both end fields. Its output preserves empty strings, Unicode,
punctuation, whitespace, and exact source spacing. The function-like macro
binds its expression once and forwards to the same `$crate` function core.

Traceback capture, native traceback decoding, TLS/source context, and
user-path filtering are not introduced or implied by this slice; they remain
active frontiers as documented by the author contract. The prior NameStack
review/fixes remain outside this Frame finding set.

## Evidence and checks

- Pinned source was read directly at `jax/jax/_src/source_info_util.py:37-44`
  (`Frame`) and `:189-194` (`_summarize_frame`).
- Rust implementation inspected at `src/_src/source_info_util.rs:143-235`
  and macro forwarding at `src/macros/_src/source_info_util.rs:9-19`.
- `cargo test --test source_info_util_test`: **15 passed**.
- `cargo test --test sourcemap_test`: **7 passed**.
- Focused Clippy for both test targets with `-D warnings`: **passed**.
- `cargo fmt --all -- --check`: **passed**.
- No Python execution was used. No source, Cargo, graph, or index files were
  changed by this review.

The canonical project graph currently records 135 deactive and 285,399 active
nodes, with 114 deactive and 355,033 active edges (mutation revision
`b7a28e2d765db6def1206f49cdf41986e5a237eb11ee44ac0e3b950b0f477f8e`). The
primary Rust index is stale after auxiliary integration and the review branch
was not indexed; no refresh was performed. These graph limitations do not
change the direct source, implementation, and executable-test evidence above.

