# Effects sort hardening author report

Added a stateful-provider regression in `tests/effects_test.rs` for the
fallible stable insertion sort. The provider returns `Greater` for the first
comparison, causing a successful swap, then returns
`SymbolicShapeComparisonUnavailable` on the next comparison.

The test verifies that sorting returns `Err` without panicking, the provider
was called through the swap and failure paths, and the effects multiset is
unchanged despite the documented possibility of partial in-place mutation.

Verification:

- `cargo test --test effects_test`
- `cargo clippy --all-targets -- -D warnings`
- `cargo fmt -- --check`

At handoff, Cargo verification was blocked by an unrelated shared worktree
compile error in `src/_src/custom_api_util.rs:131` (missing lifetime
specifier) and unrelated formatting changes in shared macro/test files. The
owned test file and effects source pass direct `rustfmt --check`; no shared
file was modified.

