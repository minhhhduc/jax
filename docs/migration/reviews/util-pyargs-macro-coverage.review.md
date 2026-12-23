# PyArgs public macro coverage review

Review target: candidate `6b11a5fc1ca171a13398fe4913df552fd91d6a36`, with the
prior source-behavior review accepted at `173c849`. The pinned JAX source is
0.12.1 at `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. This review added only
this document.

## Result

No actionable findings. The two new tests genuinely exercise all three public
forms for both operations:

- `map2_public_forms_evaluate_once_in_source_order` invokes the canonical
  function, the crate-root `jax::py_args_map2!`, and the source-shaped
  `jax::macros::_src::util::py_args_map2!` facade. Argument, iterator, and
  callback expressions log once in receiver/argument order; iterator pulls
  occur one-at-a-time in positional-then-keyword order. The expected mapped
  values and keyword ordering are asserted directly.
- `filter_with_mask_public_forms_evaluate_once_and_preserve_failure_cause`
  invokes the canonical function, crate-root macro, and source-shaped facade.
  Receiver/mask expressions, mask length, mask iterator creation, and each
  reached mask item are source-ordered and single-evaluation. The filtered
  positional and keyword outputs are asserted directly.
- Both direct and crate-root macro error paths verify positional
  `StopIteration` becomes `RuntimeError("generator raised StopIteration")`
  with the original `SourceErrorClass::StopIteration` and message retained as
  cause. This matches the accepted PEP 479 implementation; the facade success
  paths prove it forwards through the same core.

The tests use source-shaped expected values/errors rather than merely checking
that a macro compiles. They do not add production behavior or broaden the
accepted dynamic-provider frontier.

## Checks

- `cargo test --test util_pyargs_test --test util_test --test util_names_axis_test`:
  16 + 33 + 7 passed.
- `cargo clippy --test util_pyargs_test --test util_test --test util_names_axis_test -- -D warnings` passed.
- `cargo fmt --all -- --check` and `git diff --check` passed.
- The diff from `173c849` is limited to the macro-coverage tests and the
  author verification note. No source, Cargo, graph, index, Python, commit, or
  push changes were made by this review.
