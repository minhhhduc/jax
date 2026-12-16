# Mesh enumerator warning-test isolation incident

Incident scope: `tests/mesh_enumerator_test.rs` at the production baseline
`d71bd073169dbbefca21e686e6c52352baa59802`. No production warning or mesh
algorithm code was changed.

## Failure proof

The affected test passes alone:

```text
cargo test --test mesh_enumerator_test factorization_and_errors_are_lazy_and_close_the_iterator -- --exact --nocapture
```

It failed under the same test binary's parallel scheduler. A baseline stress
loop using `--test-threads=11` reproduced the failure on run 11:

```text
factorization_and_errors_are_lazy_and_close_the_iterator ... FAILED
left: RuntimeWarning
right: AssertionError
```

The failure is deterministic in cause but scheduling-dependent in observation:
the factorization test intentionally uses a zero row product and expects the
default warning policy to continue to the source-shaped blank
`AssertionError`. Concurrent tests temporarily set the process-global filter
to `Error`, so the same first warning becomes `RuntimeWarning` before
factorization.

## State inventory and diagnosis

The warning provider owns process-global `OnceLock<Mutex<...>>` state for the
filter, seen-warning set, queued warnings, and handler. The four warning-state
tests in this integration binary were:

- `positive_infinity_follows_scalar_remainder_warning_path`, which installs a
  handler and changes `Always` to `Error` from the callback;
- `wide_zero_zero_reports_invalid_floor_divide_status`, which sets `Always`;
- `floor_divide_warning_delivery_precedes_factorization`, which sets
  `Always`, then `Error`;
- `factorization_and_errors_are_lazy_and_close_the_iterator`, which consumes
  the warning path while assuming the default policy but had no serialization.

The pre-existing mutex guarded only three tests and did not clean state on
panic. The fourth test could therefore race with a filter mutation. Other
tests in this binary do not intentionally mutate the warning provider; warning
lines interleaved into their output came from the concurrently running tests.
The separate LRU incident remains unresolved and was not attributed to this
warning-state race.

## Test-only correction

`WarningTestGuard` now serializes all four warning-sensitive tests in this
process and performs RAII cleanup on both entry and drop:

- clear any handler and queued/history state;
- restore `WarningFilter::Default` before each test;
- release the process-global handler/filter state on normal return or panic;
- recover a poisoned test mutex so one failed test does not cascade into
  unrelated warning-test failures.

The provider remains process-global, and the production warning filter,
handler, callback ordering, and mesh enumerator behavior are untouched.

## Verification

- Focused single test: passed.
- Focused parallel binary with `--test-threads=11`: 11 passed.
- Controlled 30-run stress loop of that parallel binary: all 30 passed.
- `cargo clippy --test mesh_enumerator_test -- -D warnings`: passed.
- `cargo fmt --all -- --check`: passed.
- `git diff --check`: passed.

No full workspace run was performed; the root agent owns the integrated gate.
No Python, native, Cargo, graph, index, or production-source changes were
made.
