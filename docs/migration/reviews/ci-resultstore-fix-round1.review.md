# CI ResultStore CLI fix-round-1 review

## Verdict

**Round-2 findings fixed.** The round-1 changes correctly
address all five findings from the initial review: C0 separators are rejected,
ordered option processing and `--` are implemented, help spacing and argv0
basename match the source, diagnostics use the shared `python_repr`, and the
forwarding macro is `$crate`-anchored. Round 2 additionally fixes bare-dash
positionals, canonical help-value diagnostics, and required-argument
precedence. The implementation report is
[`ci-resultstore-fix-round2.author.md`](ci-resultstore-fix-round2.author.md).

Baseline: JAX 0.12.1 commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`,
`docs/migration/reviews/ci-resultstore-fix-round1.author.md`,
`ci/utilities/report_resultstore_link.rs`, and
`tests/ci/utilities/report_resultstore_link_test.rs`. The parser comparison
uses CPython 3.12's official
[`argparse.py`](https://raw.githubusercontent.com/python/cpython/v3.12.0/Lib/argparse.py)
implementation. No production, Cargo, graph, or index files were changed by
this review.

## Findings (fixed in round 2)

### P1 — A bare `-` is incorrectly classified as an unknown optional

At `ci/utilities/report_resultstore_link.rs:246`, every non-negative token
starting with `-` is put in `extras`. CPython 3.12's `_parse_optional` first
returns a positional for a one-character option string (including `"-"`).

Trigger: `report_resultstore_link - i 0`.

- Source: description is `"-"`, status 0, and the notice contains the raw
  description.
- Rust: status 2 with `unrecognized arguments: -`.

The same classification affects `d i -`: source reaches `int("-")` and emits
the invalid-integer diagnostic, while Rust emits an unrecognized-argument
diagnostic. Preserve the one-character positional guard before the unknown
optional branch and add real-binary regressions.

### P1 — Explicit help-value diagnostics use the abbreviation, not argparse's action name

`help_explicit_argument` at `ci/utilities/report_resultstore_link.rs:212-220`
reports the input spelling (`-h`, `--h`, or `--help`) in the error. Argparse
constructs the `ArgumentError` from the help action, whose action name is the
joined option list `-h/--help` (see `_get_action_name` and
`consume_optional` in the pinned source).

For example, `d i --h=foo` and `d i -hfoo` should both exit 2 with:

```text
argument -h/--help: ignored explicit argument 'foo'
```

The current executable emits `argument --h: ...` and `argument -h: ...`
respectively. The new test only asserts the old, Rust-shaped `argument -h`
text and does not cover long-option abbreviations with attached values. Use
the canonical action name for this family and add exact process stderr cases.

### P1 — Missing-required-argument precedence is wrong when an unknown optional is present

The special case at `ci/utilities/report_resultstore_link.rs:274-281` returns
`unrecognized arguments` whenever two positionals and any extras are present.
CPython's `_parse_known_args` checks required positional actions before returning
the collected extras (pinned `argparse.py`, lines 1947-1969).

Trigger: `report_resultstore_link d i --unknown`.

- Source: status 2 and `the following arguments are required: bazel_exit_code`.
- Rust: status 2 and `unrecognized arguments: --unknown`.

Likewise, an unknown optional between the first and second positional can
produce a missing positional diagnostic before the unknown-argument report.
Model the required-action check precedence for this fixed three-positional
parser and test the actual binary.

## Addressed findings and verified behavior

- `parse_python_int` now uses the CPython 3.12 accepted whitespace set and
  rejects U+001C..U+001F. Unicode Nd blocks, signs, underscore placement, and
  arbitrary-precision values remain supported.
- Option processing is ordered. Conversion happens before a later help option;
  `--` makes a literal `-h` positional; `--h`/`--he`/`--hel` help abbreviations
  work; negative underscore spellings are option-shaped before `--` but become
  valid Python integer input after `--`.
- The executable's exact help bytes, formatter spacing, and basename are
  checked through `CARGO_BIN_EXE_report_resultstore_link`.
- Invalid integer controls, quotes, and backslashes route through the existing
  `jax::_src::deprecations::python_repr`. The helper's body was not duplicated
  or changed; only its documented `pub`/`#[doc(hidden)]` visibility supports
  this standalone Cargo binary.
- The forwarding macro uses `$crate::report_resultstore_link`. The integration
  fixture re-exports that helper at its crate root, tests a colliding local
  function, and checks each argument is evaluated once.
- The shared message core keeps zero as the sole notice case and all tested
  nonzero BigInt values (including a huge negative) as error cases. Manual real
  process smoke checks confirmed exact stderr workflow output, empty stdout,
  and exit 0 for both branches. No GitHub or ResultStore request is made.

## Focused checks

```text
cargo test --test report_resultstore_link_test --no-default-features
14 passed; 0 failed

cargo clippy --test report_resultstore_link_test --bin report_resultstore_link --no-default-features -- -D warnings
Finished successfully; no warnings

rustfmt --edition 2024 --check ci/utilities/report_resultstore_link.rs tests/ci/utilities/report_resultstore_link_test.rs
Passed
```

`cargo fmt --all -- --check` was also attempted but reports only concurrent
formatting differences in `tests/ci/utilities/convert_msys_paths_to_win_paths_test.rs`,
outside this review's owned files. No broad test or full-workspace Clippy claim
is made.

The 14-test target is no longer standalone-only: it invokes the real executable
for help, ordering, terminator, C0, negative-underscore, and repr cases. It
also asserts complete success and nonzero workflow bytes through the process,
plus bare-dash, canonical help-value, and missing-required precedence cases.

## Scoped residual boundaries

The Rust `BigInt` path intentionally accepts arbitrary precision, while a
default CPython 3.12 build may enforce its decimal-digit security limit; this is
an explicit runtime-boundary adaptation, not machine-integer narrowing. The
utility performs no native/provider or network operation, so no provider
error-category fidelity is claimed here. The Rust GitNexus index was not
refreshed for this review; graph completeness is not inferred from this source
and executable evidence.

