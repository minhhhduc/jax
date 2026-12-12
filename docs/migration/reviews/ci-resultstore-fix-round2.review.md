# CI ResultStore CLI fix-round-2 review

## Verdict

**Round-3 finding fixed.** Round 2 resolves the three prior
parser findings: a bare `-` is positional (including third-slot integer
conversion), explicit help-value errors use the canonical `-h/--help` action
name, and required positional errors precede unknown-option extras. The 14
tests exercise the real Cargo executable and the previous C0, `--`, help,
negative-underscore, ordering, repr, macro, basename, and workflow branches.

Round 3 routes explicit help-value diagnostics through the shared Python repr
helper and adds exact real-process coverage for control, quote, backslash, and
U+2028 payloads. The implementation report is
[`ci-resultstore-fix-round3.author.md`](ci-resultstore-fix-round3.author.md).

Baseline: JAX 0.12.1 commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`,
`docs/migration/reviews/ci-resultstore-fix-round2.author.md`,
`ci/utilities/report_resultstore_link.rs`, and
`tests/ci/utilities/report_resultstore_link_test.rs`. The argparse comparison
uses CPython 3.12's official
[`argparse.py`](https://raw.githubusercontent.com/python/cpython/v3.12.0/Lib/argparse.py).
No production, Cargo, graph, or index files were changed by this review.

## Historical remaining finding (fixed in round 3)

### P2 — Explicit help-value diagnostics still omit Python `repr` escaping

`help_explicit_argument` at `ci/utilities/report_resultstore_link.rs:212-220`
now correctly returns the canonical `-h/--help` action name, but
`parse_args` formats `explicit` as a raw single-quoted string. CPython's
`consume_optional` formats this argument with `%r` (the same Python string
representation used by the invalid-integer branch).

Trigger the actual binary with a long-option abbreviation containing a newline,
for example `d i "--h=a<newline>b"` (or a quote/backslash in place of the
newline). Python emits `ignored explicit argument 'a\\nb'` (with the source
quote-selection rules); Rust currently emits a physical newline inside the
diagnostic. The canonical simple-value case `--h=foo` is now correct, but the
new test does not cover control characters, quotes, or backslashes in a help
value.

Route `explicit` through the existing shared `python_repr` helper and add
process-level exact stderr cases for `--h=`, `--h=a\nb`, and a value containing
quotes/backslashes. Do not duplicate the repr implementation.

## Prior findings verified addressed

- The one-character guard before the unknown-option branch makes `-` a
  positional. `- i 0` succeeds with the raw description, while `d i -`
  reaches the source-shaped invalid-integer diagnostic.
- `-hfoo`, `--h=foo`, and other long help abbreviations report
  `argument -h/--help: ignored explicit argument 'foo'` and exit 2.
- Required positional checks now occur before extras are reported. `d i
  --unknown` reports missing `bazel_exit_code`; with all three positionals,
  multiple unknown extras remain ordered and are reported together.
- C0 U+001C..U+001F remain rejected; non-ASCII Python whitespace, Unicode Nd,
  signs, underscores, and BigInt values remain supported.
- Ordered conversion precedes a later help option; `--` makes literal `-h`
  and negative underscore tokens positional; help abbreviations work; exact
  help spacing and argv0 basename are preserved.
- Invalid integer values use the shared `jax::_src::deprecations::python_repr`.
  Its body remains unchanged; only the documented public, `#[doc(hidden)]`
  visibility is used by this binary. The forwarding macro remains `$crate`-
  anchored, with the test adapter's root re-export, local-shadowing check, and
  single-evaluation check intact.
- Real process tests assert exact notice/error workflow bytes, empty stdout,
  stderr placement, and status 0 for both zero and nonzero Bazel values. The
  utility makes no network/provider call.

## Verification

```text
cargo test --test report_resultstore_link_test --no-default-features
14 passed; 0 failed

cargo clippy --test report_resultstore_link_test --bin report_resultstore_link --no-default-features -- -D warnings
Finished successfully; no warnings

rustfmt --edition 2024 --check ci/utilities/report_resultstore_link.rs tests/ci/utilities/report_resultstore_link_test.rs
Passed
```

Additional real-binary checks:

```text
cargo run --quiet --bin report_resultstore_link -- d i 0 --unknown --unknown2
exit 2; stderr: unrecognized arguments: --unknown --unknown2

cargo run --quiet --bin report_resultstore_link -- d i --h=foo
exit 2; stderr action name: argument -h/--help

cargo run --quiet --bin report_resultstore_link -- d i "--h=a<newline>b"
exit 2; stderr contains the escaped Python repr `a\\nb` (fixed in round 3)
```

No broad workspace test, full-workspace Clippy claim, Cargo mutation, or graph
freshness/completeness claim is made. The Rust GitNexus index was not refreshed.

## Scoped residual boundary

`BigInt` intentionally accepts arbitrary precision; a default CPython 3.12
build may enforce its decimal-digit security limit. That is an explicit
runtime-boundary adaptation, not machine-integer narrowing. This CLI performs
no native/provider or network operation, so no provider error-category parity
is claimed here.

