# CI ResultStore CLI review

## Verdict

**Round-1 findings fixed.** The workflow message core and parser now cover the
reviewed source behaviors, and the focused target exercises the real Cargo
executable. The original findings below are retained as historical evidence;
the round-1 implementation report is
[`ci-resultstore-fix-round1.author.md`](ci-resultstore-fix-round1.author.md).

Baseline reviewed: pinned `jax/ci/utilities/report_resultstore_link.py` from the
author report, `ci/utilities/report_resultstore_link.rs`,
`tests/ci/utilities/report_resultstore_link_test.rs`, and the Cargo target
wiring. Python reference details were checked against CPython 3.12's
[`argparse.py`](https://raw.githubusercontent.com/python/cpython/v3.12.0/Lib/argparse.py),
[`unicodeobject.c`](https://raw.githubusercontent.com/python/cpython/v3.12.0/Objects/unicodeobject.c),
and [`longobject.c`](https://raw.githubusercontent.com/python/cpython/v3.12.0/Objects/longobject.c).

## Historical blocking findings (fixed in round 1)

### P1 — Help output and program name are not exact

`ci/utilities/report_resultstore_link.rs:165-169` hard-codes spacing that does
not match Python 3.12's default `argparse.HelpFormatter`. In particular, the
source has four spaces after `invocation_id`, two after `bazel_exit_code`, and
seven after `-h, --help` before the help text; the Rust output has two, two, and
two respectively. The existing assertion only checks `starts_with("usage:")`,
so it cannot detect this.

The executable also passes the complete `env::args().next()` path into the
formatter (`:291-294`). Python's default `prog` is the executable basename,
whereas the Rust smoke output contains the full Windows path. Run the actual
binary with `--help` and compare all stdout bytes, including usage, spacing,
and program name.

### P1 — C0 separators are incorrectly accepted by `int()` emulation

`parse_python_int` at `ci/utilities/report_resultstore_link.rs:126-128`
explicitly trims U+001C..U+001F. That is not Python 3.12 `int(str)` behavior:
`_PyUnicode_TransformDecimalAndSpaceToASCII` preserves every character below
ASCII 0x80, and the subsequent ASCII `Py_ISSPACE` checks in `longobject.c` do
not treat U+001C..U+001F as whitespace. The author report's statement that
these C0 controls are accepted “the same as `str.strip`” is therefore false;
`str.strip` and `int` take different paths here.

For example, `parse_python_int("\\u{1c}1\\u{1f}")` currently returns `1`, while
Python's `type=int` rejects the value and argparse exits 2. Remove the C0
special case and add a regression through the CLI. Non-ASCII Unicode whitespace
that Python normalizes remains a separate, valid case.

### P1 — Optional-argument classification and `--` handling diverge

`parse_args` at `ci/utilities/report_resultstore_link.rs:176-207` scans every
token for `-h`/`--help` before parsing and otherwise treats the fixed positions
as positional strings. Python argparse instead recognizes options in order,
honors `--` as the end-of-options marker, and uses the 3.12 negative-number
matcher `r'^-\d+$|^-\d*\.\d+$'`.

Concrete mismatches:

* `d id -- -h`: Python treats `-h` as the third positional and reports the
  invalid integer (status 2); Rust returns help (status 0) because it scans
  through `--`.
* `d id -1_000` (also `-١_٢`): Python 3.12's negative-option matcher does not
  include underscores, so argparse reports an unrecognized option (status 2).
  Rust parses the token as an integer and emits a ResultStore error (status 0).
  With `--` before it, Python does pass the underscore spelling to `int`, which
  is a useful regression distinction.
* Unknown option-shaped tokens are not classified like argparse optionals,
  and the global help pre-scan can return help for a token that source argparse
  would process as a positional or error.

Implement the small option-state machine needed for these three positional
arguments, including `--` and the source negative-number rule, and test through
the real process. This does not require a general argparse reimplementation.

### P1 — The forwarding macro is not hygienic

`ci/utilities/report_resultstore_link.rs:244-246` expands to an unqualified
`report_resultstore_link(...)`. It therefore depends on a caller importing a
same-named function and can be redirected or fail when a caller has a local
function/import with that name. The current test imports the helper into the
test scope, so it masks the defect and does not test local shadowing or
side-effect evaluation. Since this source is a standalone binary crate, anchor
the expansion to `$crate::report_resultstore_link` and adapt the `#[path]` test
fixture to expose that helper at the test crate root. Add a fixture with a
colliding local name and arguments whose evaluation count is observable.

### P2 — Invalid-value diagnostics are not Python `repr`

The error at `ci/utilities/report_resultstore_link.rs:202-205` interpolates the
raw third argument between single quotes. Python argparse formats the value with
`repr`, escaping newlines, backslashes, and embedded quotes. A value such as a
third argument containing `a\nb` therefore produces different stderr (and the
Rust output contains an extra physical line). Add exact stderr tests for control
characters, quotes, and backslashes after fixing this.

## Verified behavior and coverage

The shared message path is correct in the reviewed cases: zero is the only
notice branch; every tested nonzero `BigInt` (including a huge negative value)
uses the error branch; raw description and invocation strings, URL text,
`%0A%0A`, prefixes, and final newlines are preserved; stdout remains empty for
normal invocations; and no GitHub/ResultStore network call is made. The Unicode
Nd table includes the adjacent mathematical digit blocks, and the existing
positive underscore-placement checks are useful. Python's arbitrary-precision
integer digit-limit/runtime behavior remains an intentional native-runtime
boundary rather than evidence of a machine-integer narrowing bug.

Current Cargo-target checks (after the concurrent manifest wiring appeared):

```text
cargo test --test report_resultstore_link_test --no-default-features
12 passed; 0 failed

cargo clippy --test report_resultstore_link_test --bin report_resultstore_link --no-default-features -- -D warnings
Finished successfully; no warnings
```

The focused test file retains a `#[path]` module adapter for direct functions
and also invokes the real executable through `CARGO_BIN_EXE_report_resultstore_link`.
It now covers full-help bytes, C0 rejection, `--`/negative underscore option
cases, invalid-value escaping, and macro hygiene. No broad workspace test or
claim about native/provider error classes was made in this review. Workspace
`cargo fmt --all -- --check` remains blocked by unrelated concurrent MSYS
utility formatting; the owned files pass standalone rustfmt.

