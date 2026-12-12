# `python_repr` round-3 scoped re-review

Review date: 2026-12-10

Scope: the author's shared `deprecations::python_repr` fix and its
deprecation/LRU callers and tests. The comparison target is CPython 3.12's
`unicode_repr` implementation in
<https://chromium.googlesource.com/external/github.com/python/cpython/+/refs/heads/3.12/Objects/unicodeobject.c>
(especially the implementation at lines 12359-12519). This is a scoped
representation review, not a whole-project parity claim.

## Prior finding status

The prior quote-selection finding is **addressed**. Canonical-helper routing is
also **addressed** for the reviewed deprecation and LRU callers. Full Unicode
printability is **not fully addressed** for valid Rust private-use/unassigned
scalars; that bounded residual is detailed below and is not a regression from
the quote-selection fix.

- `src/_src/deprecations.rs:513-558` now uses CPython's rule: start with a
  single quote; use a double quote only when at least one single quote is
  present and no double quote is present; when both are present, retain the
  single quote and escape single quotes. It does not minimize quote counts.
  This matches CPython's `squote`/`dquote` logic at lines 12373-12421.
- Backslashes, the special tab/newline/carriage-return escapes, ASCII control
  bytes, and non-printable Unicode are escaped in the same ordering and width
  classes as CPython's output loop (lines 12438-12513). The focused tests cover
  mixed quotes, `U+200B`, `U+2028`, `U+00A0`, ASCII controls, and a printable
  non-ASCII sample. LRU warning tests cover single-only, double-only, and both-
  quote keys, including both-present cases where quote-count minimization
  would have selected the wrong delimiter.
- All reviewed string-representation callers use this one helper. `rg`
  inspection found the deprecation error paths at `deprecations.rs:80-84,508`
  and all LRU diagnostic paths at `lru_cache.rs:166-189,268`; no divergent
  local repr implementation remains in those slices.

## Superseded residual note

The initial review recorded a residual gap for valid Rust private-use `Co` and
unassigned/non-character `Cn` scalars (`U+E000`, `U+0378`, and similar values).
The Unicode-data follow-up below supersedes that note: the category allowlist
now rejects those values and the new tests cover them. Rust `char` still cannot
contain surrogate `Cs` code points, so those remain a representation limit.

## Verification

On Windows:

- `cargo test --test deprecation_test`: **13 passed**.
- `cargo test --test lru_cache_test`: **15 passed**.
- `cargo clippy --test logging_config_test --test hardware_utils_test
  --test lru_cache_test --test deprecation_test -- -D warnings`: **passed**.
- `cargo test --all-targets`: **passed** (all current targets).
- `cargo clippy --all-targets -- -D warnings`: **failed** on the unrelated
  `src/_src/effects.rs:17` unused `num_bigint::BigInt` import.
  The scoped Clippy command above remains green; this review did not alter the
  unrelated file.

No Python oracle was run. The behavior comparison above is from the pinned
CPython C source and direct Rust source/test inspection. No source, Cargo, or
graph/index state was modified by this review.

## Unicode-data follow-up receipt

Review date: 2026-12-10. The author replaced the former hand-maintained
non-printability ranges with an explicit `L`/`M`/`N`/`P`/`S` general-category
allowlist plus ASCII space in `deprecations.rs:561-591`. This is the right
abstraction for CPython 3.12's printability rule: CPython escapes `C` and `Z`
categories other than ASCII space, while printable letters, marks, numbers,
punctuation, and symbols remain literal. The implementation covers:

- `Co` private-use (`U+E000`, `U+F0000`) and `Cn` unassigned/non-character
  (`U+0378`, `U+10FFFF`) with `\\u`/`\\U` widths;
- `Cc`, `Cf`, `Zs`, `Zl`, and `Zp` examples with the expected `\\xNN` or
  `\\uNNNN` widths and lowercase hex;
- printable letters, combining marks, punctuation, currency/symbols, and an
  emoji remaining literal; and
- quote selection unchanged: single-only uses double quotes, double-only uses
  single quotes, and both use single quotes with only single quotes escaped.

The tests now contain 16 deprecation cases and passed. Rust `char` is a Unicode
scalar value, so surrogate (`Cs`) inputs cannot occur in a Rust `str`; the
contract correctly limits parity claims to representable Rust scalars and the
CPython 3.12/Unicode 15.0 data revision.

### Dependency/data verification

`Cargo.toml` requests `unicode-general-category = "0.6.0"`, `Cargo.lock`
resolves exactly `0.6.0`, and the installed crate source exposes
`UNICODE_VERSION = (15, 0, 0)`. An independent read-only fixture check verified
all three values, and `cargo tree --locked -i unicode-general-category` showed
only this crate as the consumer. No project-level compile/test assertion binds
the contract to `UNICODE_VERSION`; the current lockfile and this receipt are
the evidence. A future dependency update should add such an assertion or
otherwise fail when the data revision moves away from the CPython 3.12 target.

### Follow-up verification

- `cargo test --test deprecation_test`: **16 passed**.
- `cargo clippy --test deprecation_test -- -D warnings`: **passed**.
- `cargo test --test lru_cache_test`: **15 passed**.
- `cargo clippy --test lru_cache_test -- -D warnings`: **passed**.
- Independent read-only dependency/data fixture check: **passed**.
- No Python oracle, source, Cargo, or graph/index mutation was used.

The CPython reference is the official 3.12
[`unicode_repr`](https://chromium.googlesource.com/external/github.com/python/cpython/+/refs/heads/3.12/Objects/unicodeobject.c)
implementation; this receipt does not claim parity with later Unicode/Python
revisions.
