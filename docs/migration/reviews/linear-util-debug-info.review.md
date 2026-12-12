# `jax._src.linear_util` debug-info review

Review date: 2026-12-12.

Scope: commit `fb30c47` (`src/_src/linear_util.rs`, its `_src` macro
forwards, module wiring, and `tests/linear_util_test.rs`) against the pinned
`jax/jax/_src/linear_util.py` lines 280–425 and its debug-info tests/helpers.
This is a bounded review of the metadata slice; `WrappedFun`, `api_util`,
native pytree traversal, and the remaining `linear_util` implementation stay
active.

Status after round-1 fix review: all three findings below are addressed by
commit `b8ac772`; see `linear-util-debug-info-fix-round1.review.md` for the
verification record. The original finding text is retained as historical
review context.

## Findings

### P1 — `DebugInfo` is publicly mutable despite the immutable NamedTuple contract

`src/_src/linear_util.rs:112-119` exposes every `DebugInfo` field as `pub`.
Consequently a caller can assign `traced_for`, `func_src_info`, `arg_names`, or
`result_paths` directly through a mutable binding, bypassing `_replace`-style
construction and the shared immutable allocations. The pinned source uses an
immutable `NamedTuple`; its only update operation is `_replace`, and the
author contract explicitly calls this an immutable metadata value. Direct
field mutation can leave a metadata object inconsistent with the source
invariants while callers still hold clones of the old value.

Make the fields private and expose read-only accessors (or an explicitly
immutable public view), keeping `replace` as the update path. Preserve the
field order and the existing Arc sharing when replacing one field. Add a
compile/runtime check that source consumers can read fields but cannot mutate
the value outside the module.

### P2 — `func_filename`/`func_lineno` do not implement the pinned regex’s newline behavior

`src/_src/linear_util.rs:369-383` hand-parses the source string, but the source
uses `r'([^ ]+)( at (.+):(\d+))?$'`. Python’s default `.` does not match an
embedded `\n`, while `$` also accepts a single terminal newline. The Rust
parser instead accepts a newline in the filename and rejects a valid terminal
newline. For example, `"f at file\nname:12"` must not parse, while
`"f at file:12\n"` parses as filename `file`, line `12` under the source
regex; the Rust code does the opposite for these newline cases. This is
observable in both filename and line metadata and can affect diagnostics.

Implement the equivalent anchored regex/state machine: reject `\n` inside
the greedy filename, and allow exactly the source regex’s optional final
newline after the decimal line. Keep literal-space matching, greedy colon
handling, Unicode `Nd`, and arbitrary-precision line conversion unchanged.

### P2 — `_clean_keystr_arg_names` accepts an empty flat-index payload

`src/_src/linear_util.rs:352-367` replaces every `<flat index ...>` span whose
closing `>` exists, including `<flat index >`. The pinned helper uses
`re.compile(r"<flat index ([^>]+)>")`; `+` requires at least one character, so
the source leaves `<flat index >` unchanged. This can alter an unusual but
valid provider key string and makes the public clean helper non-equivalent.

Require at least one non-`>` character before replacing a token. Add a focused
case for the empty token and retain the existing malformed-token behavior.

## Behavior checked without findings

- `initial_result_paths()` returns one process singleton and `is_same` uses
  identity (`Arc::ptr_eq`), while safe/filter result-path checks reject every
  `Initial`/callable representation like source `isinstance` checks.
- Callable result paths are not executed during construction, cloning, or
  ordinary access; `resolve_result_paths` checks the singleton marker before
  invoking a callback and preserves `SourceError` class/message/cause on
  failure. Known/unknown path filtering keeps source asymmetry and zip
  truncation. The private marker constructor currently makes a non-singleton
  `InitialResultPaths` unconstructible outside the module; if an internal
  instance is added later, the current `unreachable!()` after the identity
  assertion would need to return unchanged metadata as source does.
- `replace` preserves unchanged Arc-backed fields and the named-tuple field
  order; `replace_func_name`, argument/result safety checks, unknown-name
  sentinels, and provider error propagation follow the bounded source
  behavior. The provider boundary is the documented Rust adaptation and does
  not invent a pytree traversal.
- The source-location parser preserves greedy filename colons, literal-space
  matching, Unicode decimal digits, and arbitrary-precision lines apart from
  the newline cases reported above.
- `missing_debug_info` forwards the complete source message through the shared
  warning provider with `DeprecationWarning` category and warning-filter error
  promotion; no second warning system is introduced.
- Function and bang-macro forms route to the same `$crate` functions. Each
  macro input is evaluated once, and the source-shaped `_missing_debug_info`
  alias avoids a root macro collision.

## Verification

- `cargo test --test linear_util_test`: **7 passed**.
- `cargo clippy --test linear_util_test -- -D warnings`: **passed**.
- `cargo fmt --all -- --check`: **passed**.

The upstream checkout is pinned to JAX 0.12.1 commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`; the inspected source hash is
`B58B9EF51570D5492A8AD3E2C69812D6B8FF93FCCC80F3595061D636500B8072`.
The connected GitNexus registry did not expose either the upstream `jax`
repository or a current `rust-jax` index, so no graph-backed caller claim is
made. No GitNexus/depgraph store, source, Cargo, or metadata/index file was
modified by this review.

