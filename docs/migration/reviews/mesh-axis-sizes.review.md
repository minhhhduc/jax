# Review: `_canonicalize_axis_sizes`

Candidate reviewed: `5badded8fb3fd83fac4098aafd086d93820ff3b5` in
`work/mesh-axis-sizes`. The source baseline is JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`, specifically
`jax/jax/_src/mesh_utils.py:804-812`; its direct caller is
`create_device_mesh` at lines 849-850. No Python runtime or oracle was used.

## Findings

### P1 — decimal-string conversion omits Python's 4300-digit limit

`src/_src/mesh_utils.rs:390-413` normalizes every accepted decimal string and
passes it directly to `BigInt::parse_bytes`, with no digit-count guard. Python
3.12's default `int(str)` limit is 4300 decimal digit characters (excluding
sign, separators, and surrounding whitespace); a 4301-digit string therefore
raises `ValueError`, which the source helper catches and turns into `None`.
The candidate instead returns `Some` with an arbitrary-precision value. The
Rust source-map parser already records this same 4300-digit boundary, but that
logic is not reused here. Add an ASCII-normalized digit count before the
arbitrary-precision parse and preserve the conversion-failure short circuit.

Reference evidence: CPython 3.12 documents the default conversion limit in
`sys.int_info.default_max_str_digits` and the resulting `ValueError`; the
CPython 3.12 long-object implementation uses the same decimal conversion
boundary. See <https://docs.python.org/3.12/library/stdtypes.html#integer-string-conversion-length-limitation>
and <https://github.com/python/cpython/blob/3.12/Include/internal/pycore_long.h>.

### P1 — four Unicode whitespace separators are rejected instead of trimmed

`parse_axis_size_string` at `src/_src/mesh_utils.rs:363-379` omits U+001C,
U+001D, U+001E, and U+001F. CPython's decimal-and-space normalization uses
`Py_UNICODE_ISSPACE`, which includes those control separators; strings such as
`"\u001c123\u001f"` are accepted by `int(s)` and become 123. The candidate
returns `None`, because the first separator is neither trimmed nor a decimal
digit. Extend the exact whitespace predicate, retaining the current rejection
of internal non-space characters and the existing underscore rules.

Reference evidence: CPython 3.12's
`_PyUnicode_TransformDecimalAndSpaceToASCII` maps every
`Py_UNICODE_ISSPACE` character to ASCII space before integer parsing (lines
9451-9492 in
<https://github.com/python/cpython/blob/3.12/Objects/unicodeobject.c>).

### P1 — `None` has no conversion representation in the public Rust seam

The source `int(None)` raises inside the helper's bare `except` and therefore
returns `None`. The candidate has implementations for primitive integers,
bool, floats, strings, `BigInt`, references, and `Result<T, SourceError>`, but
no `AxisSizeItem` implementation for `Option<T>` or another concrete
`None` representation (`src/_src/mesh_utils.rs:201-462`). Consequently a
caller cannot pass a `None` item to `_canonicalize_axis_sizes` at all: the
generic call fails to compile rather than consuming that item, returning
`Ok(None)`, and short-circuiting later items. Add the narrow `Option<T>`
adapter (or document and expose an equivalent concrete sentinel) so
`None` is a conversion failure while provider/iterator failures remain the
separate `Iterator` variant. This does not require a generic Python object VM.

## Verified behavior

- `bool`, signed/unsigned Rust integers, and arbitrary `BigInt` values retain
  exact integer results without narrowing.
- Finite `f32`/`f64` conversion performs truncation toward zero correctly for
  signed zero, subnormals, negative fractions, and very large finite binary64
  values; NaN and infinities are conversion failures.
- ASCII signs, underscores, Unicode decimal digits, ordinary Unicode
  whitespace, one-shot consumption, source-order processing, first-failure
  short-circuiting, and macro expression evaluation are covered and align for
  the exercised cases.
- `AxisSizeItemError::Conversion` is caught and returns `Ok(None)`, while the
  explicit `Result<T, SourceError>::Err` adapter produces `Iterator` and
  propagates outside that catch. No later item is consumed after either
  terminal path.
- The function-like root and facade macros forward one expression to the
  shared implementation. The Rust tree has no `create_device_mesh` caller
  wired to this helper yet; that is the documented active caller frontier, not
  a defect in this leaf.

## Existing parser and scope notes

The candidate duplicates a Unicode decimal-block table in `mesh_utils.rs`.
The existing `clusters::slurm_cluster::decimal_digit` helper computes Unicode
decimal values without a hand-maintained block list, but its surrounding parser
has different error and whitespace contracts. This is a P2 maintenance risk:
factor only the scalar digit primitive (or add a shared exact parser) without
changing the cluster CLI behavior or source hierarchy. It is not counted as a
fourth semantic finding here.

The candidate Rust index is stale for this commit. The pinned upstream source
and local source/caller inspection above were used directly; no graph, index,
Cargo, source, test, or native files were changed except this review document.

## Checks

- `cargo test --test mesh_axis_sizes_test -- --nocapture`: 5 passed.
- `cargo clippy --test mesh_axis_sizes_test -- -D warnings`: passed.
- `cargo fmt --all -- --check`: passed.
- `git diff --check`: passed.

No full workspace run, graph refresh, commit, or push was performed.

## Reviewer correction

The Unicode-control-separator finding above is rejected. CPython 3.12 copies
U+001C--U+001F unchanged during decimal-string normalization and rejects them;
the candidate intentionally preserves that behavior. Non-ASCII whitespace such
as U+00A0 and U+2003 is accepted. The implementation fixes the remaining
4300-digit and `Option<T>` findings, with focused regressions for both cases.
