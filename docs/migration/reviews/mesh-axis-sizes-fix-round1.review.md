# Re-review: `_canonicalize_axis_sizes` fix round 1

Candidate reviewed: `ffd68727ea5a6acb17975c691bdad1a2a0be2159` in
`work/mesh-axis-sizes`. The pinned source is JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`, specifically
`jax/jax/_src/mesh_utils.py:804-812`; its direct caller is
`create_device_mesh` at lines 849-850. This re-review is limited to the
fixes in that candidate and does not claim the broader mesh API complete.

## Result

No actionable semantic findings remain in the reviewed leaf.

### Retraction of the earlier control-separator finding

The earlier review's claim that U+001C--U+001F should be accepted was false
and is explicitly retracted. The candidate's rejection is correct for the
pinned CPython 3.12 integer-string path:

1. `Objects/unicodeobject.c:8245-8282` in
   `_PyUnicode_TransformDecimalAndSpaceToASCII` copies characters below
   ASCII 0x80 unchanged; it does not turn U+001C--U+001F into an ASCII space.
2. `Objects/longobject.c:2640-2655` sends the transformed string through
   `PyLong_FromString`.
3. `Python/pyctype.c:32-35` does not mark 0x1C--0x1F as `Py_ISSPACE`.

Therefore a string such as `"\u001c123\u001f"` remains invalid, while the
candidate's NBSP and EM SPACE regression covers the non-ASCII whitespace that
the decimal transform does map to ASCII space. The focused test also retains
the explicit U+001C/U+001F rejection regression.

### Fixed 4300-digit boundary

`parse_axis_size_string` now counts `ascii.len()` after signs and surrounding
whitespace have been removed, underscores have been validated and removed,
and every accepted Unicode decimal digit has been normalized to one ASCII
digit. The 4300-digit case is accepted and the 4301-digit case returns the
conversion-failure result. This matches the Python 3.12 default decimal
conversion limit documented at
<https://docs.python.org/3.12/library/stdtypes.html#integer-string-conversion-length-limitation>.
The check precedes arbitrary-precision parsing, so it cannot be bypassed by
the Rust `BigInt` representation.

### `None`/`Some` and failure phase

The narrow `Option<T>` adapter delegates `Some(value)` and maps `None` to the
same conversion-failure variant caught by `_canonicalize_axis_sizes`. The
one-shot test consumes `Some(7)`, then `None`, and does not consume the later
item. The `Result<T, SourceError>` adapter continues to mark provider/iterator
failure separately; conversion failures return `Ok(None)`, while iterator
failures propagate with their original class and message. This preserves the
source loop's order and short-circuit boundary without introducing a generic
object runtime.

### Numeric and parser audit

The existing implementation still preserves the bounded Rust seam's source
semantics: bools and arbitrary-precision integers are exact; finite f32/f64
values truncate toward zero (including signed zero, subnormals, negative
fractions, and large finite binary64 values); NaN and infinity are conversion
failures; signs, single-between-digit underscores, Unicode decimal digits,
and the supported surrounding Unicode whitespace are validated in source
order. The focused tests cover these families, the normalized digit limit,
invalid separators, nonfinite floats, and one-shot evaluation.

The Unicode decimal-block table remains duplicated in this module. That is a
bounded P2 maintenance risk, not a semantic acceptance blocker: factoring it
would need to preserve the other parser's distinct whitespace/error contract
and is outside this fix round.

The root and facade macros still forward one expression to the shared helper
and evaluate it once. No Rust `create_device_mesh` caller is wired yet; that
remains the documented active caller frontier rather than a defect in this
leaf.

## Verification

- `cargo test --test mesh_axis_sizes_test -- --nocapture`: 6 passed.
- `cargo clippy --test mesh_axis_sizes_test -- -D warnings`: passed.
- `cargo fmt --all -- --check`: passed.
- `git diff --check`: passed.

The initial `mesh-axis-sizes.review.md` artifact was left untouched. This
re-review adds only this document; no Rust, test, Cargo, native, graph, or
index files were changed, and no commit or push was performed.
