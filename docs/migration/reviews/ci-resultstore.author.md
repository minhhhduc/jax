# `ci/utilities/report_resultstore_link.py` author report

## Source mapping

- Baseline: `jax/ci/utilities/report_resultstore_link.py` at JAX 0.12.1
  (`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`).
- Rust implementation: `ci/utilities/report_resultstore_link.rs`.
- Focused checks: `tests/ci/utilities/report_resultstore_link_test.rs`.

The three source positional arguments are retained. `parse_args` and `run_with`
provide the source argparse outcomes (help on stdout, parse diagnostics on
stderr, and status 2 for parse failures). Valid invocations return status 0,
as the source `main` does not return the Bazel status. ResultStore exit values
are represented by `num_bigint::BigInt`, so positive, negative, and arbitrary-
precision values are classified without machine-integer narrowing.

`parse_python_int` implements the source `type=int` spelling for ASCII and
Unicode 15 whitespace normalized by CPython, Unicode `Nd` digits, signs, and
single underscores between digits. C0 separators U+001C..U+001F are rejected,
matching `int()` even though `str.strip()` treats them as whitespace. The
Unicode category crate supplies the pinned Unicode 15 data; no Python runtime
or oracle is used.

`resultstore_link_message` is the shared core for the direct function and the
function-like `report_resultstore_link!` forwarding macro. Invalid-value
diagnostics reuse the existing `jax::_src::deprecations::python_repr`
contract. The CLI preserves raw description and invocation strings, URL
construction, `%0A` literals, exact notice/error prefixes, and the final
newline; it makes no external GitHub or ResultStore request.

## Verification

The focused test covers success, positive/negative/huge exit values, exact
stdout/stderr placement and workflow text, raw strings, argparse help/errors,
Unicode/underscore integer forms, and arbitrary precision. Cargo manifest
wiring is coordinated separately because the shared `Cargo.toml` is owned by
another worker.

## Known adaptation

Rust cannot reproduce `argparse`'s internal formatter object or Python's
dynamic `Namespace`; the public behavior is represented by typed
`Arguments`/`ParseResult` values and source-shaped usage/error text. This is a
representation adaptation only; the CLI contract remains explicit.
