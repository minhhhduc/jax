# `util.pprint_bytes` bounded implementation

Status: implemented bounded helper for JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. The source is
`jax/_src/util.py:808-814`.

## Source behavior preserved

The Rust function accepts arbitrary-precision `BigInt` integers and `f64`
values through `PprintBytesInput`, then follows the source sequence exactly:

1. `num_bytes <= 0` returns `0.00B`.
2. Otherwise it computes `floor(math.log(num_bytes, 1000))`, caps only the
   upper exponent at four, divides by `1000 ** exponent`, and indexes
   `("", "K", "M", "G", "T")`.
3. The scaled value is formatted with two fixed decimal places and the prefix
   plus `B`.

Negative exponents therefore retain Python tuple negative-index behavior. A
too-small positive float returns `IndexError: tuple index out of range`; the
implementation does not replace this with a threshold table.

For integers, logarithm calculation uses a rounded binary mantissa and
exponent equivalent to CPython's `_PyLong_Frexp` path, allowing arbitrarily
large positive integers to reach the source logarithm stage. Integer true
division retains the separate CPython overflow diagnostic
`integer division result too large for a float` when the quotient cannot fit
in an IEEE double. NaN and positive infinity preserve the source floor
conversion classes/messages.

The CPython source path is documented in `Modules/mathmodule.c` at
`loghelper_int`: positive `int` values use `_PyLong_Frexp` when direct double
conversion overflows, then compute the logarithm from the mantissa/exponent.
The Python math documentation specifies `math.log(x, base)` as
`log(x) / log(base)` and its ValueError/OverflowError behavior. The true
division overflow wording is retained from CPython's `longobject.c`.

## Rust API forms and errors

`pprint_bytes(value)` and
`jax::macros::_src::util::pprint_bytes!(value)` share one implementation;
the macro forwards the expression once. `PprintBytesError` exposes source
class (`IndexError`, `ValueError`, or `OverflowError`) and exact message.
No source provider, native backend, Python runtime, or dependency was added.

## Verification

`tests/util_pprint_bytes_test.rs` covers integer prefixes and rounding,
negative exponent indexing, too-small exponents, signed zero, NaN/infinity,
huge integer logarithm followed by true-division overflow, and direct/bang
expression evaluation once. The helper remains limited to `pprint_bytes`; the
MLIR callers and larger utility subtree remain active.
