# `util.pprint_bytes` bounded implementation

Status: implemented bounded helper for JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. The source is
`jax/_src/util.py:808-814`.

## Source behavior preserved

The Rust function accepts Python's `bool`/integer family as arbitrary-
precision `BigInt` values, plus `f64`, through `PprintBytesInput`, then follows
the source sequence exactly. `bool` is an `int` subtype in the source, so
`False` renders `0.00B` and `True` renders `1.00B`:

1. `num_bytes <= 0` returns `0.00B`.
2. Otherwise it computes `floor(math.log(num_bytes, 1000))`, caps only the
   upper exponent at four, divides by `1000 ** exponent`, and indexes
   `("", "K", "M", "G", "T")`.
3. The scaled value is formatted with two fixed decimal places and the prefix
   plus `B`.

Negative exponents therefore retain Python tuple negative-index behavior. A
too-small positive float returns `IndexError: tuple index out of range`; the
implementation does not replace this with a threshold table.

For finite integers, logarithm calculation first follows CPython's direct
integer-to-double path. Only values that overflow that conversion use the
rounded binary mantissa/exponent `_PyLong_Frexp` fallback, with separate
`log(mantissa) + exponent * log(2)` operations. Integer true division rounds
the exact `BigInt / 1000**exponent` rational once to binary64 (including the
finite-maximum/overflow boundary), rather than converting a quotient and
remainder separately. It retains the CPython overflow diagnostic `integer
division result too large for a float` when the exact result rounds outside
finite IEEE double. NaN and positive infinity preserve the source floor
conversion classes/messages.

The source computes the scaled value before indexing the prefix tuple. Thus a
subnormal positive float whose `1000**exponent` denominator underflows raises
`ZeroDivisionError: float division by zero` before tuple lookup; a finite
nonzero denominator with an out-of-range negative tuple index still raises
`IndexError: tuple index out of range`.

The CPython source path is documented in `Modules/mathmodule.c` at
`loghelper_int`: positive `int` values use `_PyLong_Frexp` when direct double
conversion overflows, then compute the logarithm from the mantissa/exponent.
The Python math documentation specifies `math.log(x, base)` as
`log(x) / log(base)` and its ValueError/OverflowError behavior. The true
division overflow wording is retained from CPython's `longobject.c`.

## Rust API forms and errors

`pprint_bytes(value)` and
`jax::macros::_src::util::pprint_bytes!(value)` share one implementation;
the macro forwards the expression once. Errors reuse the shared
`SourceError`/`SourceErrorClass` family (including the narrowly added
`OverflowError` and `ZeroDivisionError` classes) and preserve exact source
messages. No source provider, native backend, Python runtime, or dependency
was added.

## Verification

`tests/util_pprint_bytes_test.rs` covers integer prefixes and rounding,
boolean inputs and direct/bang boolean forwarding, negative exponent indexing,
scaling-before-prefix error order, signed zero,
NaN/infinity, exact rational half-ulp rounding, finite-maximum overflow
threshold, huge integer logarithm followed by true-division overflow, and
direct/bang expression evaluation once. The helper remains limited to
`pprint_bytes`; the MLIR callers and larger utility subtree remain active.
