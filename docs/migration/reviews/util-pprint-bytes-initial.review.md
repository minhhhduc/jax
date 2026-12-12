# pprint_bytes initial candidate review

Candidate: `5226745dfe4684b40ccb279edafbc88a2f521d12`, compared with pinned
JAX 0.12.1 `util.py:808-814`. This source review found concrete cases missing
from the author's five passing focused tests. No candidate acceptance or graph
closure is authorized by those tests.

## P1: integer true division rounds twice

`bigint_true_divide` separately converts the integer quotient to a double and
adds a rounded fractional remainder. For
`n = ((2^53 + 1) * 10^12 + 5 * 10^11)`, the capped exponent is four. The exact
quotient is `9007199254740993.5`, whose nearest binary64 value is
`9007199254740994`. The split conversion instead yields `9007199254740992`.
The resulting byte strings differ by two whole TB units.

Use a single correctly rounded rational-to-binary64 conversion with exact
guard/sticky information and nearest-even ties. Cover values around half-ULP
boundaries and the finite/overflow rounding threshold; rejecting every exact
value above f64::MAX is also too early because some round back to f64::MAX.
This is an exact-arithmetic counterexample, independent of a Python oracle.

## P1: prefix bounds are checked before source division

The source computes `scaled_value` before evaluating the tuple prefix in the
f-string. The candidate checks the prefix index first. For the least positive
subnormal double, the exponent is -108 and `1000 ** -108` underflows to zero.
Python's float division raises `ZeroDivisionError("float division by zero")`
before prefix lookup; the candidate reports IndexError instead. Rust's IEEE
division would silently produce infinity unless this source exception is
explicitly preserved.

Evaluate division before prefix indexing and test both the zero-denominator
case and tiny values whose nonzero denominator permits the later IndexError.
Reuse SourceError and add only the missing standard overflow/division classes
to the shared source-error enum, rather than maintaining another duplicate
error family.

## Integer logarithm path

The candidate always decomposes integers and uses mul_add. CPython 3.12 first
converts an integer to double and takes its log; only conversion overflow uses
the frexp fallback, with separate multiply and add. Preserve that operation
path instead of substituting a differently rounded expression near prefix
boundaries. [Pinned CPython loghelper source](https://raw.githubusercontent.com/python/cpython/v3.12.0/Modules/mathmodule.c)
establishes the direct conversion and overflow-only fallback at lines
2073-2103. No Python runtime was used for this review.

The correction must retain BigInt scope, negative tuple-index behavior,
NaN/infinity errors, the shared function/macro implementation, and exact
class/message order. MLIR callers and the larger util subtree remain active.
