# Feasible logical-axis assignment enumerator

This slice ports the pinned JAX 0.12.1
`_enumerate_feasible_logical_axis_assignments` generator from
`mesh_utils.py:498-563`. It uses the approved `Array2<i64>` assignment
boundary, the existing arbitrary-precision prime-factor helper, and a private
finite CPython 3.12 set adapter for tuples of nonnegative physical-axis
indices. The split caller, preference helper, logical-mesh generator, and
remaining torus/public/native frontiers stay active.

## Lazy protocol and source order

Calling the Rust function only captures borrowed shape/matrix inputs and the
logical size. The returned iterator performs no factorization, dtype
conversion, row product, set construction, or candidate allocation until its
first `next()`. Initialization then follows source order: logical factorization,
int64 row products, physical-shape division, physical factor indexing, and
per-factor set construction. Initialization errors are yielded once and close
the iterator, matching generator failure behavior.

Each successful `next()` allocates a fresh `ndarray::Array1<i64>` of ones and
multiplies selected physical positions by the factor for each Cartesian-product
choice. The Cartesian product itself is represented by mixed-radix indices and
is not materialized. An empty per-factor set yields no candidates; a logical
size of one yields one all-ones vector.

## Fixed-width arithmetic boundary

The assignment matrix is explicitly `i64`, so row products use wrapping signed
int64 multiplication. Physical dimensions follow NumPy's dtype discovery
before division. Python-int array discovery is not equivalent to “Python int
means signed”: all-unsigned wide values can discover `uint64`, while mixed
signed/unsigned values can discover `float64`; with the int64 row-product used
here, the mixed/wide operation is therefore also `float64`. The typed Rust
boundary represents the wide nonnegative case with that float64 operation.
Its finite floor result is converted to the exact integer represented by the
float before prime factorization. Thus `2**63 + 1` rounds to `2**63` for this
operation, rather than raising or retaining an impossible low bit. Division
follows NumPy 2.0's signed integer floor-divide loop on the signed path: zero
divisor produces numeric zero, `i64::MIN / -1` produces `i64::MIN`, and
mixed-sign non-exact quotients round toward negative infinity. NumPy records
divide-by-zero/overflow floating status for those cases; this slice emits the
shared `RuntimeWarning` category once per vectorized floor-divide, in
divide-by-zero-then-overflow order (with a separate invalid status for float
`0/0`). The existing warning filter, capture
callback, default delivery, and promotion path are preserved; promotion is
returned as `SourceErrorClass::RuntimeWarning` with the original warning error
as its cause. NumPy's per-context `seterr` state is not invented here and
remains a separate compatibility frontier.

Zero or negative available dimensions are passed to the existing prime-factor
helper, preserving its blank `AssertionError`; no silent candidate is dropped.
For a wide physical value with a zero row product, NumPy's float divide yields
non-finite input and the pinned Python factor helper follows its scalar
trial-division path. `+inf` passes the helper assertion, and its first
remainder produces NumPy's `invalid value encountered in scalar remainder`
warning. The Rust adapter preserves that path and warning promotion; a
warning-as-error test proves the generator closes before the otherwise
unbounded default-warning loop continues. There is no artificial cap,
replacement assertion, or fabricated conversion error. NaN and non-positive
values retain the source assertion. NumPy's per-context `seterr` state and
32-bit scalar parity remain separate compatibility frontiers.

The finite float-to-`BigInt` shortcut is source-shaped rather than a dtype
narrowing shortcut: every binary64 integer above `2**53` is divisible by a
power of two, and the source trial loop removes those powers before an odd
factor can exceed `2**53`; the remaining odd factor is exactly representable.
The non-finite path cannot use that proof and retains the scalar operations.
The warning name follows NumPy 2.0's scalar template, which reports floating
status as `"scalar remainder"` (rather than the array ufunc's
`"floor_divide"` operation):
`https://raw.githubusercontent.com/numpy/numpy/v2.0.0/numpy/_core/src/umath/scalarmath.c.src`.
Shape-length mismatch uses the one-dimensional NumPy broadcast class/message
at this typed boundary. Dynamic Python coercion is outside this borrowed
`&[usize]`/`Array2<i64>` adaptation.

## CPython set compatibility

The source's `set(itertools.combinations(...))` is not insertion order and is
not sorted order. The private adapter implements only the finite tuple domain
needed here: CPython 3.12 64-bit tuple hashing, equality, linear-nine/perturb
probing, load-triggered resize, duplicate removal, and final table-slot
iteration. Factor keys remain insertion ordered, combinations remain
position-based (including repeated axis values), and the outer Cartesian
product preserves factor-key order. No generic Python VM, generic Rust hash
collection, external dependency, or source-wide set implementation is added.
Portable 32-bit CPython hash parity remains outside this Windows x86-64 slice.

## Verification

`tests/mesh_enumerator_test.rs` covers the three pinned source enumerations,
repeated-factor deduplication, exact output order/cardinality, lazy failure and
generator closure, fresh int64 outputs, warning delivery/promotion, and
root/facade macro evaluation-once behavior. The shared warning provider also
has a lock-release callback regression in `deprecations.rs`. The enumerator,
split caller, preference/generator helper roots, direct upstream tests, and
full torus/public/hybrid paths remain active.
