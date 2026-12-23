# Bounded `mesh_utils._get_prime_factors` implementation

This slice ports only `jax/jax/_src/mesh_utils.py:483-495` from pinned JAX
0.12.1 (`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`). The rest of
`mesh_utils.py`, including host-array and assignment logic, remains active and
is not represented by this implementation.

## Behavior and Rust adaptation

`_get_prime_factors` accepts a positive arbitrary-precision `BigInt`, the Rust
typed-integer adaptation of source `x: int`. It raises `SourceError` with
`AssertionError` class and an empty message for zero and negative inputs. For
positive inputs it preserves the source trial-division loop, ascending trial
divisors, sorted output, repeated factors, and the `1 -> []` boundary. No
narrowing, overflow-prone conversion, or algorithm optimization is added.

The public function and `_get_prime_factors!` macro are one-expression
forwards to the same implementation, using `$crate` hygiene. The macro test
also verifies one evaluation of its input expression.

## Verification scope

`tests/mesh_utils_test.rs` covers one, small primes, sorted composite
multiplicities, zero/negative/huge-negative assertion failures, a 300-bit
power of two without narrowing, and function/macro parity. The decorator map
was inspected; this helper has no decorator, so no attribute macro is claimed.

Root-owned module wiring in `src/_src/mod.rs` and `src/macros/_src.rs` is
intentionally unmodified by this slice. No NumPy behavior, native mesh
algorithm, or whole-file completion is claimed.

## Source graph and callers

The pinned source graph was inspected read-only at the exact root
`function:jax/jax/_src/mesh_utils.py#_get_prime_factors`; it is active and has
five owned parameter/loop-variable descendants. Direct source callers are the
two trial-factor loops in
`_enumerate_feasible_logical_axis_assignments` at lines 523 and 540, with the
upstream test coverage at `tests/mesh_utils_test.py:793-805`. The surrounding
mesh assignment and host-array callers remain active and are not translated
or deactivated by this bounded helper.
