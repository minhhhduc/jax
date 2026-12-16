# Fix re-review: unsplit ND torus assignment, round 2

Candidate reviewed: `9199661a2ed76dfa8e93cbf785e07b687edbd619`
(`work/mesh-torus-unsplit`), clean at review time. The pinned comparison is
JAX 0.12.1 at `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`,
`jax/jax/_src/mesh_utils.py:252-403`, and the direct/split/v7 cases in
`jax/tests/mesh_utils_test.py:340-522` and `:672-756`.

## Findings

### P1: `DeviceGrid::len` still overflows before a later zero dimension

`src/_src/mesh_utils.rs:604-615` returns zero only when the loop reaches a
zero dimension. For an empty view with shape `[2^32, 2^32, 0]`, it evaluates
the first two products and then panics at `expect("validated grid shape
product")` before seeing the trailing zero. This is reachable after the
candidate's intended zero-aware layout path: a valid empty strided grid with
shape `[0, 2^32, 2^32]` can be transposed with `[2, 1, 0]` to
`[2^32, 2^32, 0]`; `is_empty()` is true and `validate_layout` accepts the
virtual zero-size layout, but `len()` panics. `first_handle()` then calls
`len()` while constructing the source-shaped empty index error, so the
rank-four empty metadata path can panic instead of returning
`IndexError("index 0 is out of bounds for axis 0 with size 0")`.

Fix by testing whether any dimension is zero before multiplying (or by making
the checked product itself short-circuit on zero), and add both zero-position
regressions through `len`, `is_empty`, transpose, and `first_handle`.

The new layout loop at `:625-649` otherwise correctly stops virtual element
count multiplication after a zero and returns before stride-span arithmetic.
The NumPy constructor source likewise treats zero-size allocation separately;
this finding is specifically the Rust public length/error path for an
already-valid empty view, not a request to silently accept every overflowing
constructor shape.

### P2: Float-versus-Python-`int` comparison is still an unchecked f64 cast

The new `physical_population_equals_bigint` at
`src/_src/mesh_utils.rs:1039-1054` parses the arbitrary-precision logical
integer as `f64` and compares the rounded values. NumPy's promotion contract
requires Python-integer comparisons to preserve the comparison result rather
than cast in a way that loses precision:
<https://numpy.org/doc/2.3/reference/arrays.promotion.html#notable-behavior-with-numpy-or-python-integer-scalars>.
The NumPy 2.0 scalar source also has a dedicated exact Python-integer branch
for integer scalar types at
<https://github.com/numpy/numpy/blob/v2.0.0/numpy/_core/src/umath/scalarmath.c.src#L1818-L1836>,
while floating scalar comparison follows a separate conversion path. A plain
Rust `f64` parse is therefore not source evidence for the arbitrary-precision
comparison. It can conflate distinct values at binary64 spacing boundaries
(for example a rounded `2^53` value and the Python integer `2^53 + 1`).

For ordinary unsplit physical candidates the classifier currently selects
signed or unsigned fixed-width arithmetic because physical dimensions are
nonnegative `usize`; the Float arm is therefore not reached by the common
candidate path. The helper is shared with split/population checks and accepts
mixed signed/unsigned logical values, so this remains an active correctness
gap rather than a whole-function rejection. Either implement an exact
binary64-vs-`BigInt` comparison matching the source path, or document and test
an invariant proving that the Float arm is unreachable at every call site.

## Verified corrections and regression surface

The `2896e58` metadata correction now suppresses only
`SourceErrorClass::AttributeError`, matching `getattr(..., None)` even when a
property getter raises that class; other provider errors propagate. The
callback runs after the short storage borrow and the cloned current first
handle remains identity-bearing. The initial shape traversal, metadata phase,
second live shape traversal, reversed combination search, output-rank query,
final reshape/delegation, exact rank/axis error, fixed-width product selection,
view identity, and macro forwarding were regression-checked. No additional
finding was found in those paths.

## Verification and limits

From the candidate worktree:

- `cargo test --test mesh_torus_unsplit_test --test mesh_torus_splitting_test --test mesh_assignment_test --test mesh_ring_test -- --nocapture`: 13 + 8 + 11 + 10 passed.
- `cargo test --test mesh_device_grid_test -- --nocapture`: 16 passed.
- Matching focused Clippy with `-D warnings`: passed.
- `cargo fmt --all -- --check` and `git diff --check`: passed.

The pinned JAX/NumPy source and project-local upstream evidence were inspected
read-only; no Python oracle or graph/index mutation was used. The candidate
Rust GitNexus index is stale, so no current Rust graph claim is made. Public
dispatch, hybrid callers, provider/native boundaries, and 32-bit behavior
remain active; this review does not close the whole mesh function.
