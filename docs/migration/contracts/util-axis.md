# `util.py` axis and name helpers: source contract

Status: implementation-ready handoff for the JAX 0.12.1 utility slice. This
document covers `wrap_name`, `canonicalize_axis`, and
`canonicalize_axis_tuple` only. It does not translate `moveaxis` or any array
consumer, and it does not deactivate source-graph nodes.

## Evidence and scope

The pinned source is JAX commit
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`:

* `jax/jax/_src/util.py:433-434` — `wrap_name`.
* `jax/jax/_src/util.py:455-462` — `canonicalize_axis`.
* `jax/jax/_src/util.py:464-473` — `canonicalize_axis_tuple`.
* `jax/jax/_src/util.py:475-487` — `moveaxis` (consumer remains active).

The local upstream GitNexus index is repository `jax`, rooted at `/jax/`,
retains source content, and records the pinned commit. It reports 1,816 files,
65,337 nodes, and 170,934 edges; FTS is unavailable, so source and structural
queries were cross-checked with `rg`. The local canonical depgraph reference is
`jax-v0-12-1-full-reference-20261211` (source `D:/work/projects/rust-jax`,
285,534 nodes, 355,147 edges, all active). No Rust graph or depgraph status was
changed for this contract.

## Exact source behavior

### `wrap_name`

```python
def wrap_name(transform_name: str, name: str) -> str:
  return f"{transform_name}({name})"
```

It performs exactly one ordered interpolation and returns the concatenation
`transform_name + "(" + name + ")"`. There is no validation, escaping,
tracing, or default. Unicode and empty strings are ordinary string contents.

Direct graph callers are `lower_sharding_computation`
(`jax/_src/interpreters/pxla.py:955`), `_pjit_lower_jaxpr_to_fun`
(`jax/_src/pjit.py:1357`), and the three `roofline.py` call sites in
`_roofline_interpreter` (the source has calls at lines 152, 199, and 209).

### `canonicalize_axis`

```python
def canonicalize_axis(axis: SupportsIndex, num_dims: int) -> int:
  axis = operator.index(axis)
  if not -num_dims <= axis < num_dims:
    raise ValueError(f"axis {axis} is out of bounds for array of dimension {num_dims}")
  if axis < 0:
    axis = axis + num_dims
  return axis
```

The protocol conversion is the first operation and is not optional:

* Every `SupportsIndex` value, including `bool`, is converted by
  `operator.index`; `True` and `False` therefore become integer `1` and `0`.
* A value that lacks `__index__`, a custom `__index__` that raises, an invalid
  `__index__` return, or a tracer whose `__index__` requires concretization
  propagates that original failure. It must not be replaced with a display,
  cast, `as usize`, or an infallible integer conversion.
* JAX tracers use `Tracer.__index__`; non-concrete traced integer conversion
  raises `TracerIntegerConversionError` (and other protocol/provider failures
  remain their own source class/message). The axis helper does not catch or
  normalize this failure.
* The converted value is arbitrary-precision Python `int` until after the
  bounds comparison. The accepted half-open interval is
  `[-num_dims, num_dims)`. A negative axis is translated once by adding
  `num_dims`; a non-negative valid axis is returned unchanged.
* Out-of-range is a `ValueError` with exactly
  `axis {axis} is out of bounds for array of dimension {num_dims}`. The axis
  interpolation is the post-`operator.index` integer (`True` is rendered as
  `1`), while the dimension interpolation follows the original `num_dims`
  value's string conversion (`True` is rendered as `True`).
* `num_dims` is not separately canonicalized by this helper. Its Python
  comparison/arithmetic/range behavior must not be approximated by converting
  a negative or huge value to `usize` first. In particular, negative ranks make
  the interval empty; callers must preserve the resulting out-of-bounds
  behavior.

### `canonicalize_axis_tuple`

```python
def canonicalize_axis_tuple(
    axis: int | Sequence[int] | None,
    ndim: int,
    allow_duplicate: bool = False,
) -> tuple[int, ...]:
  if axis is None:
    return tuple(range(ndim))
  if isinstance(axis, Sequence):
    axis = tuple(canonicalize_axis(i, ndim) for i in axis)
    if not allow_duplicate and len(set(axis)) != len(axis):
      raise ValueError(f"repeated axis: {axis}")
    return axis
  else:
    return (canonicalize_axis(axis, ndim),)
```

The branch distinction is semantic and must be explicit in Rust:

* `None` returns `tuple(range(ndim))`. A negative `ndim` consequently produces
  an empty tuple under Python `range` rules. An excessively large positive
  `ndim` must retain the source range/tuple failure (typically the
  `OverflowError` raised while obtaining a size/allocation hint), not wrap,
  truncate, or attempt an unchecked `usize` allocation.
* A `Sequence` is iterated in source order. Each element is converted and
  canonicalized before duplicate detection. The first conversion or range
  failure stops the operation and propagates unchanged. Duplicate detection is
  therefore **after ordered canonicalization**: `(-1, ndim-1)` is a repeated
  canonical axis, while the diagnostic is based on the canonical tuple.
* With `allow_duplicate=False` (the default), duplicates raise `ValueError`
  with exactly `repeated axis: {axis}` where `{axis}` is the tuple repr after
  canonicalization, e.g. `(1, 1)`. `allow_duplicate=True` returns duplicates in
  their original order.
* A non-`Sequence` scalar takes the scalar branch and returns a one-element
  tuple. An object merely being iterable is not enough to select the sequence
  branch; conversely, a sequence whose iteration raises must preserve that
  iteration failure. Do not replace this with a generic `IntoIterator` bound.
* Empty sequences return `()`. `None` and an empty sequence are distinct source
  inputs but have the same result only when `ndim <= 0`.

The source does not check source/destination lengths or duplicate axes in this
helper; those checks belong to `moveaxis` and its array consumers. Keep
`moveaxis` and native `Array` ownership out of this slice.

## Rust representation and error boundary

### Recommended shared protocol

The current `src/_src/util.rs::PyIndex` is deliberately infallible:

```rust
pub trait PyIndex {
    fn to_bigint(&self) -> BigInt;
}
```

It is correct for the already-translated sequence helpers, but it cannot model
`operator.index` failures or tracers. Do not use it as the axis bound and do
not add a fallible callback to it: doing so would silently change the contract
of the existing sequence helpers.

The existing `core::ShapeDimensionInput::source_index` is fallible and already
preserves `BigInt`, `bool`, owner-backed values, and tracer/provider error
classes through `ShapeIndexError`/`SourceError`. It is useful evidence but is
not an appropriate direct bound for axes: it also requires symbolic-dimension,
shape-value, tracer-state, and origin methods that have no meaning for a
general `SupportsIndex` object.

Add one small shared core protocol (name to be finalized by the coordinator),
for example:

```rust
pub trait IndexProtocol {
    fn source_index(&self) -> Result<BigInt, SourceError>;
}
```

Then provide a blanket adapter from `ShapeDimensionInput` which maps its
`ShapeIndexError::{TypeError,NonTypeError}` payload to the contained
`SourceError`. Existing integer, `bool`, `BigInt`, and owner-backed shape
implementations consequently work without duplicate implementations, while a
future tracer/custom indexer can implement the minimal protocol directly.
Keep `source_repr` out of the conversion protocol: axis range and duplicate
diagnostics use the canonical `BigInt`, while a protocol failure already owns
its source message. If a custom adapter needs source display for a higher-level
diagnostic, expose it separately.

This is preferable to binding util directly to `ShapeDimensionInput`, and it
is smaller and safer than creating a new generic value/VM or dtype taxonomy.
The protocol error must remain a `SourceError` (including its class, message,
and optional cause); do not collapse it into the current `UtilErrorClass` or a
plain `String`.

### Axis helper API shape

Use one shared fallible implementation for function and bang-macro forms. A
source-shaped Rust core can be represented as:

```rust
pub fn canonicalize_axis<I: IndexProtocol + ?Sized>(
    axis: &I,
    num_dims: &BigInt,
) -> Result<BigInt, AxisError>;

pub enum AxisInput<'a> {
    None,
    Scalar(&'a dyn IndexProtocol),
    Sequence(&'a dyn FallibleAxisSequence),
}

pub fn canonicalize_axis_tuple(
    axis: AxisInput<'_>,
    ndim: &BigInt,
    allow_duplicate: bool,
) -> Result<Vec<BigInt>, AxisError>;
```

The exact public lifetime/container choice is open, but the implementation
must retain these invariants:

* `AxisInput` explicitly distinguishes `None`, scalar, and sequence. A
  fallible sequence adapter must expose ordered iteration and propagate an
  iterator/provider error; a plain `IntoIterator` adapter is insufficient for
  source parity.
* Convert each axis through `IndexProtocol` to `BigInt` before any bounds
  comparison or duplicate check. Primitive adapters include all signed and
  unsigned Rust integers, `bool`, `BigInt`, references, and the existing
  owner/tracer adapters. Huge positive and negative values remain intact.
* Keep `ndim`/`num_dims` arbitrary precision at this boundary (or prove a
  source-equivalent checked conversion at every caller). Negative values must
  retain Python's empty/invalid range behavior; no `usize` cast may occur
  before validation.
* Return an axis-specific error that has a `Source(SourceError)` variant plus
  source `ValueError`/range-overflow variants. Out-of-bounds and repeated-axis
  diagnostics must preserve the exact source text above. A protocol `TypeError`,
  `TracerIntegerConversionError`, or custom cause must remain distinguishable
  from those `ValueError`s.
* `None` tuple construction must be checked/fallible. Do not preallocate from a
  narrowed rank or turn a huge rank into an unbounded loop. A negative rank
  returns an empty vector; an unrepresentable positive range returns the source
  overflow/allocation failure.

For source-like defaults, the Rust function should use
`allow_duplicate: bool` with default behavior `false` in wrappers. Rust does
not have Python keyword defaults, so document the ordinary function call with
the explicit bool and provide a convenience wrapper only if it delegates to
the same core (never a second implementation).

### Function/bang wiring

The function path is `jax::_src::util::{wrap_name, canonicalize_axis,
canonicalize_axis_tuple}`. Add one-call hygienic forwards at
`jax::macros::_src::util::{...}!` and re-export them from
`src/macros/_src/util.rs`, matching the existing sequence-helper pattern.
Each macro argument must be evaluated once and in source order, and every
validation/error path must stay in the function core. These helpers are not
decorators, so no attribute macro is implied.

## Caller and test frontier

GitNexus reports 81 direct `canonicalize_axis` call edges (all confidence
`0.85`), spanning these source areas: `image/scale.py`,
`interpreters/batching.py`, `lax/_reduction_order.py`, `lax/control_flow/loops.py`,
`lax/lax.py`, `lax/parallel.py`, `nn/functions.py`,
`numpy/array_creation.py`, `numpy/indexing.py`, `numpy/lax_numpy.py`,
`numpy/linalg.py`, `numpy/reductions.py`, `numpy/setops.py`,
`numpy/sorting.py`, `numpy/tensor_contractions.py`, `numpy/ufunc_api.py`,
`pallas/mosaic/primitives.py`, `random/core.py`, `scipy/fft.py`,
`scipy/signal.py`, `scipy/stats/_core.py`, `experimental/sparse/bcoo.py`, and
the two source helpers `canonicalize_axis_tuple` and `moveaxis`.

The eight direct `canonicalize_axis_tuple` callers are:
`numpy/lax_numpy.py:trim_zeros`, `numpy/reductions.py:_average`,
`numpy/reductions.py:_quantile`, `numpy/reductions.py:median`,
`numpy/util.py:size`, `pallas/mosaic_gpu/primitives.py:_reduce`, and
`scipy/fft.py:dctn`/`idctn`.

Source tests exercise the contract indirectly through array/lax callers rather
than a standalone `util_test.py` axis test. Relevant cases include:

* `jax/tests/lax_test.py:2043-2048` — out-of-range positive/negative axes,
  duplicate dimensions, and `None` as a non-indexable axis (`TypeError`).
* `jax/tests/batching_test.py:1101-1110` — negative rank/out-of-bounds vmap
  axis diagnostics.
* `jax/tests/lax_numpy_test.py:3778-3800` — duplicate axes after
  canonicalization (`[3, -1]`), and `:5167-5179` — moveaxis scalar/sequence,
  negative axes, identity behavior, and repeated-axis failure.
* `jax/tests/lax_numpy_test.py:7019-7030` — duplicate axis tuple behavior for
  `size`.
* `jax/tests/api_test.py:5762-5766` and related conversion checks — traced
  integer conversion must remain `TracerIntegerConversionError`, not a range
  `ValueError`.

These tests do not establish coverage of arbitrary custom `__index__`, huge
`BigInt`, negative/huge `ndim` in the Rust port, or fallible sequence iteration;
those cases are explicit implementation and focused-test requirements.

## Required follow-up changes (outside this read-only contract)

1. Add the minimal fallible `IndexProtocol`/adapter in the shared core layer,
   preserving `SourceError` classes and causes; leave `PyIndex` unchanged for
   sequence helpers.
2. Implement the axis functions and checked error mapping in
   `src/_src/util.rs`, with function-like forwards and re-exports in
   `src/macros/_src/util.rs`.
3. Add focused Rust checks for bool, signed/unsigned and arbitrarily large
   `BigInt`, negative and huge `ndim`, scalar/sequence/`None`, ordered
   canonicalization, post-canonicalization duplicates, custom protocol errors,
   tracer errors, exact diagnostics, and function/bang evaluation-once parity.
4. Update each translated caller deliberately. Array/moveaxis consumers,
   native array ownership, and platform choices remain active and are not
   implied by this utility contract.

