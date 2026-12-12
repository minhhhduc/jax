# DeviceGrid safety fix round-2 review

Review target: candidate `6a0cfb906a688986c62dc0b539022cf23079006b`, following
the prior safety review `115a756`. The pinned source is JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. This review added only this
document.

## Result

No remaining actionable safety findings in the claimed first host-grid/ring
batch. The two prior unsafe-view findings are resolved:

- The sole raw constructor is the read-only `ArrayView::from_shape_ptr` path.
  `validate_layout` now checks dimensions, nonzero shape product, signed span,
  absolute strides, storage length, and address/base bounds against ndarray's
  `isize` limits. Signed arithmetic uses checked multiplication, addition,
  subtraction, and span comparison. `positive_layout` repeats checked signed
  conversion before pointer construction. `Rc<D>` storage is aligned, and the
  raw view lifetime is tied to the borrowed slot slice.
- No mutable raw ndarray view remains. `set` resolves the target through a
  short-lived immutable ndarray view, rejects repeated slot addresses, then
  replaces the unique `Rc<D>` slot under a mutable storage borrow. The old slot
  is dropped only after that guard is released. This preserves the old device
  handle for other aliases and does not require mutating the device object or
  requiring `Rc<D>` uniqueness.

The overlap rejection is a documented Rust-only writable-view bound for the
test/provider `from_strided` helper. It does not affect the claimed source
handler paths, which use non-overlapping C-order, transpose, and gather views;
read-only ndarray views may still represent overlapping layouts. Rejecting an
overlap before `set` is required to avoid creating mutable aliases, rather than
silently changing the source ring-handler behavior.

## Prior findings and source behavior

- Empty non-eight v2/v3 shape access returns `IndexError("tuple index out of
  range")`, matching source `mesh_shape[-1]`; the new enum variant compiles
  through all callers.
- Device values are stored in identity-bearing `Rc<D>` slots. Slot references,
  not arbitrary `D::Clone`, are copied while storage is borrowed. View reshape
  performs no eager device clone; copy reshape and advanced gather clone device
  values only after dropping the storage guard. Reentrant clone and drop-order
  fixtures pass.
- Signed and nonstandard strides are represented, and ndarray performs view
  indexing, reshape, transpose, and advanced selection. `get`/`set` no longer
  use a custom multidimensional offset loop. Negative-view mutation aliases and
  copy isolation are tested.
- Raw views do not escape a storage borrow, storage vectors do not reallocate
  while a view exists, and no provider/Clone/Drop/format callback is invoked
  under the relevant storage guard. `Rc<RefCell>` intentionally provides no
  `Send`/`Sync` promise; Miri was unavailable on this Windows stable target,
  so the safety conclusion is based on the explicit invariant proof and tests.
- Ring branch order remains source-shaped: v2/v3 length-eight conversion,
  gather, reshape; non-eight final-axis probe before conversion, reshape then
  optional last-axis gather; v4i/v8i returns `None` before conversion unless
  length is four. Macros retain one `$crate` call and evaluate inputs once.

Public mesh dispatch, native PJRT devices, v5/v7 handlers, hybrid assembly,
and full NumPy coercion remain outside this bounded batch and active.

## Checks

- `cargo test --test mesh_device_grid_test --test mesh_ring_test --test mesh_utils_test`:
  9 + 7 + 6 passed.
- `cargo clippy --test mesh_device_grid_test --test mesh_ring_test --test mesh_utils_test -- -D warnings` passed.
- `cargo fmt --all -- --check` and `git diff --check` passed.
- No Python execution, source/test/Cargo changes, graph/index refresh, commit,
  or push was performed by this review.
