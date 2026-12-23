# DeviceGrid and initial TPU ring-handler review

Review target: frozen candidate `72e64ec51418cb597b6ffc77a58b0a3afad08765`.
The source authority is JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`, especially
`jax/_src/mesh_utils.py:81-113` and the approved host-array contract in
`docs/migration/contracts/mesh-utils-host-arrays.md`. No Rust source, test,
Cargo, graph, or index file was changed by this review.

## Findings

### P1 — empty non-eight mesh shape reports the wrong source class

At `src/_src/mesh_utils.rs:446-448`, the v2/v3 handler converts an empty shape
to `SourceErrorClass::ValueError("tuple index out of range")`. The pinned
source executes `mesh_shape[-1]` at `jax/_src/mesh_utils.py:91`; an empty tuple
or sequence raises `IndexError`, with the source index diagnostic. The existing
`tests/mesh_ring_test.rs:61-65` therefore asserts the wrong class for this
source case. This is observable before device conversion and violates the
contract's source class/message preservation. Use the existing `IndexError`
representation (or add the project-equivalent class) and derive the exact
diagnostic from the source boundary.

### P1 — arbitrary device cloning occurs while the shared storage borrow is held

`DeviceGrid::to_vec` at `src/_src/mesh_utils.rs:340-346`, `reshape` at
`:353-355`, and `gather_axis` at `:415-417` call `.cloned()` while holding an
`Rc<RefCell<GridStorage<D>>>` borrow. `D: Clone` is unconstrained and can run
user-defined behavior; the contract explicitly forbids arbitrary Clone,
provider, formatting, or native callbacks under a borrow/lock. A reentrant
clone can panic on the `RefCell` borrow or observe an invalid operation order.
The `reshape` path also eagerly clones every element before it knows whether
ndarray can retain a view, so a successful view operation still performs an
unobservable source-incompatible clone pass. Copy the storage handle or
release the borrow before cloning, and keep the source view path lazy; gather
may clone only after the selected ndarray result is detached from the input
borrow.

### P2 — the wrapper does not represent negative strides or general strided views

`DeviceGrid` stores `strides: Vec<usize>` (`:28`) and converts ndarray strides
with `usize::try_from` (`:359-362`, `:389-391`). A negative/nonstandard source
view therefore returns `ValueError("negative grid stride")` instead of
preserving the view, and there is no provider/constructor that can carry a
negative stride into `DeviceGrid`. The approved contract requires view-aware
reshape/transpose/strides/indexing behavior and calls out negative and
nonstandard strides as a required check. Either retain ndarray's signed stride
representation through the wrapper or document this exact unsupported source
frontier and keep the related nodes active. Current tests cover only positive
C-order/transposed strides.

### P2 — indexing and layout are partly a second array engine

The wrapper correctly delegates reshape, transpose, and advanced selection to
ndarray, but `logical_offset` at `:295-315` and the `get`/`set` operations at
`:317-338` manually reimplement multidimensional indexing and bounds/overflow
rules. This creates a second layout contract beside ndarray's indexing, with
custom diagnostics and no evidence for arbitrary/non-contiguous/negative
views. Keep the compatibility layer thin by routing indexing through the
ndarray view where possible, or mark the manual accessor behavior as a typed
host-only adaptation rather than claiming general ndarray semantics.

## Verified behavior and bounded acceptance

- `DeviceGrid` uses ndarray for view construction, reshape, transpose, and
  advanced `select`; reshape/transpose clones share `Rc<RefCell>` storage and
  gathers allocate fresh storage while retaining cloned device handles.
- The v2/v3 eight-device branch performs length probe, conversion, ring gather,
  then reshape. The non-eight branch probes the final shape item before
  conversion, reshapes first, and gathers the last axis only when it is eight.
  The v4i/v8i helper returns `None` before conversion when length is not four.
- Provider call order, callback/macro single evaluation, ring permutations,
  shape results, gather copy isolation, and `Arc` device identity are covered
  by the five grid tests and seven ring tests. The six prime-factor tests also
  pass and remain independent of this review.
- The function-like macros each make one `$crate` call and use no Python,
  fake array runtime, unsafe code, or native backend substitution. Typed
  `DeviceInput`/`MeshShapeInput` aliases and `Result<SourceError>` propagation
  are bounded Rust adapters, not arbitrary Python object support.
- `Rc<RefCell>` intentionally makes this candidate single-threaded; no
  `Send`/`Sync` or leaked-borrow promise is made. Device metadata providers,
  public mesh dispatch, native PJRT devices, v5/v7 handlers, hybrid assembly,
  and full ndarray coercion remain outside this batch.

## Checks

- `cargo test --test mesh_device_grid_test --test mesh_ring_test --test mesh_utils_test`:
  5 + 7 + 6 passed.
- `cargo clippy --test mesh_device_grid_test --test mesh_ring_test --test mesh_utils_test -- -D warnings` passed.
- `cargo fmt --all -- --check` passed.
- No graph/index refresh or query was performed; the Rust index was stale and
  the repository's fresh-main recheck was in progress. No Python execution was
  used.

The ring-handler slice is bounded and substantially source-ordered, but the
empty-shape class mismatch and clone-under-borrow safety issue block an
unqualified completion claim. Negative-stride and manual-indexing behavior
remain active frontiers pending the design decision documented above.
