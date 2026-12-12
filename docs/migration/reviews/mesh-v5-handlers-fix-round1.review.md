# Mesh-utils TPU v5 handler fix re-review

Candidate: `0574605014d89dc4edf966adf9a25d27a508fba6` in the assigned
`mesh-v5-handlers` worktree. Source authority is JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`, especially
`jax/_src/mesh_utils.py:116-192`, plus the host-array contract and the prior
review at `mesh-v5-handlers.review.md`.

## Prior findings

The prior P1 is resolved. `sorted_metadata_devices` now:

1. performs the lazy first coordinate pass for the lexicographic `max`;
2. validates and destructures only the winning tuple;
3. captures the device handles before the second-pass key reads;
4. reads each second-pass coordinate once, substitutes the source `(0, 0, 0)`
   default, reverses it once, and caches the key; and
5. stably sorts `(cached_key, captured_device)` pairs, passing those captured
   handles to conversion rather than resolving live indices later.

This matches Python's `sorted(devices, key=...)`: the sorted list owns the
materialized objects even if a key getter or a later `len`/shape probe mutates
the original provider. The `Arc<IdentityDevice>` regression genuinely checks
pointer identity after both key-time and later-length mutations.

The prior P2 identity/order evidence is also addressed for the bounded path.
The shared event log proves first-pass coordinates complete before capture,
capture precedes second-pass keys, all second-pass coordinates are consumed,
and conversion occurs only after the branch's required length probe. The
`DeviceGrid` regressions cover stable view reshaping without device cloning,
gather identity retention, reentrant Clone callbacks after storage borrows are
released, and view-versus-copy behavior.

## Source/implementation verification

`src/_src/mesh_utils.rs:255-300` preserves the source's tuple lexicographic
maximum, not componentwise maxima. BigInt coordinates remain BigInt through
comparison and only the winning tuple is unpacked; malformed non-winning keys
remain sortable, while malformed winners retain the source-shaped unpack
error. Missing coordinates use the source default. Stable equal-key ordering
is retained by the stable slice sort.

The handler branches at `:707-793` preserve the pinned order:

- v5e 2x2x1 checks bounds, then length 4, converts, gathers, and reshapes;
- v5e eight-device topology checks length before selecting iota versus ring,
  then converts, gathers, and reshapes;
- v5e 4x4x1 checks length, then evaluates `max(mesh_shape)`, then performs the
  second length probe before conversion and the 4x4 gather;
- v5p 2x2x2 checks bounds and length before conversion, gather, and reshape;
- unsupported branches return `None` without conversion.

`DeviceGrid` remains the approved thin `ndarray` wrapper. Reshape/transpose
views share storage, advanced gathers copy slots while retaining identity
handles, and storage borrows are released before arbitrary Clone/drop/provider
callbacks in the exercised paths. No native device dispatch, public mesh
construction, hybrid mesh, 7x topology, assignment search, or experimental
alias is claimed by this slice.

The four v5 function-like macro forwards use one `$crate` call to the shared
function implementation. The focused test invokes direct, crate-root, and
source-facade forms and checks one evaluation of the input expressions. No
Python runtime or NumPy oracle is used.

## Remaining bounded evidence gaps (P2, non-production)

No implementation defect was found in the reviewed candidate. Two narrow test
coverage improvements remain advisable before treating the test evidence as
complete:

1. `v5e_four_by_four_preserves_repeated_len_and_mesh_max_order` proves the
   successful `max(mesh_shape)` event order, but `LoggedShape` cannot fail.
   Add a shared-log shape provider that fails during `max` and assert that the
   final length/conversion does not occur. This would directly lock the
   source failure phase rather than relying only on the implementation order.
2. The macro test proves direct/root/source-facade parity across v5p and v5e,
   but the direct v5e function call is not itself wrapped in a counted input
   expression. Add the symmetric direct v5e evaluation-once assertion if the
   project requires every form/helper pair to have independent evidence.

These are evidence gaps only: the shared core and both macro forwards are
single-call implementations, and the existing successful tests exercise their
results. They do not block the bounded source behavior verified above.

## Checks and boundaries

Passed on the frozen candidate:

- `cargo test --test mesh_v5_test --test mesh_device_grid_test
  --test mesh_ring_test --test mesh_utils_test`: 31 tests passed (9 + 9 + 7
  + 6);
- matching focused `cargo clippy ... -- -D warnings`;
- `cargo fmt --all -- --check`;
- clean worktree at the reviewed SHA.

The review is limited to the v5e/v5p handler slice and its DeviceGrid/provider
seams. Cached native public dispatch, native descriptors, physical TPU mesh,
7x handlers, torus assignment/splitting, hybrid composition, and public
experimental wiring remain active frontiers. No graph/index refresh or
mutation was performed; no production files, Cargo files, commits, or pushes
were made by this review.

## Coordinator evidence-gap resolution

Test-only commit `78b6e0147970e8cabc617bd41d1f84848d78f797` resolves both
narrow P2 gaps above. The failing shape provider stops the shared log after
two branch length probes, without the final length or conversion; direct v5e
inputs now have independent evaluation counters alongside root/facade macro
forms. The coordinator inspected this delta; it changes no production logic.
The author reports 10 v5 plus 22 prior mesh tests, strict Clippy and format
checks passing. Combined primary verification remains required before graph
closure. No actionable production or bounded evidence finding remains.

