# Mesh prime-factor helper review

Status: accepted for the bounded slice at candidate
`72015fe55342baac74f6c868183d82836039a2f7`.

## Findings

No actionable findings.

The Rust implementation matches pinned JAX 0.12.1
`jax/jax/_src/mesh_utils.py:483-495`: it rejects nonpositive values with the
typed `AssertionError`/blank-message adaptation, returns `1 -> []`, uses the
same ascending trial-division loop, retains multiplicity and sorted order, and
keeps the arbitrary-precision `BigInt` boundary without narrowing. The direct
source callers at lines 523 and 540 remain outside this pure helper slice, as
does the rest of the mesh module's host-array/assignment behavior. No NumPy
adapter or native mesh implementation is introduced.

The six tests are meaningful rather than self-mirroring: they cover the empty
boundary, prime values, sorted repeated factors, zero/negative/300-bit
negative failures, a 300-bit power of two with all factors retained, and
function/macro parity. The macro has one `$crate` forwarding expression,
accepts an optional trailing comma, and the test checks one evaluation of its
input. The function and macro are wired through both source-shaped modules;
the two `pub mod mesh_utils` additions are the only root-owned wiring changes.

The canonical decorator map was inspected: this source helper is an ordinary
function, not a decorator, so no attribute macro is claimed.

## Source and graph evidence

The read-only local GitNexus helper reports the upstream `jax` repository at
`D:\\work\\projects\\rust-jax\\jax`, pinned to
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`, with full source retention. Its
Rust entry is indexed only through primary commit `14c24322b94c15829ff400e979fee49b52badd49`,
so the candidate commit is stale relative to that Rust index. Direct source
inspection therefore establishes the candidate's callers and behavior; no
candidate Rust graph claim is made. The connected MCP GitNexus endpoint was
not used because it exposed unrelated repositories rather than the project
store. No graph or index data was changed.

## Verification

With `C:\\tools\\msys64\\mingw64\\bin;C:\\tools\\msys64` prefixed to
`PATH`:

- `cargo fmt --all -- --check` passed;
- `cargo test --test mesh_utils_test` passed: 6 tests; and
- `cargo clippy --test mesh_utils_test -- -D warnings` passed.

No Python was executed. The whole `mesh_utils` module and its NumPy-dependent
callers remain active and are not represented as complete by this review.
