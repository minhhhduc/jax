# Bounded mesh assignment helper completion gate

Source checkpoint: `eb13c6efc52861e00460042cda87959568dbfd1f`.
Upstream: JAX 0.12.1, `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.

## Exact scope

Only `_prefer_first_logical_axis_assignment` and `_generate_logical_mesh`
from `jax/jax/_src/mesh_utils.py` are selected. Each owns 12 graph nodes; the
union contains 24 nodes and six crossing edges. Frozen prior state contains
327 deactive nodes. The endpoint rule predicts 351 deactive nodes and 331
deactive edges after these two scoped updates.

The reviewed Rust boundary uses the source's internal int64 candidates and
assignment matrix, ndarray operations and identity-bearing DeviceGrid handles.
Canonical physical ndarray shape tuples map to Rust shape slices. This is a
typed language adaptation, not a general Python/NumPy object or coercion API.
The remaining dynamic provider/coercion frontier is not claimed by this gate.

## Semantic verification

The original six-test review missed eager logical shape evaluation before
physical broadcast. Root recorded that P2 finding; the corrected implementation
defers logical getter/conversion until the physical broadcast succeeds. A
counted failing provider proves zero logical probes on physical failure and
one probe after that gate.

Further correction preserves NumPy's exact integer-scalar comparison with a
Python integer, including shapes above signed int64 range, without inventing
OverflowError. The official NumPy 2.0 `scalarmath.c.src:1818-1835` compares a
Python integer obtained from the scalar, rather than narrowing the other
integer. Compact broadcast and canonical tuple/index diagnostics were audited.

The three preference criteria, literal `assigned > 1` predicate, wrapping int64
products, empty identities, lexical tie, ndarray broadcasting/flattening,
reshape-before-unpack/sort/transpose, final reshape, identity/view behavior and
root/source macro forwarding have independent focused coverage.

Reviews: `mesh-assignment-helpers.review.md`,
`mesh-assignment-helpers-root-findings.review.md` and
`mesh-assignment-helpers-fix-round1.review.md`. The last review passed eleven
focused tests, strict Clippy, formatting and diff checks without source edits.

The authoritative combined run passes 596 tests across 66 summaries, strict
workspace Clippy and formatting, with 149 unchanged source hashes. The isolated
Rust index contains all 133 Rust files, 456 indexed files and 8,893 nodes;
scoped MCP checks report zero cycles/excluded paths and 33 exact contexts.
GenericEffect incoming calls remain a lower bound across nine Effect
implementations. Both helper contexts and the pinned upstream contexts resolve
through the project-local MCP helpers.

Receipts:
`.gitnexus/rust-jax/leader-workspace-source-fidelity-integrated-summary-20261213.json`
and `.gitnexus/rust-jax/leader-source-fidelity-integrated-gates-verified-20261213.json`.

## State verification and limits

Controller: `.degraph/mesh-assignment-completion-20261213.mjs`. Its before
artifact freezes owned/prior IDs, crossing edges, source and index evidence.
The self-test rejects wrong node, edge and immutable-reference state. Closure
requires two successful scoped MCP mutations followed by verification of every
persisted node/edge and unchanged source/index/reference evidence; this document
does not itself update graph state.

The enumerator, split/unsplit torus, public/hybrid dispatch, general providers,
SourceMap and real native backend remain active. The separately identified
warning-handler mutex issue is outside these two functions and remains active
pending its reviewed fix. Neither helper calls that warning path. No native
algorithm, Python runtime, Python oracle or real backend is part of this gate.
The full-port completion requirement remains unchanged.
