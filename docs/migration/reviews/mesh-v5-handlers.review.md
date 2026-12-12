# TPU v5 handler candidate review

Candidate: `47bdb43aa30d813b4730bb78bb991696f7880b40`, compared with pinned
JAX 0.12.1 `mesh_utils.py:116-192`. This is a coordinator source review;
focused runtime checks are recorded separately when observed.

## Findings

### P1: sorting retains indices rather than the materialized device objects

`sorted_metadata_indices` reads a second coordinate stream and retains only
indices. `as_device_grid_in_order(&order)` subsequently resolves those indices
against provider state. Python's `sorted(devices, key=...)` first materializes
the actual device references and then evaluates its keys; the resulting list
retains those references even if a coordinate getter or later length/shape
probe changes the original sequence.

For example, let a key getter replace an element of the original device
sequence. Python converts the already materialized sorted list containing the
original device; a live-index Rust provider converts the replacement instead.
The current trait does not pass any captured device handles to conversion,
and its two identical coordinate streams cannot directly express the second
pass's materialization-before-key-evaluation boundary. Iterator failures may
also be interleaved with key reads instead of preceding them as in sorted.

Retain identity-bearing device handles for the second pass, materialize them
before evaluating its coordinate keys, and pass the sorted captured handles
to conversion. Keep the first max pass lazy. Reuse the existing DeviceGrid
and narrow fallible providers; do not replace this with a new array engine or
a string/ID lookup. A provider may implement source conversion, but should
not need undocumented call-count state to recover which objects were sorted.

### P2: new tests do not prove captured identity or combined phase order

The current devices are `i32` values. They prove expected numeric order but
cannot detect replacing device objects with equal metadata or re-reading live
indices after mutation. Add Rc/Arc pointer-identity checks, equal-key stability,
and mutation during sort-key evaluation or a later length/shape probe.

`v5e_four_by_four_preserves_repeated_len_and_mesh_max_order` uses separate
logs for device and shape probes, then checks counts. This cannot prove the
required order `max(shape) -> final len(devices) -> conversion`. Use a shared
event log and failures that stop later probes. Exercise each new macro,
including the v5e function, root bang and source facade forms, with ordered
single evaluation.

## Verified by source inspection

The four ring constants, lexicographic maximum, winning-tuple unpack errors,
BigInt coordinate comparisons, missing-coordinate default, cached reversed
keys, stable sort, branch predicates, repeated length gates and ndarray
gather/reshape delegation match the intended typed source slice for immutable
providers. The first metadata pass stops before conversion on errors. The
broader mesh file, native descriptors, physical topology and public dispatch
remain active. No graph/index mutation or source acceptance is implied.

Coordinator checks passed on the frozen candidate: 8 v5 + 9 grid + 7 ring +
6 prime-factor tests; strict focused Clippy, workspace format and diff checks.
Logs: `.gitnexus/rust-jax/leader-v5-candidate-review-{test,clippy}-20261213.log`
in the primary workspace. These existing tests do not cover the findings above.
