# Core IR contract research handoff

This is the next central dependency investigation, not an implementation or
completion claim. Root assigns an owner after the current bounded review slot
is available. Follow the project requirements and local port/review/native
skills. Use GPT-5.6 Luna with high reasoning, as requested by the user.

## Exact source and permitted output

Read the pinned JAX 0.12.1 `jax/jax/_src/core.py`, particularly `Jaxpr`,
`JaxprEqn`, `new_jaxpr_eqn`, `Var`, `DropVar`, `Literal`, and
`AbstractValue`. Inspect their actual callers and the minimum connected
definitions in `linear_util.py`, effects, source information, configuration,
and native exports. Do not use older JAX class layouts as authority.

The researcher owns only `docs/migration/contracts/core-ir.md` and ignored,
task-prefixed graph query/evidence artifacts. Do not edit Rust implementation,
shared exports, Cargo files, the upstream checkout, indexes, or graph states.
Other workers share the workspace; preserve their changes.

## Questions the source contract must settle

- The current `Jaxpr` constructor supports the legacy closed-Jaxpr form by
  sharing structure and attaching constants. Record all assertions, sharing
  relationships, constant/invar splitting, debug-name shifts, constructor
  order, and copy/replace behavior. Do not introduce an independent
  `ClosedJaxpr` layout from another release.
- For equations and variables, identify object identity (the pinned `Var`
  has only `aval` in its slots, not an older-release variable counter),
  mutability, abstract-value and effect relationships, context/source metadata,
  validation order, and callable/native dependencies.
- For literals, distinguish object identity, hashable value comparison,
  arbitrary-precision integer behavior, dtype conversion, and array equality.
  Describe required providers without inventing an all-purpose Python VM.
- List the exact `AbstractValue` operations needed by the first IR consumers.
  Compare them with the existing core dimension, dtype, and effects types.
  Avoid independently defining conflicting shape or value representations.
- Look up every relevant decorator in the canonical decorator-to-macro map.
  Separate metadata/registration from caching, native interning, and transform
  behavior. A missing macro is implementation work, not an approval gate.
- Distinguish Python orchestration to translate from native algorithms to
  preserve. Identify each dependency on the C++ weak-value interner, tracing,
  array, or other CPython-facing boundary. Do not replace native algorithms
  with Rust or silently bypass identity requirements.
- Produce bounded implementation slices with concrete signatures, owned
  files, dependency contracts, source-node IDs, behavior checks, and active
  frontiers. Derive ordering from actual dependencies rather than file names.

## Evidence and decisions

Use upstream GitNexus alias `jax` through the project-local helper and the
canonical full reference/working depgraph pair in `/.degraph/`. Verify their
store, baseline, and coverage first; default connected stores can be unrelated.
Use Rust alias `rust-jax` separately, with freshness qualified for the exact
files under investigation. Do not refresh indexes during concurrent work.

Do not execute Python or use a Python oracle. Derive meaningful tests from
pinned source and existing expected cases. Tests must eventually distinguish
sharing from cloning, boundary/error order, and genuine IR behavior from a
stub or eager numerical fallback.

Send ordinary source-defined or Rust technical questions to root. Root answers
them. When handling is unresolved, including how a NumPy import or operation
will be supplied without Python, root must ask the user before selecting a
replacement or representation. Inventory those exact operations and alternatives;
do not silently settle the integration choice in this contract. Distinguish
external `numpy` imports from JAX's own `jax.numpy` by actual import provenance;
the latter remains entirely in scope and is not the pending replacement choice.
The user has now resolved external NumPy scope: do not port that library and
do not require it at runtime; preserve all of `jax.numpy` as part of JAX.
The earlier whole-library choice is superseded. Individual unresolved JAX
host-value/coercion operations still require investigation and a user question
before selecting their handling. The pending PyTree/native boundary and
platform/backend choices do not block independent source research. Leave
unsupported implementation and all graph nodes active.
