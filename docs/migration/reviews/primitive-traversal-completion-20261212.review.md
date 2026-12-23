# Primitive and Jaxpr traversal completion gate preparation

Status: before-snapshot prepared, 2026-12-12. This is not mutation
authorization and does not endorse a graph deactivation; the root coordinator
must review the frozen receipt before calling the graph mutation. No graph or
index was mutated.

## Authorities and frozen snapshot inputs

The upstream authority is JAX 0.12.1 at
`f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.

The prepared working graph is
`jax-v0-12-1-full-working-20261211`, currently SHA-256
`38f11f73029fd845e91b3c4965fecd7f71529eef760e5356fbdfe46f42acda32`, with
285,534 nodes and 355,147 edges. The frozen reference graph is unchanged at
SHA-256
`536f5277dcfe59144e390088c2f7bff69d5c20f7e8ccbc2acdadc5c758f62c3a`.
The current mutable graph has 160 deactive nodes and 138 deactive edges. The
fresh combined workspace receipt records 458 tests, 51 result summaries, 103
source paths, 88 Rust files, and the isolated Rust index at 336 files/7,007
nodes. Its exact-symbol receipt includes the six original roots plus
`fun_name`, `fun_qual_name`, `maybe_named_axis`, and both generic abstract
effect helpers; GenericEffect's type UID remains a lower-bound interface
dispatch observation and is not a mutation root.

The preparation uses configurable receipt paths in
`.degraph/verify-primitive-traversal-20261212.mjs`; the current defaults point
to the fresh combined workspace summary, gates receipt, isolated Rust index
guard, and Rust `meta.json`. The `before` receipt below was produced from
those current paths; root must review it before any mutation and must run
`after` only against its frozen IDs and hashes.

## Exact candidate roots and ownership

The eleven exact source IDs are retained verbatim:

| Root | Owned descendants | Contract evidence |
| --- | ---: | --- |
| `function:jax/jax/_src/core.py#Primitive.__init__` | 2 | name initialization and default metadata |
| `function:jax/jax/_src/core.py#Primitive.__repr__` | 1 | current-name representation |
| `function:jax/jax/_src/core.py#Primitive.get_bind_params` | 2 | exact parameter pass-through |
| `function:jax/jax/_src/core.py#Primitive.is_high` | 4 | direct ordered Jaxpr scan |
| `function:jax/jax/_src/core.py#jaxprs_in_params` | 5 | one-level parameter traversal |
| `function:jax/jax/_src/core.py#subjaxprs` | 3 | equation-order traversal delegation |
| `function:jax/jax/_src/util.py#fun_name` | 4 | callable-name fallback and provider errors |
| `function:jax/jax/_src/util.py#fun_qual_name` | 3 | qualname/partial/name precedence |
| `function:jax/jax/_src/util.py#maybe_named_axis` | 5 | one index probe and typed fallback |
| `function:jax/jax/_src/core.py#_effect_free_abstract_eval` | 5 | lazy canonical no-effect wrapper |
| `function:jax/jax/_src/core.py#_generic_effectful_abstract_eval` | 6 | lazy GenericEffect wrapper |

The frozen owned union is 40 nodes. Its current crossing frontier contains 45
active edges: 36 incoming and 9 outgoing. The expected bounded mutation rule
is exact and global: an edge is `deactive` iff both endpoints are in the frozen
set of prior-deactive IDs plus the frozen 40-node owned union. The prepared
counts are therefore 200 candidate deactive nodes and 174 candidate deactive
edges. The verifier stores the actual IDs and source hashes in its `before`
receipt; `after` never recomputes ownership from a changed graph.

## Source-to-Rust semantic audit

- `Primitive.__init__` assigns the supplied name; class metadata defaults are
  false and `is_effectful` is `None`. Current Rust `Primitive::new` initializes
  the same state behind the shared identity lock. Mutable metadata and the
  unfinished bind/tracing/callback surface remain active.
- `Primitive.__repr__` returns the current name. Rust `repr`, `Debug`, and
  `Display` read the live name from the shared state; identity/hash remain
  independent of renaming.
- `Primitive.get_bind_params` returns the incoming mapping unchanged. Rust
  `get_bind_params` and its function/macro facade preserve the exact
  `JaxprParams` `Arc`.
- `Primitive.is_high` ignores positional avals and scans only direct ordered
  parameter values for high `Jaxpr` instances. Rust performs the same direct
  insertion-order scan and does not recurse into tuples/lists.
- `jaxprs_in_params` yields direct Jaxprs and one explicit tuple level. The
  Rust provider adapter preserves lazy iteration, provider error class/message/
  cause, live mapping behavior, and does not classify a plain `Vec` as a
  source tuple.
- `subjaxprs` yields each equation's parameter traversal in equation order.
  Rust's live equation cursor preserves append/removal behavior and fuses
  provider failures; recursive traversal and visited/deduplication policies
  remain outside this bounded slice.
- `fun_name` and `fun_qual_name` preserve provider-driven attribute lookup,
  classified suppression, partial fallback order, default handling, and typed
  source errors. The accepted util-names review and focused tests cover this
  bounded decision tree.
- `maybe_named_axis` performs one source index probe, routes only the source
  type-error branch to the named-axis callback, and propagates callback and
  non-type errors unchanged. Its accepted review covers BigInt preservation,
  evaluation order, and the shared macro facade.
- `_effect_free_abstract_eval` and `_generic_effectful_abstract_eval` are
  lazy, callback-once generic wrappers. The first returns canonical borrowed
  `no_effects`; the second adds one identity-keyed GenericEffect only after
  callback success. The accepted generic-effects review covers output identity,
  error propagation, exact registry membership, and the nine-implementation
  Effect dispatch boundary. GenericEffect itself is not a mutation root.

Focused accepted reviews cover the Primitive identity/state candidate and the
standard-iterator traversal fix. Current Rust checks in those reviews cover
Primitive state/reference conversion, Jaxpr construction/util/IR regressions,
the ten traversal tests, strict focused Clippy, and formatting. The full
workspace checkpoint is evidence for build/test gates only; it does not prove
native execution or completion of bind, tracing, callbacks, arrays, or eager
evaluation.

## Crossings and active callers

The source graph crossing set includes `dispatch`, `custom_derivatives`,
`ad_util`, `ad_checkpoint`, `pjit`, `program_order`, `shard_map`, `hijax`,
`xla_metadata`, `jaxpr_util`, `test_util`, and core helpers such as
`check_eqn`, `eqn_params_const_args`, and `_pp_subjaxprs`. Source inspection
also finds active callers in `checkify`, `state/discharge`, interpreters,
Pallas utilities, and `program_order` for `get_bind_params`/`is_high`, plus
dispatch, jaxpr-util, MLIR, Pallas, and test utilities for traversal. These
crossing callers remain active and are not included in the eleven-root
mutation.

The Primitive class's `bind`, `bind_with_trace`, implementation/evaluation
callbacks, `def_*` registration methods, `to_lojax`, tracing, and native
frontiers remain explicitly active. No decorator or attribute-macro support
is claimed for those receiver-bound methods; the canonical decorator mapping
remains active.

## Verifier preparation and result

`.degraph/verify-primitive-traversal-20261212.mjs` provides configurable
`before`, `after`, and `self-test` modes. It checks graph/reference hashes,
exact roots and descendant counts, frozen prior state, all source hashes,
isolated index metadata, and the endpoint-based global edge rule. It rejects
simulated wrong node state, wrong edge state, or wrong reference hash.

The in-memory self-test passed for all eleven roots:

```text
{"status":"self_test_passed","roots":11,"owned":40,"rejected":["node","edge","reference"]}
```

The `before` mode is prepared against the fresh combined receipt and freezes
the 40-node ownership set, prior 160-node state, crossings, source hashes, and
isolated index metadata. The `after` mode was not run: root alone may execute
the graph mutation after reviewing the before receipt, then run `after` against
the unchanged reference and frozen expected set.

No production source, Cargo file, graph, index, merge, commit, or push was
changed by this preparation.
