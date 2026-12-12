# Bounded helper completion audit

Review date: 2026-12-12.

## Verdict

The seven requested roots have complete owned subtrees for the bounded
translations reviewed here. I recommend that the coordinator deactivate these
roots in the canonical working graph, preserving edges across the union's
boundary as active:

- `core.last_used`
- `core.clean_up_dead_vars`
- `linear_util.merge_linear_aux`
- `source_info_util._summarize_frame`
- `source_info_util.Frame`
- `linear_util.Store`
- `linear_util.EqualStore`

This is a bounded deactivation recommendation, not a claim that their active
callers, neighbouring classes, modules, or the full JAX port are complete.

No actionable correctness blocker was found inside any owned subtree. The
Store/EqualStore and Frame conclusions rely on the documented typed Rust
adaptations: they do not claim Python's arbitrary-object subclass runtime,
untyped `NamedTuple` interoperability, or catch-all Python exception runtime.

## Authority and freshness

- Source: JAX 0.12.1, checkout commit
  `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.
- Source forms were read directly from `jax/` and cross-checked through the
  project-local GitNexus helper with repository `jax` explicitly selected.
  The upstream index records 1,816 files, 65,337 nodes, and 170,934 edges.
- Rust GitNexus was queried through the project-local helper with repository
  `rust-jax` explicitly selected. It records 313 files, 6,640 nodes, and
  11,608 edges at commit `4b7e574`; its three-commit staleness is documentation
  only (`git diff --name-only 4b7e574..HEAD` contains only
  `docs/migration/dispatch.md` and `docs/migration/progress.md`). The exact
  Rust symbols and their focused test callers were found; the cycle check was
  clean with zero cycles.
- The generic connected depgraph endpoint was a different store and returned
  `GRAPH_NOT_FOUND` for the canonical names. I therefore used the persisted
  project-local working graph read-only, as required by the store-location
  receipt, rather than treating that mismatch as missing data.
- Immutable reference graph checksum:
  `536f5277dcfe59144e390088c2f7bff69d5c20f7e8ccbc2acdadc5c758f62c3a`
  (the recorded checksum is `536F5277DCFE59144E390088C2F7BFF69D5C20F7E8CCBC2ACDADC5C758F62C3A`).
- Current working graph file checksum:
  `732a3ca9dd41d349c23e5d7738588e610486b7294917c6a9e87eb04468821625`.
  It has 285,534 nodes (135 deactive, 285,399 active) and 355,147 edges
  (114 deactive, 355,033 active). The reference graph remains all active.

No graph state, GitNexus index, source, Cargo file, or commit was changed by
this audit.

## Exact graph slice

The following IDs are the complete persisted owned subtrees. Every listed
owned node is currently active. Every crossing edge listed below is currently
active; it is not a reason to keep the owned subtree active, but it identifies
work that remains outside this bounded recommendation.

### `core.last_used`

Root: `function:jax/jax/_src/core.py#last_used`
Owned count: 5; crossing-edge count: 10.

Owned IDs:

```text
function:jax/jax/_src/core.py#last_used
parameter:jax/jax/_src/core.py#jaxpr~16
variable:jax/jax/_src/core.py#last_used.eqn
variable:jax/jax/_src/core.py#last_used.last_used
variable:jax/jax/_src/core.py#last_used.v
```

Crossing edges:

```text
file:jax/jax/_src/core.py -> function:jax/jax/_src/core.py#last_used
function:jax/jax/_src/checkify.py#checkify_jaxpr_flat -> function:jax/jax/_src/core.py#last_used
function:jax/jax/_src/core.py#eval_jaxpr -> function:jax/jax/_src/core.py#last_used
function:jax/jax/_src/core.py#last_used -> class:jax/jax/_src/core.py#JaxprEqn
function:jax/jax/_src/core.py#last_used -> class:jax/jax/_src/core.py#Literal
function:jax/jax/_src/core.py#last_used -> class:jax/jax/_src/core.py#Var
function:jax/jax/_src/core.py#last_used -> function:jax/jax/_src/core.py#Jaxpr.eqns
function:jax/jax/_src/core.py#last_used -> function:jax/jax/_src/core.py#Jaxpr.outvars
function:jax/jax/_src/core.py#last_used -> variable:jax/jax/_src/core.py#JaxprEqn.invars~2
function:jax/jax/_src/program_order.py#eval_jaxpr_program_order -> function:jax/jax/_src/core.py#last_used
```

The source algorithm (`jax/jax/_src/core.py:4434-4442`) is preserved in
`src/_src/core.rs:1022-1050`: output variables are seeded in insertion order,
equations are visited in reverse, literals are excluded, and `JaxprEqn`
identity is used through the established Rust `is_same` adapter. The shared
macro at `src/macros/_src/core.rs:48-50` forwards once. Tests cover output
seeding/reverse last-read order and single macro evaluation
(`tests/core_jaxpr_util_test.rs:99-153`, `:258-267`).

Blocker: none inside the owned subtree. `Jaxpr`, `JaxprEqn`, `Var`, and the
three active source callers remain crossing work.

### `core.clean_up_dead_vars`

Root: `function:jax/jax/_src/core.py#clean_up_dead_vars`
Owned count: 5; crossing-edge count: 6.

Owned IDs:

```text
function:jax/jax/_src/core.py#clean_up_dead_vars
parameter:jax/jax/_src/core.py#env~3
parameter:jax/jax/_src/core.py#eqn~4
parameter:jax/jax/_src/core.py#last_used
variable:jax/jax/_src/core.py#clean_up_dead_vars.v
```

Crossing edges:

```text
file:jax/jax/_src/core.py -> function:jax/jax/_src/core.py#clean_up_dead_vars
function:jax/jax/_src/checkify.py#checkify_jaxpr_flat -> function:jax/jax/_src/core.py#clean_up_dead_vars
function:jax/jax/_src/core.py#clean_up_dead_vars -> class:jax/jax/_src/core.py#Literal
function:jax/jax/_src/core.py#clean_up_dead_vars -> variable:jax/jax/_src/core.py#JaxprEqn.invars~2
function:jax/jax/_src/core.py#eval_jaxpr -> function:jax/jax/_src/core.py#clean_up_dead_vars
function:jax/jax/_src/program_order.py#eval_jaxpr_program_order -> function:jax/jax/_src/core.py#clean_up_dead_vars
```

The source operation (`core.py:4444-4450`) is implemented at
`src/_src/core.rs:1058-1089`: literals are filtered, duplicate variables are
deduplicated, `is_same` preserves source identity, missing keys retain the
`Var` payload, and the equation lock is released before dropping environment
values. The macro at `src/macros/_src/core.rs:53-55` forwards all arguments
once. Tests cover removal/retention, exact identity and fallible diagnostics,
lock-release ordering, and macro evaluation
(`tests/core_jaxpr_util_test.rs:270-430`).

Blocker: none inside the owned subtree. `checkify`, `eval_jaxpr`,
`program_order`, and Pallas/other source callers remain active outside it.

### `linear_util.merge_linear_aux`

Root: `function:jax/jax/_src/linear_util.py#merge_linear_aux`
Owned count: 6; crossing-edge count: 6.

Owned IDs:

```text
function:jax/jax/_src/linear_util.py#merge_linear_aux
parameter:jax/jax/_src/linear_util.py#aux1
parameter:jax/jax/_src/linear_util.py#aux2
variable:jax/jax/_src/linear_util.py#merge_linear_aux.out1
variable:jax/jax/_src/linear_util.py#merge_linear_aux.out2
variable:jax/jax/_src/linear_util.py#merge_linear_aux.out2~2
```

Crossing edges:

```text
file:jax/jax/_src/linear_util.py -> function:jax/jax/_src/linear_util.py#merge_linear_aux
function:jax/jax/_src/checkify.py#custom_jvp_call_rule -> function:jax/jax/_src/linear_util.py#merge_linear_aux
function:jax/jax/_src/checkify.py#custom_vjp_call_rule -> function:jax/jax/_src/linear_util.py#merge_linear_aux
function:jax/jax/_src/custom_derivatives.py#custom_jvp.__call__ -> function:jax/jax/_src/linear_util.py#merge_linear_aux
function:jax/jax/_src/custom_derivatives.py#custom_vjp.__call__ -> function:jax/jax/_src/linear_util.py#merge_linear_aux
function:jax/jax/_src/linear_util.py#merge_linear_aux -> class:jax/jax/_src/linear_util.py#StoreException
```

The source (`linear_util.py:486-504`) is implemented at
`src/_src/linear_util.rs:371-398`. Callback order and exactly-once behavior,
concrete outer `StoreException` classification, error identity/cause
preservation, exact messages, and `Arc` value identity are covered by
`tests/linear_util_aux_test.rs:35-162`. The macro at
`src/macros/_src/linear_util.rs:14-15` shares the function core.

Blocker: none inside the owned subtree. The concrete Rust error-type boundary
is an explicit adaptation; Python subclass behavior is not claimed. The
`StoreException` subtree and all six source callers remain active.

### `source_info_util._summarize_frame`

Root: `function:jax/jax/_src/source_info_util.py#_summarize_frame`
Owned count: 2; crossing-edge count: 6.

Owned IDs:

```text
function:jax/jax/_src/source_info_util.py#_summarize_frame
parameter:jax/jax/_src/source_info_util.py#frame
```

Crossing edges:

```text
file:jax/jax/_src/source_info_util.py -> function:jax/jax/_src/source_info_util.py#_summarize_frame
function:jax/jax/_src/source_info_util.py#_summarize_frame -> variable:jax/jax/_src/source_info_util.py#Frame.file_name
function:jax/jax/_src/source_info_util.py#_summarize_frame -> variable:jax/jax/_src/source_info_util.py#Frame.function_name
function:jax/jax/_src/source_info_util.py#_summarize_frame -> variable:jax/jax/_src/source_info_util.py#Frame.start_column
function:jax/jax/_src/source_info_util.py#_summarize_frame -> variable:jax/jax/_src/source_info_util.py#Frame.start_line
function:jax/jax/_src/source_info_util.py#summarize -> function:jax/jax/_src/source_info_util.py#_summarize_frame
```

The source (`source_info_util.py:189-194`) is implemented at
`src/_src/source_info_util.rs:223-235`: only `start_column != 0` selects the
column-bearing form, end fields are ignored, and exact spacing/empty strings/
large signed values are retained. The macro at
`src/macros/_src/source_info_util.rs:10-15` binds its expression once.
`tests/source_info_util_test.rs:326-365` covers both output forms and macro
evaluation.

Blocker: none inside the owned subtree. `Frame` is a separate active root and
`summarize` remains an active caller.

### `source_info_util.Frame`

Root: `class:jax/jax/_src/source_info_util.py#Frame`
Owned count: 7; crossing-edge count: 14.

Owned IDs:

```text
class:jax/jax/_src/source_info_util.py#Frame
variable:jax/jax/_src/source_info_util.py#Frame.end_column
variable:jax/jax/_src/source_info_util.py#Frame.end_line
variable:jax/jax/_src/source_info_util.py#Frame.file_name
variable:jax/jax/_src/source_info_util.py#Frame.function_name
variable:jax/jax/_src/source_info_util.py#Frame.start_column
variable:jax/jax/_src/source_info_util.py#Frame.start_line
```

Crossing edges:

```text
file:jax/jax/_src/source_info_util.py -> class:jax/jax/_src/source_info_util.py#Frame
function:jax/jax/_src/debugging.py#_make_logging_record -> variable:jax/jax/_src/source_info_util.py#Frame.file_name
function:jax/jax/_src/debugging.py#_make_logging_record -> variable:jax/jax/_src/source_info_util.py#Frame.start_line
function:jax/jax/_src/jaxpr_util.py#jaxpr_to_html -> variable:jax/jax/_src/source_info_util.py#Frame.file_name
function:jax/jax/_src/jaxpr_util.py#jaxpr_to_html -> variable:jax/jax/_src/source_info_util.py#Frame.function_name
function:jax/jax/_src/jaxpr_util.py#jaxpr_to_html -> variable:jax/jax/_src/source_info_util.py#Frame.start_column
function:jax/jax/_src/jaxpr_util.py#jaxpr_to_html -> variable:jax/jax/_src/source_info_util.py#Frame.start_line
function:jax/jax/_src/source_info_util.py#_summarize_frame -> variable:jax/jax/_src/source_info_util.py#Frame.file_name
function:jax/jax/_src/source_info_util.py#_summarize_frame -> variable:jax/jax/_src/source_info_util.py#Frame.function_name
function:jax/jax/_src/source_info_util.py#_summarize_frame -> variable:jax/jax/_src/source_info_util.py#Frame.start_column
function:jax/jax/_src/source_info_util.py#_summarize_frame -> variable:jax/jax/_src/source_info_util.py#Frame.start_line
function:jax/jax/_src/source_info_util.py#raw_frame_to_frame -> class:jax/jax/_src/source_info_util.py#Frame
function:jax/jax/_src/source_info_util.py#user_frame -> class:jax/jax/_src/source_info_util.py#Frame
function:jax/jax/_src/source_info_util.py#user_frames -> class:jax/jax/_src/source_info_util.py#Frame
```

The source six-field `NamedTuple` (`source_info_util.py:37-43`) maps to the
private immutable `Frame` at `src/_src/source_info_util.rs:144-217`. All six
fields have getters; numeric fields use `BigInt`, and structural equality,
hashing, and Python-style debug representation are tested at
`tests/source_info_util_test.rs:302-324`. This is a documented typed adapter,
not a claim that Rust `Frame` compares or hashes against an untyped Python
tuple. Traceback capture, native decoding, and user-frame filtering remain
outside this root.

Blocker: none inside the owned subtree under that adaptation. The debugging,
Jaxpr HTML, traceback, and summarization crossings remain active.

### `linear_util.Store`

Root: `class:jax/jax/_src/linear_util.py#Store`
Owned count: 12; crossing-edge count: 22.

Owned IDs:

```text
class:jax/jax/_src/linear_util.py#Store
parameter:jax/jax/_src/linear_util.py#Store.self
variable:jax/jax/_src/linear_util.py#Store.__bool__
variable:jax/jax/_src/linear_util.py#Store.__slots__
function:jax/jax/_src/linear_util.py#Store.__init__
function:jax/jax/_src/linear_util.py#Store.__nonzero__
function:jax/jax/_src/linear_util.py#Store.reset
function:jax/jax/_src/linear_util.py#Store.store
function:jax/jax/_src/linear_util.py#Store.val
variable:jax/jax/_src/linear_util.py#Store._val
parameter:jax/jax/_src/linear_util.py#Store.val
decorator:jax/jax/_src/linear_util.py#Store.property
```

Crossing edges:

```text
class:jax/jax/_src/linear_util.py#WrappedFun -> class:jax/jax/_src/linear_util.py#Store
file:jax/jax/_src/linear_util.py -> class:jax/jax/_src/linear_util.py#Store
function:jax/jax/_src/api_util.py#flatten_fun_nokwargs -> function:jax/jax/_src/linear_util.py#Store.store
function:jax/jax/_src/api_util.py#flatten_fun -> function:jax/jax/_src/linear_util.py#Store.store
function:jax/jax/_src/api.py#_flatten_fun_nonzero_outs -> function:jax/jax/_src/linear_util.py#Store.store
function:jax/jax/_src/custom_batching.py#custom_vmap_jvp.jvp_of_rule_rule.to_jvp -> function:jax/jax/_src/linear_util.py#Store.store
function:jax/jax/_src/custom_batching.py#custom_vmap_jvp.jvp_of_rule_rule -> class:jax/jax/_src/linear_util.py#Store
function:jax/jax/_src/custom_batching.py#custom_vmap_jvp.jvp_of_rule_rule -> function:jax/jax/_src/linear_util.py#Store.val
function:jax/jax/_src/custom_derivatives.py#_flatten_fun_nokwargs -> function:jax/jax/_src/linear_util.py#Store.store
function:jax/jax/_src/linear_util.py#EqualStore.__init__ -> class:jax/jax/_src/linear_util.py#Store
function:jax/jax/_src/linear_util.py#EqualStore.reset -> function:jax/jax/_src/linear_util.py#Store.reset
function:jax/jax/_src/linear_util.py#EqualStore.store -> function:jax/jax/_src/linear_util.py#Store.store
function:jax/jax/_src/linear_util.py#EqualStore.store -> variable:jax/jax/_src/linear_util.py#Store._val
function:jax/jax/_src/linear_util.py#EqualStore.val -> function:jax/jax/_src/linear_util.py#Store.val
function:jax/jax/_src/linear_util.py#Store.__init__ -> variable:jax/jax/_src/linear_util.py#_EMPTY_STORE_VALUE
function:jax/jax/_src/linear_util.py#Store.__nonzero__ -> variable:jax/jax/_src/linear_util.py#_EMPTY_STORE_VALUE
function:jax/jax/_src/linear_util.py#Store.reset -> variable:jax/jax/_src/linear_util.py#_EMPTY_STORE_VALUE
function:jax/jax/_src/linear_util.py#Store.store -> class:jax/jax/_src/linear_util.py#StoreException
function:jax/jax/_src/linear_util.py#Store.store -> variable:jax/jax/_src/linear_util.py#_EMPTY_STORE_VALUE
function:jax/jax/_src/linear_util.py#Store.val -> class:jax/jax/_src/linear_util.py#StoreException
function:jax/jax/_src/linear_util.py#transformation_with_aux2 -> class:jax/jax/_src/linear_util.py#Store
function:jax/jax/_src/linear_util.py#transformation_with_aux2 -> function:jax/jax/_src/linear_util.py#Store.val
```

The source class (`linear_util.py:92-117`) maps to `Store<T>` at
`src/_src/linear_util.rs:289-357`. The canonical empty-marker identity,
single assignment, exact empty/occupied errors, reset/drop ordering, valid
false/zero/empty values, and `Arc` value identity are covered by
`tests/linear_util_test.rs:309-376` and the adjacent Store regressions. The
Rust constructor/marker macros at `src/macros/_src/linear_util.rs:4-8,
:20-24` are tested at `tests/linear_util_test.rs:475-481`.

Blocker: none inside the owned subtree under the established typed boundary.
Rust `Store<T>` is not a claim of Python's arbitrary object/subclass runtime;
`Any + 'static` and the documented direct marker representations are the
intentional boundary. `StoreException`, `_EMPTY_STORE_VALUE`, `WrappedFun`,
and all caller crossings remain active.

### `linear_util.EqualStore`

Root: `class:jax/jax/_src/linear_util.py#EqualStore`
Owned count: 11; crossing-edge count: 10.

Owned IDs:

```text
class:jax/jax/_src/linear_util.py#EqualStore
parameter:jax/jax/_src/linear_util.py#EqualStore.self
variable:jax/jax/_src/linear_util.py#EqualStore.__slots__
function:jax/jax/_src/linear_util.py#EqualStore.__init__
function:jax/jax/_src/linear_util.py#EqualStore.reset
function:jax/jax/_src/linear_util.py#EqualStore.store
function:jax/jax/_src/linear_util.py#EqualStore.val
variable:jax/jax/_src/linear_util.py#EqualStore._store
parameter:jax/jax/_src/linear_util.py#EqualStore.val
variable:jax/jax/_src/linear_util.py#EqualStore.store.okay
decorator:jax/jax/_src/linear_util.py#EqualStore.property
```

Crossing edges:

```text
class:jax/jax/_src/linear_util.py#WrappedFun -> class:jax/jax/_src/linear_util.py#EqualStore
file:jax/jax/_src/linear_util.py -> class:jax/jax/_src/linear_util.py#EqualStore
function:jax/jax/_src/custom_derivatives.py#_flatten_fwd -> function:jax/jax/_src/linear_util.py#EqualStore.store
function:jax/jax/_src/linear_util.py#EqualStore.__init__ -> class:jax/jax/_src/linear_util.py#Store
function:jax/jax/_src/linear_util.py#EqualStore.reset -> function:jax/jax/_src/linear_util.py#Store.reset
function:jax/jax/_src/linear_util.py#EqualStore.store -> class:jax/jax/_src/linear_util.py#StoreException
function:jax/jax/_src/linear_util.py#EqualStore.store -> function:jax/jax/_src/linear_util.py#Store.store
function:jax/jax/_src/linear_util.py#EqualStore.store -> variable:jax/jax/_src/linear_util.py#Store._val
function:jax/jax/_src/linear_util.py#EqualStore.val -> function:jax/jax/_src/linear_util.py#Store.val
function:jax/jax/_src/linear_util.py#transformation_with_aux2 -> class:jax/jax/_src/linear_util.py#EqualStore
```

The source class (`linear_util.py:119-142`) maps to `EqualStore<T>` at
`src/_src/linear_util.rs:406-489`. Equal insertion, false comparison,
suppressed comparison/provider errors, retained occupied context, callback
mutation outside locks, marker identity, and reset behavior are tested in
`tests/linear_util_test.rs:331-465`. The explicit `store_with` provider is the
Rust fallible equality/truthiness boundary; it preserves provider class,
message, cause, and identity without pretending to provide Python's
catch-all exception/subclass runtime.

Blocker: none inside the owned subtree under that documented adaptation.
`Store`, `StoreException`, `WrappedFun`, and the custom-derivative caller
remain active crossings.

## Verification

Focused checks were rerun without Python:

- `cargo test --test core_jaxpr_util_test --test linear_util_aux_test
  --test linear_util_test --test source_info_util_test`: **53 passed** (12,
  6, 20, and 15 respectively).
- `cargo clippy --test core_jaxpr_util_test --test linear_util_aux_test
  --test linear_util_test --test source_info_util_test -- -D warnings`:
  **passed**.

The broader workspace checkpoint receipt supplied for this audit reports 428
passing tests across 46 summaries, but this review does not re-interpret that
checkpoint as proof of downstream caller completion or native/backend parity.

## Recommendation and remaining scope

Approve bounded deactivation of all seven exact roots and their owned
descendants as listed. Keep edges across their union's boundary and every
source caller active. Edges listed as crossings for one root can become
internal to the union, such as Frame fields used by `_summarize_frame` and
Store members used by EqualStore; those follow the global rule that an edge
is deactive exactly when both endpoints are deactive.
In particular, do not deactivate `core.py`, `linear_util.py`, or
`source_info_util.py` wholesale; do not deactivate `StoreException`,
`WrappedFun`, traceback/native source-info handling, or the active caller
subtrees based on these helper results.

This audit did not run a full workspace test/clippy cycle, refresh the Rust
index, mutate graph state, or validate native backends/hardware. Those remain
coordinator-level risks.
