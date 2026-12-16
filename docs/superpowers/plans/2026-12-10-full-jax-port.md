# Full JAX 0.12.1 to Rust Implementation Plan

> **For agentic workers:** Use the project-local port/review skills and subagent-driven execution. The user has explicitly selected execution by GPT-5.6 Luna with high reasoning; proceed within that authorization.

**Goal:** Translate the entire agreed baseline Python inventory to Rust and connect it directly to preserved native implementations, with no Python dependency in the resulting build, tests, tools, or runtime.

**Architecture:** Preserve upstream paths and implement dependency contracts before their consumers. File-scoped workers use upstream GitNexus and depgraph references; the coordinator integrates shared files, verifies Rust, and changes only verified working-graph subtrees to deactive.

**Tech Stack:** Rust 2024, Cargo, preserved C/C++ components, upstream GitNexus alias `jax`, separate Rust alias `rust-jax`, project-local depgraph store. Dependencies and native adapters require a concrete contract before implementation.

**Spec:** [Requirements](../../requirements.md), [architecture index](../../architectures/README.md), [full inventory](../../migration/source-inventory.json).

## Global constraints

- Baseline: fresh partition parse from the pinned JAX 0.12.1 checkout, tag `jax-v0.12.1`, commit `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`. Do not mix files from another upstream revision.
- Translate all Python, including internal/experimental APIs, wrappers, plugins, tools/build/CI, tests, examples, benchmarks, stubs, notebooks, embedded and generated Python. Do not reduce scope to easy files.
- Preserve native algorithms and native C/C++ sources unchanged. Rust connects directly to native code where a boundary is required; there is no separate "port native" project or platform gate for translating Python behavior. No CPython, PyO3, embedded interpreter, Python subprocess, Python build tool, or Python oracle is permitted in the implementation.
- Preserve all JAX semantics without simplification, including Python integer precision, sentinel values, errors, logging, caching, decorator behavior, transformation composition, and evaluation order. A Rust representation difference is acceptable only when explicitly contract-backed and behavior-preserving.
- Preserve source hierarchy and names. Main package `jax/` maps to `src/`; the ignored root reference checkout `/jax/` receives no implementation.
- Function and function-like macro APIs share logic; decorator APIs also expose attribute macros. Preserve source-facing function/attribute paths (for example `jax::jit(f)` and `#[jax::jit]`); the equivalent bang form uses the verified Rust-only facade path `jax::macros::jit!(f)` because same-name bang/attribute re-exports are rejected by Rust. Verify argument evaluation, defaults, errors and composition order. See the [macro namespace feasibility contract](../../migration/contracts/macro-namespace-feasibility.md).
- Before translating any Python decorator/decorator factory, consult the canonical [decorator/macro map](../../migration/decorator-macro-map.md). Reuse source-verified entries and existing Rust macros when present; implement equivalent forms authorized by R-10/R-11 when source/spec behavior is clear, then update the map after review. Ask the user only for genuine semantic or representation ambiguity, not ordinary Rust syntax or a missing entry.
- All workers/reviewers use **GPT-5.6 Luna, high reasoning**, with a fresh focused prompt. Never silently substitute another model or reasoning setting.
- Documentation and prompts are English. Store analysis at root `/.gitnexus/` and `/.degraph/`; preserve immutable upstream evidence.
- A worker is not alone: exclusive file ownership, no reverting others, coordinator alone edits shared Cargo/module/export files and graph states. The connected `jax` depgraph is the graph authority once its source, revision, and coverage are validated; a failed or stale scan is a recovery concern, not a prerequisite for independent dispatch when an authoritative graph is available.
- The user authorized a project-local Git repository, isolated worktrees,
  and GitHub work tracking. Use the project `.git` and exact work-branch
  checkpoints; leave the ancestor `D:/work/projects` repository untouched.
  Do not merge or force-push `main`.
- Use `active` for remaining/unverified behavior and `deactive` only after whole owned-subtree verification. A partial graph cannot establish project completion.

## Execution artifacts and authority

| Artifact | Purpose |
| --- | --- |
| `docs/migration/source-inventory.json` | Baseline source-to-target coverage, including non-`.py` Python |
| `docs/migration/work-queue.json` | One canonical task per inventory item, workstream, dependency readiness, owner and evidence |
| `docs/migration/work-queue.md` | Coverage counts and dispatch rules |
| `docs/migration/contracts/<task-id>.md` | Source symbols, exact Rust interface, dependency providers, error/ownership/macro behavior and named test assertions |
| `docs/migration/prompts/coordinator.md` | Persistent execution protocol and restart procedure |
| `docs/migration/prompts/translator.md` | Worker prompt, instantiated for each task |
| `docs/migration/prompts/reviewer.md` | Independent review and completion verdict |
| `docs/migration/decorator-macro-map.md` | Canonical source-verified decorator lookup and actual Rust macro inventory |
| `docs/migration/progress.md` | Durable human-readable actual progress and verification evidence |
| `docs/migration/compatibility.md` | Explicit language representation differences; not an exemption for missing behavior |

The inventory defines coverage and path mappings; the queue defines bounded dispatch allocation and handoff prompts; connected depgraph states define verified translation progress. Keep these synchronized without creating a second graph authority. A task can be `needs-contract` while its graph node is active. Unsupported behavior never becomes verified by adding a limitation note.

When behavior, representation, provider, ABI, ownership, or error handling is
genuinely indeterminate from source/spec, do not guess. Block only the
dependent portion, report the exact source path/symbol, concrete options and
tradeoffs to root/coordinator. Root resolves source/spec-defined technical
details and escalates only a genuinely undecidable product or semantic choice
to the user. Ordinary Rust syntax, a missing prior macro-map entry, elapsed
time, or worker availability is not a reason to stop source-defined work.

## Task 1: Establish complete graph and queue coverage

**Files:** inventory and queue artifacts above; `.degraph/` scan receipts and coverage manifests; `docs/migration/graph-recovery.md`.

**Consumes:** pinned checkout and existing inventory. **Produces:** complete inventory-to-task mapping and verified graph coverage/missing-item list.

- [ ] Validate the connected full-reference graph's source, revision, node/edge counts, and active/deactive state. Preserve immutable evidence and do not rename a partial graph as full coverage.
- [ ] Reconcile every inventory path against the validated graph. If a parser omission remains, record it as an inventory/coverage gap; do not block independent source-file dispatch solely because a prior scan failed.
- [ ] Verify each parsed file and parse omission against all 1,086 `.py` entries. Retain 46 `.pyi` entries and notebooks/fences/templates as separate coverage gates where the parser does not cover them.
- [ ] Generate a deterministic queue covering every inventory entry. Record collisions/merges such as `.py` plus `.pyi` mapping to one Rust module; assign one owner to that target.
- [ ] Query real upstream dependencies. Condense dependency cycles into contract groups; never invent a global topological order from directory names.
- [ ] Create a mutable full-scope working graph from the verified immutable reference. Reconcile already verified foundation paths against the full graph before applying their completion states.

**Check:** every inventory item has a canonical queue reference; no item is dropped; graph source/release and file coverage match. Unresolved graph coverage stays active and blocks final completion, while independently verified implementation may continue.

## Task 2: Lock and implement foundation contracts

**Files:** upstream-equivalent `src/_src/` modules and corresponding `tests/`; per-task contract documents.

**Consumes:** real upstream definitions/callers. **Produces:** reusable Rust interfaces with tests, rather than independently guessed types.

- [ ] Finish source/test/review reconciliation for `frozen_dict`, `compilation_cache_interface`, and monitoring; preserve baseline quirks and precise integer behavior.
- [ ] Integrate and review local `path` dump-directory behavior; optional cloud paths remain active until implemented and tested.
- [ ] Expand queue entries for configuration, dtypes, shape/abstract values, tree structures, source/error utilities, and effects into independent contracts before dispatch.
- [ ] For each contract, specify concrete signatures, representations of Python dynamic values, ownership/lifetimes, identity/hash/equality, errors and macro inputs. Inspect actual downstream callers before locking shared types.
- [ ] Run focused tests for empty/boundary/invalid inputs, mutation/aliasing, integer precision and function/macro parity. Add a test for every explicitly preserved source quirk.

Do not introduce an all-purpose dynamic value container or type system without source-backed need. Consumers wait for provider contracts; unrelated leaf tasks may run in parallel.

## Task 3: Bootstrap Python-free native integration

**Files:** `jaxlib/`, `jax_plugins/`, `src/_src/lib/` and minimal Cargo/build integration at corresponding paths; native contract and subsystem plan.

**Consumes:** preserved native source and actual upstream build targets/ABIs. **Produces:** Rust-owned native handles, ownership/error rules and a real executable native smoke test.

- [ ] Inventory nanobind/CPython dependencies and distinguish existing C APIs from Python-only bindings. Do not assume PJRT C covers every required JAX operation.
- [ ] Resolve Q-04 (first supported platform/backend) before claiming a working native build or native end-to-end gate. This decision does not gate independent Python-to-Rust translation; native C/C++ remains unchanged and native-only gaps stay explicit.
- [ ] Specify exact library versions, target artifacts, exported symbols, struct/version checks, destruction order and error ownership before writing unsafe calls.
- [x] Use an existing independent native API where sufficient; otherwise plan a minimal C/C++ interface adapter preserving backend algorithms. Track every missing native capability. Configuration boundary (R-25/Q-08, PR #17): the algorithm lives in `jaxlib/native/config` behind a C ABI with Rust bindings in `jaxlib/config.rs`; upstream `jax/jaxlib/config.{h,cc}` is untouched because `/jax/` is an unversioned checkout. Track registry integration and remaining option coverage in issue #18.
- [ ] Replace Python build orchestration with Rust/native build steps and verify dependency builds do not execute Python.
- [ ] Test real native initialization, error propagation and resource release on the selected target. Mocks cannot satisfy this gate.

## Task 4: Implement core programs and transformations

**Files:** `src/_src/core.rs`, upstream-corresponding tracing/linear utilities, `src/_src/interpreters/`, `src/_src/api.rs`, custom differentiation modules and tests; add files only as their queue contracts are ready.

**Contract progress** (see `docs/migration/contracts/core-ir.md`):
- Foundations / R-23 PyTree: `src/_src/traceback_util.rs` (`register_exclusion`, `filter_traceback`, `TracebackFilteringMode`, `api_boundary`), Rust PyTree layer in `src/_src/tree_util.rs` + `src/_src/tree.rs` + public `jax::{tree, tree_util}` (`PyTreeRegistry`, `PyTreeDef`, key-path traversal, `tree_map`, `tree_transpose`, `tree_broadcast`, `register_pytree_node`/`register_pytree_with_keys`/`register_static`, `PyTreeKeyPaths`), `src/_src/linear_util.rs` (`WrappedFun`, `wrap_init`, `annotate`, `transformation2`, `transformation_with_aux2`, `WrappedFunCache`), and `src/_src/ad_util.rs` (`Zero`, `SymbolicZero`, `add_jaxvals_p`, `stop_gradient_p`, `zeros_like_p`, `add_jaxvals`, `zeros_like_aval`, `zero_from_primal`) with macro facades and focused tests.
- Core IR Slices A–C (`src/_src/core.rs`): `Var`/`DropVar`/`Literal`/`Atom`, `PrimitiveRef`, `AbstractValue`, `DebugInfo`, `Jaxpr`, `JaxprEqn`, `JaxprEqnContext` + provider and manager, `SourceInfo`/`new_source_info`, `resolve_input_effects`, `new_jaxpr_eqn`, `positional_effects`, `subst_input_effects`, `eqn_effects`, `Inline`, `shift_arg_names`, `join_effects`, `jaxpr_const_args`/`eqn_params_const_args`, and `eval_jaxpr`/`jaxpr_as_fun`.
- Core IR Slice D (`src/_src/interpreters/partial_eval.rs` + `util::toposort`): `PartialVal`, `partition_pvals`, `JaxprTrace`, `JaxprTracer`, `new_eqn_recipe`, `tracers_to_jaxpr`, `make_jaxpr_effects`, `move_envvars`/`separate_consts`/`convert_constvars_jaxpr`, `trace_to_subjaxpr_nounits_fwd`/`trace_to_jaxpr_nounits`, `partial_eval_jaxpr_nounits`/`partial_eval_jaxpr_nounits_fwd`, `RematCases`/`ensure_enum`, `try_constant_folding`, `jaxpr_forwarding`/`prune_jaxpr_outputs`/`dedup_jaxpr_outputs`/`close_jaxpr`/`move_binders_to_front`/`move_binders_to_back`/`include_consts_in_fwds`, `dce_jaxpr`/`dce_jaxpr_consts`/`dce_jaxpr_closed_call_rule`, `DynamicJaxprTrace`/`DynamicJaxprTracer`/`JaxprStackFrame`/`TracingEqn`/`TracerAsName`/`inline_jaxpr_into_trace`/`trace_to_jaxpr_dynamic`.
- Wave C Transformation Core (`src/_src/api_util.rs`, `src/_src/interpreters/ad.rs`, `src/_src/interpreters/batching.rs`, `src/_src/tree_util.rs`): `api_util` signature/axis/donation/debug-info/hash helpers + `broadcast_prefix`/`prefix_errors`; `ad` forward JVP (`JVPTrace`/`JVPTracer`), `LinearizeTrace`/`LinearizeTracer`, `backward_pass`/`backward_pass3`/`call_transpose`, `jvp_jaxpr`/`linearize_jaxpr`, `rearrange_binders`, `vjp_node`, `custom_lin_p`; `batching` (`BatchTrace`/`BatchTracer`, `BatchDim`, `AxisData`, `defvectorized`/`defbroadcasting`/`defreducer`, `matchaxis`/`bdim_at_front`/`batch_jaxpr`/`batch_jaxpr_axes`/`batch_jaxpr2`, `flatten_fun_for_vmap`).
- Wave D Abstract Values, Typecheck, FlatTree & State Types (`src/_src/core.rs`, `src/_src/abstract_arrays.rs`, `src/_src/avals.rs`, `src/avals.rs`, `src/_src/flattree.rs`, `src/_src/state/types.rs`): `ShapedArray`, `ManualAxisType`, `primal_dtype_to_tangent_dtype`, `AbstractToken`/`get_token_aval`/`Token`, `AbstractFuture`, `JaxprTypeError`/`JaxprTypecheckProvider`/`check_eqn`/`check_jaxpr`, `shaped_abstractify`/`AvalDType`/`jax::avals`, `FlatTree`/`Either`/`zipstar`/`statics_mask`, and `ReadEffect`/`WriteEffect`/`AccumEffect`/`AbstractRef`/`AbstractLinVal`/`BitcastTransform`/`ReshapeTransform`.
- Wave E User-Facing Transformations, Stages, Custom Derivatives & Proc Macros (`src/_src/core.rs` `ShapeDtypeStruct`, `src/_src/stages.rs`, `src/stages.rs`, `src/_src/custom_derivatives.rs`, `src/_src/api.rs`, `jax-macros/src/lib.rs`, `src/macros.rs`, public `jax::*` exports): `Traced`/`Lowered`/`Compiled`/`ArgInfo`/`make_args_info`/`DeviceAssignmentMismatchError`, `CustomJvp`/`defjvp`/`defjvps`, `CustomVjp`/`defvjp`/`custom_gradient`/`closure_convert`/`custom_jvp_call_p`/`custom_vjp_call_p`, `JittedFunction`/`jit`/`make_jaxpr`/`eval_shape`/`jvp`/`linearize`/`vjp`/`grad`/`value_and_grad`/`jacfwd`/`jacrev`/`jacobian`/`hessian`/`linear_transpose`/`vmap`/`disable_jit`/`named_scope`/`clear_caches`/`DeviceRuntimeProvider`, and `#[jax::macros::jit_attr]` / `#[jax::macros::custom_jvp_attr]` / `#[jax::macros::custom_vjp_attr]` proc macros with parity across `jit(grad)`, `vmap(grad)`, nested transforms, and macro attributes. Next: Wave F (`lax`/`numpy`/`scipy`/`random`/`nn`/sharding).

**Consumes:** verified foundation types and native contracts. **Produces:** Jaxpr/tracing/effects, AD, batching, partial evaluation, lowering and API behavior matching baseline semantics.

- [ ] Break cyclic modules into explicit interface-contract groups while retaining upstream file paths; do not independently invent incompatible Trace/Tracer/Primitive/Jaxpr types.
- [ ] Translate abstract evaluation, primitive binding, effects and tracing rules with tests for shape/dtype errors and data-dependent control flow.
- [ ] Implement JVP/VJP, linearization/transposition, batching and transformation-specific primitive registrations from source contracts.
- [ ] Implement JIT tracing/cache/lowering behavior and real Rust-to-native execution; a Rust function passthrough is not JIT.
- [ ] Verify `jit(grad(f))`, `vmap(grad(f))`, nested transformations, custom derivatives and errors against source specifications/translated expected fixtures.

## Task 5: Implement the numerical namespaces

**Files:** corresponding `src/numpy/`, `src/scipy/`, `src/lax/`, random, neural-network and internal modules; matching upstream tests.

**Consumes:** array/dtype/promotion, primitive/transform and native interfaces from earlier contracts. **Produces:** all numerical inventory entries, preserving public exports.

- [ ] Split by actual provider dependencies and non-overlapping target files; each source function gets its argument/default/error/shape/dtype and transform-rule contract.
- [ ] Cover weak types, promotion, broadcasting, indexing, reductions, precision, complex numbers, NaN/Inf, empty shapes and integer overflow behavior where relevant.
- [ ] Preserve native algorithms; do not replace compilation with eager Rust math to pass basic examples.
- [ ] Define numerical tolerances per operation/dtype/backend from source and specifications. Test gradients/batching and native execution for each supported family.

## Task 6: Implement devices, distribution and remaining APIs

**Files:** upstream-corresponding sharding/distributed/device, export/serialization, extension/experimental, callback, interop, `jaxlib/` and plugin Rust paths.

- [ ] Translate every queue entry; namespace membership is not permission to defer it out of scope.
- [ ] Verify device transfer/lifetimes, sharding metadata, communication/effects and distributed failure handling with real target capabilities.
- [ ] Replace Python-only interop dependencies with Rust/native interfaces. Keep unsupported interoperability explicitly active rather than exposing a fake successful adapter.
- [ ] Verify serialization versions and custom registration round trips, callback ownership/errors and export/import contracts.

## Task 7: Translate the entire surrounding toolchain and executable material

**Files:** upstream-equivalent `tests/`, `benchmarks/`, `examples/`, `build/`, `ci/`, workflow tools, plugin tooling, documentation/notebook/template counterparts.

- [ ] Translate test/helper/fixture logic and expected data, covering each original test intent; module smoke tests do not replace upstream suites.
- [ ] Replace Python-dependent build/CI/release/generation logic with Rust/native tooling, preserving non-Python components.
- [ ] Merge stubs into the matching Rust module and verify all declared exports/signatures.
- [ ] Map every notebook cell group, Python fence and template/generated candidate to a Rust artifact or shared implementation with explicit coverage. Validate generated output provenance.
- [ ] Build/run examples and compile documentation code in their real namespaces. Do not silently delete executable Python examples to clear the inventory.
- [ ] Audit non-`.py` shell/Bazel/workflow/native source for hidden Python invocations and dependencies.

## Task 8: Execute the continuous worker/reviewer loop

**Files:** queue, per-task contracts, prompts, progress and evidence artifacts; coordinator-owned Cargo/module wiring.

- [ ] Fill available worker slots with disjoint ready tasks. Before dispatch, instantiate every placeholder in the translator prompt and reserve files/targets.
- [ ] If a provider contract is missing, assign bounded contract discovery; do not tell a worker to invent shared APIs and continue blindly. Only semantic behavior genuinely indeterminate from source/spec is a coordinator-to-user question; source-defined work continues.
- [ ] For every decorator-bearing task, perform the canonical decorator/macro-map lookup before translation. Verify shared implementation core, options/defaults, expression order/count, hygiene, and stacked transformation order. A planned macro or pending mapping never counts as support, but a missing entry does not block implementing a source-defined equivalent. Use `jax::macros::<upstream-relative>!` for bang forms whenever the matching source-facing function/attribute identifier is already exported; preserve `jax::<upstream-relative>` for functions and `#[jax::<upstream-relative>]` for attributes.
- [ ] Integrate shared module/export/Cargo changes. Run the task's named behavior and macro tests, then request independent review.
- [ ] On findings, return a concrete fix task to the owner and keep graph state active. Re-review corrected behavior.
- [ ] Refresh the Rust-only GitNexus index and verify source coverage/exclusion, query affected symbols/flows, and run structural checks. Record source hashes if Git freshness is unknown.
- [ ] Only then update the exact owned working subtree, inspect parent/crossing-edge effects and record durable receipts. Keep baselines unchanged.
- [ ] Select the next ready task and repeat; do not stop merely because the initial batch passes. If all remaining tasks are blocked, record exact blockers and continue independent contract discovery or ask the specific required decision.

## Task 9: Final whole-project acceptance

- [ ] Every baseline inventory item has a verified Rust mapping and evidence; target merges are reviewed and no active omitted/generated/embedded behavior remains.
- [ ] Every node of the verified **full-scope working graph** is deactive; inspect remaining active nodes and edge effects. A three-file graph with all nodes deactive is insufficient.
- [ ] Current Rust GitNexus coverage includes intended library, macros, FFI, tests, benchmarks, examples and tooling; excludes `/jax/` and artifacts; no unresolved structural or review findings remain.
- [ ] Run formatting, Clippy, all applicable test targets, compile-fail/macro tests, documentation/examples, numerical and real native end-to-end suites on selected platforms/backends.
- [ ] Build and run in a Python-free environment, including native dependency builds and CI entrypoints; verify no Python loader/runtime requirement.
- [ ] Review all confirmed requirements and record evidence per requirement and accepted language differences. Verify that external NumPy is not ported or required at runtime, while `jax.numpy` is fully translated. After these translation gates pass, execute Task 10 before declaring final delivery complete.

## Review focus

- Cross-file contracts and cyclic tracing/AD types: verify provider/consumer signatures before dispatch, then compile and test consumers.
- Python identity, unbounded integers, mutation and ordered/live callbacks: pin behavior with source-derived regression tests.
- Macro expression count/order and stacked transformations: exercise side effects and all equivalent invocation forms, including borrowed inputs.
- FFI ownership, ABI/platform differences and hidden CPython dependencies: verify against actual native symbols and executable tests.
- Parser omissions, scanner filters, embedded/generated code and stale indexes: compare complete file inventories and explicit coverage manifests; absence from a graph is not completion.

## Current dispatch

The current owners and observed worker states are maintained in
[dispatch](../../migration/dispatch.md), last resumed on 2026-12-12. Earlier
queue/recovery/path assignments are historical, not evidence of live workers.
Root verified that those workers were unloaded before redispatching.

The active wave completes PJRT error-transport verification, fills ordered
collections' fallible hash/equality frontier, and reviews the three axis/name
helper subtrees. Only root may mutate their graph states after acceptance.
The next native operation has a source-verified
[initialization contract](../../migration/contracts/pjrt-plugin-initialize.md);
the central IR/tracing dependency investigation has a concrete
[research handoff](../../migration/prompts/core-ir-contract.md). Start these
as their actual dependencies and worker slots become available. Neither a
low-level ABI fixture nor a data-type declaration substitutes for the required
native execution or transformation behavior.

## Task 10: Rename PyTree to RustTree after the full translation

**User decision:** confirmed on 2026-12-14 (R-23/R-24, Q-07). Implement the
equivalent PyTree layer in Rust during the translation; keep original native
PyTree files and XLA/PJRT algorithms unchanged. Keep PyTree naming until all
baseline translation work is finished. This naming migration is the final
planned task, not an early implementation rename.

- [ ] Verify that the entire baseline Python, stub, test, notebook, embedded and generated inventory has been translated and the full-scope translation gates in Task 9 pass.
- [ ] Rename PyTree to RustTree consistently in Rust-owned implementation/API names, exports, macros, callers, tests and documentation, preserving the required module hierarchy and upstream/native reference attribution.
- [ ] Leave original upstream/native files and their PyTree names unchanged; this task does not authorize native edits or backend algorithm rewrites.
- [ ] Refresh Rust-only GitNexus and affected source mappings/receipts; verify full coverage and no unresolved findings while preserving the upstream graphs.
- [ ] Repeat final behavior, macro, build, Python-free native and whole-project acceptance checks after the rename. Declare final delivery complete only after these checks pass.
