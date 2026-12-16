# Actual full-port dispatch

Status snapshot: **2026-12-13**. Worker model: **GPT-5.6 Luna,
high reasoning**. This is an observation log, not a claim of unattended work
or whole-project completion.

## Current assignments

- `torus_split_review` reviews the live metadata and traversal corrections in
  `.worktrees/mesh-torus-unsplit`; cached device-kind metadata was rejected.
- `json_fix` re-reviews `_canonicalize_axis_sizes` digit-limit, Option and
  conversion/iterator error behavior in `.worktrees/mesh-axis-sizes`.
- `cleanup_builds` implements source-map function/bang macro facades in
  `.worktrees/sourcemap-macro-facade`; general classmethod binding stays active.
- Root manages acceptance, Git/GitHub checkpoints and canonical graph states.

All workers use GPT-5.6 Luna with high reasoning. Source checkpoint `85436b3`
passes 643 tests across 70 summaries, strict Clippy and formatting; all 153
source hashes are unchanged. The isolated index covers 137 Rust files,
482 indexed files and 9,233 nodes, with zero cycles/excluded-path leaks and
39 exact contexts. GenericEffect retains the documented dispatch boundary.

Root verified the nine-node transpose closure. Canonical status is 360 deactive
nodes and 339 deactive edges; all remaining scope stays active. The immutable
reference is preserved. Receipt: `.degraph/mesh-transpose-completion-20261213-verified.json`.

Full-port tracking: https://github.com/minhhhduc/jax/pull/3 (draft). Main remains
unchanged. Windows CPU uses GCC/G++ and unchanged original native sources/build
files. Visual Studio installation and native patches are not selected. No real
CPU backend is established. Cleanup removed 27 obsolete target directories
(27,563,627,598 bytes), preserving source, refs and required evidence.

## Historical source-native dispatch

The following snapshot predates the 596-test checkpoint and current workers.

### Earlier assignments

Dispatch after the 582-test integrated checkpoint:

- `dataclass_final_review` prepares pinned source/tool prerequisites for the
  selected Windows CPU backend in `.worktrees/windows-cpu-build`, with no
  Python, global installation or native algorithm rewrite. Its SourceMap
  generator-error candidate `85a2ba5` is frozen for review.
- `physical_topology_fix` corrects root's provider-order finding and audits
  exact NumPy diagnostics in `.worktrees/mesh-assignment-helpers`. The two
  helper candidates remain active and unintegrated. The separate CPython
  tuple-set enumeration audit is documented, not yet implemented.
- `sourcemap_independent_review` reviews the separate generator-state candidate
  `85a2ba5` in `.worktrees/sourcemap-generator-errors`. Its decoder EOF fix
  `6c58e6d` has passed root's independent 16-test review and is frozen for the
  next integration batch; JSON and general exception taxonomy remain active.
- The old queued `trace_state_review` overlap task was withdrawn. The actual
  cleanup was completed by the confirmed worker and independently reviewed;
  that pending handle is not a separate implementation assignment.
- Root refreshes and verifies the isolated Rust index, reviews candidates,
  integrates accepted work, and records exact Git checkpoints.

Integrated source `6acf2d6` adds reviewed SourceMap live fields/group identity
and direct PJRT client/device bindings to the previous checkpoint. Workspace
gates pass: 582 tests, 65 summaries,
strict Clippy/formatting and 148 unchanged source hashes. The guarded index
retains all 132 Rust files, 445 indexed files and 8,790 nodes; MCP found zero
cycles/excluded paths and thirty-one exact contexts, retaining the documented
Effect dispatch boundary. Receipt:
`.gitnexus/rust-jax/leader-source-native-integrated-gates-verified-20261213.json`.

The user resolved Q-04 to Windows CPU directly and Q-06 to diagnostic process
termination on 2026-12-13. No current native integration task is waiting for
those answers. Low-level C fixture acceptance is distinct from Python-wrapper
translation or a real CPU artifact; those remain unfinished.

Semantic review found DeviceGrid cases absent from those tests. Root reopened
the two initial ring functions to active, then verified an independent
35-node closure excluding every ring function. After repair, independent
reviews and fresh combined gates, root verified a separate six-function
84-node closure. Current canonical state is
**327 deactive nodes / 309 deactive edges**. Latest receipt:
`.degraph/mesh-topology-completion-20261213-verified.json`; prior receipts:
`.degraph/mesh-compat-reopen-20261213-verified.json` and
`.degraph/foundation-safe-20261213-verified.json`.
Store/EqualStore, `_original_func`, `pprint_bytes` and four constant tables
are closed, together with the six exact mesh-function subtrees. Public mesh
dispatch/assignment/native frontiers and the remaining port stay active.
The unlocalized earlier LRU test failure is recorded separately; passing
reruns do not erase it, and no LRU node is included in this closure.
The old ten-root foundation request is cancelled and must not run.
Credits were replenished; the earlier credit failure is not a current blocker.

## Earlier dispatch snapshots

Dispatch after the historical 458-test core/util checkpoint:

- `helper_graph_gate_prepare` implements `PyArgs` in `.worktrees/util-pyargs`,
  preserving mutable dictionary aliases, protocol failures, and phase-specific
  iterator exhaustion. The property/decorator frontier remains explicit.
- `util_names_axis` researches host device grids and assignment arrays in
  `mesh_utils.py`. It must distinguish external NumPy operations from traced
  `jax.numpy`, and report unresolved handling before implementation.
- `jaxpr_traversal_review` reviews `_get_prime_factors` in
  `.worktrees/mesh-prime-factors`, candidate `72015fe` including root wiring.
  Six focused tests pass; this helper has no NumPy operations.

Primitive `0f6f57b` and its independent acceptance are integrated as `40baafd`
and `8b24367`. Traversal, util names/axis, and generic abstract-effect wrappers
are also integrated through `14c2432`, with their independent corrections and
acceptance. Bind/tracing/callback initialization remains active. The restored
candidate passed 44 focused tests; the earlier uncommitted identity regression
was excluded. Draft tracking: https://github.com/minhhhduc/jax/pull/1.

The latest graph transaction adds 40 nodes across eleven exact roots,
bringing the working graph to 200 deactive nodes. Whole Primitive,
GenericEffect/dataclass, Store/EqualStore/property, and unfinished callers
remain active.

All three use GPT-5.6 Luna with high reasoning. The primary Rust index is
current for the integrated source at `14c2432`; branch-only work is excluded.

Latest integrated checkpoint: **458 passing tests across 51 result summaries**,
formatting, and strict workspace Clippy. Receipt:
`.gitnexus/rust-jax/leader-workspace-core-util-integrated-summary-20261212.json`.
The guarded index at `14c2432` retained 336 files and 7,007 nodes. Local MCP
verified all 88 Rust files, eleven exact function contexts, zero cycles and
excluded paths, and unchanged upstream/reference checksums. GenericEffect
resolves to its exact type UID, but its incoming calls remain a lower bound
because `Effect` has nine implementations; this is not complete dispatch proof.
Receipt: `.gitnexus/rust-jax/leader-core-util-integrated-gates-verified-20261212.json`.

Historical production work at that checkpoint:

- Latest user steering is recorded as requirement R-19: unresolved handling,
  explicitly including NumPy imports, is escalated to the user before choosing
  a solution. All three live workers received this instruction. Dependent
  slices wait; established and independent work continues.
- The user resolved NumPy scope in R-20: do not port external NumPy; Rust JAX
  is independent of it and `jax.numpy` remains fully required. The earlier
  NumPy-wide alternatives are superseded. Individual unresolved operations
  still need investigation and a user question before choosing their handling.
- Root explicitly dispatched each current worker into its assigned worktree.
  Earlier completed assignments are historical, not assumed still running.
- Native device fixes through `cdbf12f` have independent bounded technical
  acceptance: array validation, all 82 field-offset probes, zero/null and
  getter error-order cases, provider status validation, ownership, and cache
  guard scopes. Q-06 still prevents integration; this is not backend acceptance.
- The Primitive implementation contract is complete as a research handoff,
  including callback replacement, trace dependencies, and decorator forms;
  no placeholder Primitive execution is authorized.
- The native/core ownership audit is complete as a research handoff. It
  preserves core bounds and records the concrete evidence needed for native
  array/client integration rather than adding unsupported unsafe guarantees.
- Native client fix `10ae143` passed technical re-review, but the missing
  callback-error-factory policy still awaits the user's answer and is not
  accepted for integration.
- Earlier accepted core identity/provider, native attributes, and DebugInfo
  fixes are integrated. Store/EqualStore and its accepted context fix are
  also integrated. Auxiliary merge, constructor corrections, marker identity,
  and Frame summaries have passed independent reviews and root integration
  checks. The native client slice remains unintegrated behind its policy gate.
- PJRT initialization and the final ordered-set second-probe regression now
  have independent bounded acceptance. The central IR contract is complete
  as a source research handoff; its implementation nodes remain active.
- The axis/name completion review is accepted and its three-root mutation is
  complete. Root independently verified all 13 new and 106 retained node IDs,
  every edge-state rule, active crossings/parent, and unchanged reference hash.
- Nested build-cache ignoring and the plugin-initialization contract are
  complete as bounded preparation. The contract distinguishes the low-level
  ABI call from the preserved native registry and compatibility policy.
- Axis/name helpers and primitive index diagnostics have bounded independent
  acceptance; the exact three helper subtrees are included in the 119 verified
  deactive nodes below, with their callers still active.
- Loader round 3 has independent acceptance: closed-state guards, exact handle
  ownership, real fixture retry/unload, and the expected E0502 borrow failure.
  Root's latest full-workspace test run exited zero with MinGW C fixtures;
  `.gitnexus/rust-jax/leader-workspace-native-test-20261211.log` records it.
- The final MSYS DWORD/signal fix, UUID, and ResultStore scoped fixes have
  independent acceptance; their remaining cross-target/provider limits stay active.

The latest canonical working state is 135 deactive / 285,399 active nodes,
114 deactive / 355,033 active edges, revision
`b7a28e2d765db6def1206f49cdf41986e5a237eb11ee44ac0e3b950b0f477f8e`.
The latest transaction adds only 14 `Scope`/`Transform`/`new_name_stack` nodes
and retains the prior 121. NameStack's dataclass decorator and enclosing class,
native source-info context, Store candidates, active crossings, `OrderedSet`,
and all branch-only work remain active. Receipt:
`.degraph/name-stack-deactivation-20261212.json`.

| Status | Agent/owner | Scope and where to observe |
| --- | --- | --- |
| In progress | Root leader | Triage, shared integration decisions, and dispatch. Observe the [master plan](../superpowers/plans/2026-12-10-full-jax-port.md), [queue](work-queue.md), and [canonical decorator/macro map](decorator-macro-map.md). |
| Pending user decision | Q-06 / native client | `work/pjrt-native`: technical review passed through `cdbf12f`; undefined callback-factory policy remains pending. |
| Research complete | Primitive contract | Primary contract: callback, trace, and decorator implementation handoff; no evaluator claimed. |
| Research complete | Native/core ownership audit | Primary contract: source-backed ownership/thread requirements before Array integration. |
| Bounded review complete | Axis and loader reviewers | Accepted axis/index diagnostics and loader round 3; broader core/native capabilities stay active. |
| Bounded review complete | `review_pjrt_error` | Accepted native error transport and 25 focused jaxlib tests/doc checks; no real backend claim. |
| Bounded review complete | CI authors/reviewers | MSYS round 4, ResultStore round 3, and UUID NTSTATUS fixes accepted; cross-target/native locale limits remain active. |
| Bounded graph verified | Root leader | 135 completion IDs verified; unimplemented parents, callers, and native capabilities remain active. |

Completed bounded artifacts are recorded in the history and verification
sections below, not as current agent assignments.

The latest integrated Store checkpoint passed **372 tests across 42 result
summaries**, workspace formatting, and strict workspace Clippy. Receipt:
`.gitnexus/rust-jax/leader-workspace-stores-integrated-summary-20261212.json`.
The guarded primary-checkout Rust refresh at `485ed6f` passed with 277 files
and 6,072 nodes, unchanged upstream checksums, zero cycles/excluded paths,
and resolved requested symbol identities. Receipt:
`.gitnexus/rust-jax/leader-stores-integrated-gates-verified-20261212.json`.
Branch-only client, constructor, and NameStack work is intentionally absent.

The auxiliary merge, final constructor fixes, Store sentinel fix, and Frame
summaries are now integrated. Checkpoint `bd20619` passed **412 tests across
45 result summaries**, workspace formatting, and strict workspace Clippy.
Receipt: `.gitnexus/rust-jax/leader-workspace-constructors-marker-frame-summary-20261212.json`.
The primary Rust index is stale after these source changes; a new guarded
refresh is required before completion-state updates. The client policy remains
pending. These bounded checks do not establish whole-project completion.

The next accepted effects projections, last-use mapping, and dead-variable
cleanup are integrated through `e6dcbbf`. The current workspace passed
**426 tests across 46 result summaries**, formatting, and strict Clippy.
Receipt: `.gitnexus/rust-jax/leader-workspace-effects-last-use-cleanup-summary-20261212.json`.
The subsequent guarded index at `75ce458` retained 310 files and 6,610 nodes.
Local MCP verified all 83 Rust files, zero excluded paths/cycles, and five
requested symbol identities, with upstream and canonical graph checksums
unchanged. Receipt:
`.gitnexus/rust-jax/leader-latest-checkpoint-gates-verified-20261212.json`.

The current pre-review snapshot passed 329 tests across 38 result summaries,
workspace formatting, and strict workspace Clippy for libraries/tests/binaries.
The guarded index refresh retained 243 files, 5,396 nodes, and 8,991 edges with
unchanged upstream checksums. This is evidence for the frozen snapshot, not
acceptance of open semantic review findings. Receipts:
`.gitnexus/rust-jax/leader-workspace-error-ordered-summary-20261212.json` and
`.gitnexus/rust-jax/analyze-rust-guard-error-ordered-20261212.json`.

The subsequent checkpoint passed 337 tests across 39 result summaries,
workspace formatting, and strict workspace Clippy. Git commit `94f1982`
records 274 audited project files, and root verified both `main` and
`work/jax-0.12.1-port` at that exact commit on the private
[`minhhhduc/jax`](https://github.com/minhhhduc/jax) remote. The primary checkout
now uses the port integration branch. No `/jax/`, graph/index, build output,
or linked worktree content is tracked. See [git-worktrees](git-worktrees.md)
for ownership and integration rules. Evidence:
`.gitnexus/rust-jax/leader-workspace-plugin-checkpoint-summary-20261212.json`.

## Earlier checkpoints and connection recovery

These assignments replace unloaded agents from the previous execution session.
Root checked the live collaboration registry before redispatching; no earlier
worker was still running. Assignment rows describe this observation only.

The resumed local MCP reports working revision
`d4bc23712f71dbd2fda76195657c721e070d02b8cce8d99e787cc5d03e126d6e`:
285,523 active and 11 deactive nodes; 355,137 active and 10 deactive edges.
Only the verified compilation-cache-interface subtree is deactive; its 12
crossing edges remain active. Evidence:
`.degraph/cache-interface-canonical-deactivation-20261211.json`.
The historical mutation receipt reports a different revision token. Root
re-read the persisted graph and verified the exact same 11 deactive IDs,
10 deactive edges, 12 active crossing edges, and unchanged reference SHA;
see `.degraph/leader-resume-state-verification-20261211.json`. Do not reuse
the historical token as the expected revision for a new mutation.
The all-active counts below describe the initial import, not current progress.
The Rust GitNexus index predates the typing/core/config/dtype changes and needs
a guarded refresh after implementation settles before a current review claim.

Root rechecked the direct MCP connections after resuming: GitNexus exposes
unrelated repositories, and depgraph exposes the separate default-store
all-active graph. Use the project-local MCP helpers for this project's graphs;
matching graph names do not imply matching stores or revisions.

## Resumed implementation and verification

The eight util sequence helpers and dtype LUB cache have author handoffs and
independent fix reviews. The frozen integration snapshot passed 234 tests
across 24 targets, `cargo fmt --all -- --check`, and
`cargo clippy --lib --tests -- -D warnings`. Logs and source hashes are under
`.gitnexus/rust-jax/leader-*20261211*`.

The guarded Rust refresh indexed 162 files, 3,082 nodes, and 6,026 edges.
The graph check found zero cycles and zero indexed files under `/jax/`;
the upstream metadata/database checksums were unchanged. Static graph
limitations and truncated flow enumeration remain recorded in the index log.
Subsequent core fixes and new translations require a later global refresh.

Root authorized only the 53 owned nodes of the eight reviewed util helpers
for deactivation. The sequential local MCP mutation is complete and independently
verified against the persisted graph: 64 deactive / 285,470 active nodes and
55 deactive / 355,092 active edges, revision
`b79d411a5a1fa9b55651287ff11586b83ac7a41181b16595b9c38ee5afb656c4`.
The original 11 cache-interface nodes were retained; no other node was
deactivated. All 24 util crossing edges, the util file parent, and untranslated
callers remain active. Util implementation/macro/test/wiring hashes matched
the verified snapshot, and the reference checksum remained unchanged.
Evidence: `.degraph/util-sequences-canonical-deactivation-20261211.json` and
`.degraph/util-sequences-canonical-mutation-response-20261211.log`.
The earlier 11-node-only counts above are historical.

Next dispatched work is `core_shape_fix` round 2, the pure
`check_jaxlib_version` gate (`native_version_gate`), and the standalone CI MSYS
path converter (`ci_msys_paths`). These do not select a native platform or
resolve the pending PyTree integration choice.

There are **no three-translator batch claims**. Hardware and sourcemap are in
review/partial handoff, while deprecations has focused-green evidence with
broader warning-provider parity still active; independent source translation
may continue under the confirmed semantics below.

Worker-question routing is explicit: workers send questions to root first. Root
resolves source/spec behavior and established technical decisions; only a
genuinely undecidable product or semantic choice is escalated to the user.
Independent, clearly defined work continues while a dependent question is
resolved.

## Canonical graph dispatch reference

The exact-checkout canonical artifacts are retained at
`.degraph/canonical-full-reference-20261210.json` and
`.degraph/canonical-full-origin-manifest-20261210.json`. The connected MCP
store initially contained the fresh all-active graphs
`jax-v0-12-1-full-reference-20261211` and
`jax-v0-12-1-full-working-20261211`; the verification receipt is
`.degraph/canonical-full-graph-verification-20261211.json` (285,534 nodes,
355,147 edges, zero dangling references, and zero source-hash mismatches).
The connected store was `C:/Users/Admin/.depgraph`, while the project-local
helper explicitly uses `D:/work/projects/rust-jax/.degraph`; therefore the
earlier local-helper `GRAPH_NOT_FOUND` results were a store mismatch. On
2026-12-11 the existing strict canonical serialization was imported through
the local helper into the same NEW names. Both local `get_graph_info` calls
now report source `D:/work/projects/rust-jax`, revision
`1b023c38462339b73882e2563159e44a09e4212176c07bad04a3925a7fbb9e00`, with
285,534 active nodes and 355,147 active edges. The working graph is the
dispatch candidate; do not deactivate nodes from this snapshot in a worker
task. Full store evidence is
`.degraph/canonical-store-location-verification-20261211.json`.

Canonical source-node IDs for the active bounded slices are:

- `file:jax/jax/_src/clusters/ompi_cluster.py`
- `file:jax/jax/_src/dtypes.py`

When the local helper store exposes the working graph, use requests of this
shape (with the exact graph revision returned by `get_graph_info`):

```json
[{"name":"get_graph_info","arguments":{"graph":"jax-v0-12-1-full-working-20261211"}},
 {"name":"get_node","arguments":{"graph":"jax-v0-12-1-full-working-20261211","node_id":"file:jax/jax/_src/clusters/ompi_cluster.py","source_limit":240}},
 {"name":"get_edges","arguments":{"graph":"jax-v0-12-1-full-working-20261211","node_id":"file:jax/jax/_src/clusters/ompi_cluster.py","direction":"both","limit":50}},
 {"name":"get_node","arguments":{"graph":"jax-v0-12-1-full-working-20261211","node_id":"file:jax/jax/_src/dtypes.py","source_limit":240}},
 {"name":"get_edges","arguments":{"graph":"jax-v0-12-1-full-working-20261211","node_id":"file:jax/jax/_src/dtypes.py","direction":"both","limit":50}}]
```

The local-helper navigation request was rerun after repair. It returned
source chunks and active ownership/AST edges for both bounded file nodes, so
these examples are now local-helper evidence. Preserve the connected and
legacy graph stores as separate references; do not infer equivalence from
matching names alone.

## Completed versus incomplete

Completed documentation/coordination artifacts:

- [Full-scope queue](work-queue.md) and [machine queue](work-queue.json):
  1,281 inventory references and 1,278 canonical tasks.
- [Decorator/macro map](decorator-macro-map.md): existing Rust macros are
  source-verified; missing attribute macros remain explicitly unsupported.
- [Full-port plan](../superpowers/plans/2026-12-10-full-jax-port.md) and
  worker prompts document ownership, escalation, and verification rules.

Completed bounded fix loop:

- `tests/path_test.rs` helper/runtime assertion fixes passed 36 tests, format,
  and Clippy according to the worker report. This is scoped evidence only.
- Independent bounded re-review of only the `FsPath` helper and local-path
  runtime assertion found no remaining finding; `cargo test --test path_test`
  passed 7/7 and `cargo clippy --test path_test -- -D warnings` passed.
- The hardware implementation/test files are wired through `src/_src/mod.rs`;
  Windows-host focused testing passes 9/9, but Linux execution is unverified.

Incomplete or blocked:

- Source translation does not wait for a native platform gate. Native C/C++
  remains unchanged; native-only provider details stay explicit and bounded.
- The project is not complete. Scoped foundation evidence does not deactivate
  the full connected graph.
- Hardware now compiles after the owner renamed the shadowing binding and
  replaced the hand-rolled statvfs ABI with `libc::statvfs`; `libc 0.2.191` is
  wired as a Unix-only target dependency. Windows-host focused hardware tests
  pass 9/9 and Clippy passes, but Linux execution and `/dev/shm` statvfs remain
  unverified on the available targets.
- Independent source review flagged four follow-up parity items for the
  hardware owner: Linux execution and `/dev/shm` statvfs behavior remain
  unverified; on non-Unix targets where `/dev/shm` exists, the adapter returns
  zero instead of using source `os.statvfs`; sorted PCI paths may alter
  Python's last-recognized TPU version when multiple generations are visible;
  and direct stderr logging needs comparison with the project's logging
  contract.
- Deprecations bounded behavior is now green (13/13, Clippy), including shared
  Python repr escaping, typed `KeyError` lookup failures, arbitrary class
  factories, callsite/module/once warning filters, error promotion, callback
  capture, category-aware UserWarning delivery, and default stderr delivery. Remaining active parity work is full
  Python warnings-stack/module integration and translated caller/provider
  coverage; no whole deprecation subtree completion is claimed.
- Remaining warning-provider gap is concrete: registry/default filters now have
  callsite identity, module/once scopes, callback capture, and stderr fallback,
  but there is no translated Python warnings filter table/stack traversal yet.
  `lru_cache` currently exposes an injectable string warning sink; its owner
  should route oversized-value warnings through
  `deprecations::warn_with_category(message, "UserWarning", 1)` and map
  provider promotion into `LruCacheError`, so they are not isolated from the
  deprecation/warnings contract.

## Confirmed user decisions

- Use a fresh partition parse from the pinned JAX 0.12.1 checkout.
- Preserve native C/C++ unchanged; there is no separate native-port project or
  platform gate for translating Python behavior. Native end-to-end claims still
  require a concrete adapter/provider contract.
- Preserve all JAX semantics, including Python integer precision/sentinels,
  errors, logging, caching, decorators, and transformation composition.
- Decorator map lookup is mandatory. When source/spec behavior is clear, the
  worker is authorized to implement the equivalent Rust macro forms and update
  the map after review. Ask the user only for genuine semantic ambiguity.

## Current bounded integration/review handoff

- Clusters current slice: `jax/jax/_src/clusters/cluster.py` and
  `slurm_cluster.py` map to `src/_src/clusters`; focused tests are
  `tests/cluster_test.rs` and `tests/slurm_cluster_test.rs`. The ordered
  registry, injected environment context, BigInt Slurm values, Python modulo,
  selected-provider quirk, and explicit cloud-TPU/other-provider frontiers are
  covered. Current Unicode fix-round focused checks pass: cluster/Slurm 16
  tests and effects hardening 16 tests. The adjacent mathematical `Nd` sets,
  non-BMP Adlam, and invalid superscript regression are covered.
  `cargo clippy --all-targets -- -D warnings` and
  `cargo fmt --all -- --check` pass. The P1 distributed-initializer consumer
  remains an explicit active frontier; this slice made no shared custom_api or
  distributed changes.

- Version source: `jax/jax/version.py` -> `src/version.rs`; focused translated
  test: `tests/version_test.rs`. The root export is `src/lib.rs::version`.
  Eight focused tests, all-target tests, all-target Clippy, and workspace
  formatting pass. Review remains active for source-equivalent local-date
  behavior on unsupported operating-system families.
- Deprecation source: `jax/jax/_src/deprecations.py` ->
  `src/_src/deprecations.rs`; focused test: `tests/deprecation_test.rs`.
  Thirteen focused tests and Clippy pass, but graph/source remains active for
  full Python warnings-stack/module integration and translated caller/provider
  coverage.

- Connected graph node: `file:jax/_src/deprecations.py`, active, 10 owned
  children; retain the active state until source/test/review evidence exists.
- The worker returned an implementation and two bounded fix rounds are
  focused-green; keep the graph node active for remaining warning-provider
  parity rather than treating queue tests as whole-subtree completion.
- Implement `DeprecationState`, registry operations (`register`, `unregister`,
  `accelerate`, `is_accelerated`), `warn`, and deprecated-attribute lookup with
  source-equivalent messages, warning/error escalation, and custom error-class
  behavior. Preserve the eagerly registered IDs at the bottom of the source.
- Test module lookup (`x`, `y`, `z`, unknown `w`), registration lifecycle,
  warning before acceleration, and error after acceleration. Inspect
  `jax/jax/_src/internal_test_util/deprecation_module.py` as a caller fixture;
  do not edit it in this bounded task.
- Use the existing crate conventions and source-defined semantics. If a truly
  indeterminate dynamic-value representation is encountered, report that exact
  symbol and dependent slice; do not simplify the behavior.

Workers block only the dependent slice and report exact source symbols,
options, and tradeoffs until the coordinator receives an answer.

## Where to observe state

- Current Rust implementation: [src/_src](../../src/_src), [tests](../../tests).
- Scope/path allocation: [work-queue.md](work-queue.md) and
  [work-queue.json](work-queue.json).
- Decorator lookup before any decorator-bearing translation:
  [decorator-macro-map.md](decorator-macro-map.md).
- Per-file provider questions: [foundation-frontier.md](contracts/foundation-frontier.md).
- Decisions and acceptance gates: [full-port plan](../superpowers/plans/2026-12-10-full-jax-port.md)
  and [requirements](../requirements.md).

## Verification limits and graph mismatch

### GitNexus isolation incident (resolved for the Rust review index)

The 2026-12-10 Rust refresh was invoked without `GITNEXUS_STORAGE_PATH`, so
`--name rust-jax` registered the index at the flat root instead of the required
nested slot. On 2026-12-11 the guarded wrapper
`.agent/skills/review-rust-jax/scripts/analyze-rust.ps1` rebuilt the isolated
Rust index with explicit `GITNEXUS_HOME=D:/work/projects/rust-jax/.gitnexus`
and `GITNEXUS_STORAGE_PATH=D:/work/projects/rust-jax/.gitnexus/rust-jax`.
The guard passed with 111 files, 2,005 nodes, 4,187 edges, full content
retention, and unchanged upstream root hashes. Its receipt is
`.gitnexus/rust-jax/analyze-rust-guard.last.json`; the local helper reports
`rust-jax` and `jax` as separate repositories. The connected GitNexus MCP
registry remains unrelated and is not used as Rust-index evidence.

- The worker reports 36 focused tests, formatting, and Clippy passing after the
  path fixes. No broader fresh suite is claimed here.
- Fresh hardware checks after the Unix `libc` integration: `cargo test
  --test hardware_utils_test` passed 9/9 on Windows and
  `cargo clippy --test hardware_utils_test -- -D warnings` passed. Linux-only
  statvfs behavior is untested because no Linux target is installed.
- Fresh deprecation checks: `cargo test --test deprecation_test` passed 13/13,
  `cargo clippy --test deprecation_test -- -D warnings` passed, and owned
  files format cleanly. The round-2 re-review fixes add Python repr controls,
  typed `KeyError`, callsite/module/once warning identity, BigInt stacklevels,
  category-aware UserWarning delivery, and default stderr delivery. Full
  warning-provider parity remains active.
- Fresh sourcemap checks: `cargo test --test sourcemap_test` passed 7/7 and
  `cargo clippy --test sourcemap_test -- -D warnings` passed; `serde_json`
  arbitrary-precision support is enabled.
- The nine currently implemented focused test targets pass 84 tests (10
  compilation-cache, 13 deprecations, 8 frozen-dict, 9 hardware, 11
  monitoring, 7 path, 7 sourcemap, 8 version, 12 LRU). Latest `cargo test
  --all-targets`, all-target Clippy with `-D warnings`, and workspace formatting
  pass. This is scoped Rust evidence, not whole-tree JAX parity.
  This is scoped Rust evidence, not whole-tree JAX parity.
- Next dispatch candidate (not ready until coordinator attaches the contract):
  `task:jax/_src/lru_cache.py` -> `src/_src/lru_cache.rs`, graph node
  `file:jax/_src/lru_cache.py` at revision
  `d32387024b864c148a0f9f0f949e966c8ee6321d3d9b0bbdcfe5895bc6c0da77`, with
  focused consumer `tests/lru_cache_test.rs`. Its foundation contract requires
  read-only use of `CacheInterface`/`Path`, exact on-disk suffix/atime and
  eviction behavior, and an explicit file-lock timeout/error provider; queue
  status remains `needs-contract`/`contract_status: not-attached`.
- Rust GitNexus was freshly rebuilt at 2026-12-10T18:18:39Z with
  `--skip-git --index-only --skip-fts --skip-skills --skip-agents-md --force`:
  2,005 nodes, 4,187 edges, 100 clusters, and 165 flows. The isolated Rust
  index excludes `/jax/`; its FTS extension is intentionally unavailable and
  `lastCommit` is empty because this checkout has no `.git`. Structural index
  evidence does not imply semantic parity or graph deactivation. The guarded
  receipt and local-helper verification are the authority for this Rust index.
- Verified source/target SHA-256 pairs for the current bounded slice:
  `jax/jax/_src/deprecations.py`
  `4CAB42DF9081BFA4B8DBBA95550437487C006C50EE6024479310DC1C50FF9DDA` ->
  `src/_src/deprecations.rs`
  `4C9CE312891C3FF7B7EC6B6B0F50BABEA4251EC19E8A15DAD8DF831728D9CC43`,
  `jax/jax/_src/sourcemap.py`
  `F4EE87027A22ADC032C0FF0215B93730E9FE4987DEA61FEAAE067411EE0683CB` ->
  `src/_src/sourcemap.rs`
  `129B16A425CDE38D98307CFCED6D9413BEF01145F6C9F9E649678B2B791A19E2`,
  `jax/jax/_src/hardware_utils.py`
  `BBDE2095D79C06BAAD920E927A29A084C09A36B5FC2925D945891D7B1E0AF5CC` ->
  `src/_src/hardware_utils.rs`
  `348ABD36154C7FB458F686F712175E16518206A86382ABBD075B15AD3EAD0794`,
  and `jax/jax/version.py`
  `F02039BFBAEACD9F8DB8522F00EF5B805E1AC48A74DADFEEBE867DEBE6745734` ->
  `src/version.rs`
  `65A6142773CB3EACD3A62FA94524927C92810D1725C1D1968A7FC111B32FEFB5`.
- Version review found one active portability concern: the `cfg(not(any(unix,
  windows)))` local-date path falls back to UTC, which can silently diverge
  from Python `datetime.date.fromtimestamp` local-time semantics. Keep the
  version graph/source active until the owner supplies a source-equivalent
  adapter or an explicit unsupported-target contract.
- The legacy connected depgraph `jax` remains a separate all-active graph at
  `D:/work/projects/rust-jax/jax` with 279,857 nodes and 478,850 edges; it is
  not the exact-release full-scope authority. The verified exact-checkout
  reference/working graphs are the dated names in the project-local `.degraph`
  store, with provenance in
  `.degraph/canonical-store-location-verification-20261211.json`.
- No graph state, source inventory status, or implementation completion state
  is changed by this log. Module/dependency exports are shared integration
  edits; hardware and deprecations remain active pending parity review.
