# Translation progress

Baseline: JAX 0.12.1 / `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.

Status snapshot: **2026-12-13**, resumed execution. Overall status: **IN PROGRESS**;
there is no whole-project completion claim.

## Current state

Current integrated source checkpoint: `bbec9417af2be452569486d9f992b62cbbcef527`.
The workspace passes **653 tests across 72 result summaries**, strict workspace
Clippy and formatting. All **156 hashed source paths** remained unchanged
through verification. The isolated Rust index covers **140 Rust files**,
495 indexed files and 9,343 nodes; bounded structural queries found zero
cycles and excluded paths, with upstream evidence preserved. Receipt:
`.gitnexus/rust-jax/leader-axis-macros-warning-integrated-gates-verified-20261213.json`.

The canonical working graph currently has **332 deactive / 285,534 total
nodes (0.116%)** and 311 deactive edges. The transpose helper and physical
mesh subtrees were reopened after discovering integer-formatting error
differences; their candidate fixes are not counted as verified completion.
Receipt: `.degraph/mesh-physical-int-format-reopen-20261213-verified.json`.
This ratio measures verified graph nodes, not effort or functional coverage.
Hardware integration and independent checks of new Primitive callback and
mesh-formatting commits are running in separate worktrees. A real CPU backend
and the full translation remain incomplete.

## Earlier checkpoint evidence

Earlier integrated source checkpoint: `85436b3c9ee8a5e2479454a02ceadcc37b2ba7e5`.
The workspace passes **643 tests across 70 result summaries**, formatting and
strict workspace Clippy. All **153 hashed source paths** match before and
after verification. Reviewed SourceMap generator state/error order, optional
VLQ EOF and the shared dataclass mapping are integrated, along with the two
mesh preference/generation helpers and their provider-order/diagnostic fixes.
Direct PJRT client/device
bindings, callbacks and loader leases are also integrated under the confirmed
diagnostic-termination policy. Their Rust bindings and C fixtures are byte-identical to the
previously reviewed `work/pjrt-native` candidate; C fixtures establish bounded
ABI/ownership behavior, not a real CPU backend.
Receipt:
`.gitnexus/rust-jax/leader-workspace-mesh-json-integrated-summary-20261213.json`.

The guarded Rust index contains all **137 Rust files**, 482 indexed files and
9,233 nodes. Local MCP gates report zero cycles/excluded paths and thirty-nine
exact helper/proc-macro contexts. GenericEffect incoming calls remain a lower
bound across nine Effect implementations. Upstream index/reference checksums
are preserved. Receipt:
`.gitnexus/rust-jax/leader-mesh-json-integrated-gates-verified-20261213.json`.
These structural checks do not establish absence of semantic findings.

Reviewed JSON parser/formatter corrections, UTF-16 cross-view equality, hash
invariants, split-axis torus orchestration and transpose are integrated. Unsplit
torus metadata/traversal fixes and axis-size conversion remain in progress.
Obsolete secondary Cargo outputs
were removed: 27 directories totaling 27,563,627,598 bytes; source, refs and
canonical evidence stores remain. See [cleanup receipt](reviews/cleanup-results-20261213.md).

Further review of the earlier `d667560` snapshot found DeviceGrid axis-zero
length, inferred reshape and exact error-boundary defects. Root reopened the
two initial ring-function subtrees (17 nodes) to active, retaining the prime
helper and constants. Receipt:
`.degraph/mesh-compat-reopen-20261213-verified.json`. The provisional ten-root
foundation request was cancelled and must not run. The compatibility fixes
are now reviewed and integrated; any new closure requires its own frozen gate.

Root then closed only eight independently verified roots: Store, EqualStore,
`_original_func`, `pprint_bytes` and four literal v5 order tables. The exact
35-node union excludes every affected ring function. All persisted node/edge
states and the unchanged reference were checked against frozen prior IDs.
Receipt: `.degraph/foundation-safe-20261213-verified.json`; scope:
[foundation gate](reviews/foundation-safe-completion-20261213.review.md).

After compatibility repair, independent reviews and the new combined gates,
root closed only six mesh-function subtrees: the two initial ring handlers,
v5e/v5p handlers, `_get_physical_tpu_mesh` and `_7x_create_device_mesh`.
The 84-node union has 27 crossing edges. The controller self-test and all six
MCP operations passed; every persisted node/edge and the immutable reference
were verified. Receipt: `.degraph/mesh-topology-completion-20261213-verified.json`;
scope: [mesh gate](reviews/mesh-topology-completion-20261213.review.md).

Root subsequently closed only the two reviewed assignment helper subtrees,
adding 24 nodes with six crossing edges. Both MCP mutations and the complete
persisted node/edge verification passed, preserving the immutable reference.
Receipt: `.degraph/mesh-assignment-completion-20261213-verified.json`;
scope: [assignment gate](reviews/mesh-assignment-completion-20261213.review.md).

Root then closed only the transpose table and helper: nine nodes and five
crossing edges, with all persisted node/edge states and the immutable reference
verified. Receipt: .degraph/mesh-transpose-completion-20261213-verified.json.

Latest verified canonical state: **360 deactive / 285,174 active nodes** and
**339 deactive / 354,808 active edges**, revision
`24492c314a060e8e8feff93fb4e45fc40452ba11264bbdce277d5d69e16c2ad5`.
Working SHA-256:
`372be7a868a3810955d71f0c311cc185da8abaf21d75a1a1f39f3e331863c22f`.
Public mesh dispatch, general assignment, hybrid/process/slice assembly,
native providers and the broad source remainder stay active.

Current workers fix unsplit torus live metadata/traversals and axis-size
conversion, with independent reviews. The earlier unlocalized LRU incident
remains unresolved despite passing reruns; its subtree stays active. Reviewed
SourceMap JSON/value/hash and line-exhaustion slices are integrated; broader
constructor/classmethod/provider/source-mapper semantics remain active. The
shared warning-handler lock fix is integrated. See the recorded reviews rather
than treating passing structural checks as semantic completion.
R-21 still
selects ndarray; external NumPy is not ported and `jax.numpy` remains required.
Miri, real native backend execution and a Python-free clean-host build are
not established by the current checks. The user has now resolved Q-04 to
Windows CPU directly and Q-06 to diagnostic process termination. The user
subsequently specified GCC/G++ (MSYS2 MinGW), no Visual Studio installation,
and unchanged native C/C++/headers/build files. JAX remains clean at the pinned
commit; selected cached PJRT C/C++/header/build/export files match the verified
XLA archive byte-for-byte, and no native overlay was applied. Receipt:
`.gitnexus/native-source-immutability-20261213.json`. A real Windows CPU artifact
still has to be built and exercised without Python; unsupported GNU/native
compatibility requires a concrete report before a workaround is chosen.

The following checkpoint descriptions are historical evidence, not the current
source or index status.

Earlier live work included `PyArgs` implementation, NumPy host-array contract research,
and independent review of the NumPy-free prime-factor helper; see `dispatch.md`.
Primitive state, Jaxpr traversal, util names/axis, and generic abstract-effect
wrappers are integrated through `14c2432`. The current source checkpoint passes
**458 tests across 51 result summaries**, formatting, and strict workspace
Clippy. The isolated index covers all 88 Rust files and 103 hashed source
paths, with 336 files and 7,007 nodes. Eleven function contexts are exact;
GenericEffect's type UID is resolved but dynamic incoming calls through the
nine `Effect` implementations remain a documented analysis boundary.
Receipts: `.gitnexus/rust-jax/leader-workspace-core-util-integrated-summary-20261212.json`
and `.gitnexus/rust-jax/leader-core-util-integrated-gates-verified-20261212.json`.
This does not imply native policy acceptance or a finished Primitive evaluator.

Earlier verified canonical state before the mesh transaction:
**200 deactive / 285,334 active nodes**, and **174 deactive / 354,973 active
edges**, revision
`157c235d6484cce3f9a81b56eac122ab7dfef973db445ec1f424ad3fe52d9c29`.
The latest transaction adds 40 reviewed nodes under eleven Primitive-state,
traversal, util-name/axis, and generic-wrapper roots, retaining all prior 160.
Root verified every persisted node/edge state, eleven successful MCP mutations,
the unchanged reference/upstream checksums, all 103 source hashes, and the
source-current isolated Rust index. Whole Primitive and GenericEffect remain
active; only the exact reviewed helper subtrees were changed.
At that earlier checkpoint Store/EqualStore were active because their property
macros were unimplemented; their later verified closure is recorded above.
`NameStack` and its dataclass decorator, native source-info context,
`OrderedSet`, callers, and other untranslated work also remain active.
Receipt: `.degraph/primitive-traversal-deactivation-20261212.json`.

The frozen CI snapshot passed **285 tests across 31 targets**, formatting,
and strict Clippy for libraries/tests/binaries. The guarded index refresh
recorded 200 files, 3,465 nodes, and 6,612 edges, with unchanged upstream
checksums. Current util/version code matched that snapshot before deactivation;
subsequent CI/native/axis edits require a later global refresh. Evidence:
`.gitnexus/rust-jax/leader-test-summary-ci-final-20261211.json` and
`.gitnexus/rust-jax/analyze-rust-guard-ci-final-20261211.json`.

The axis/name helpers and primitive index diagnostics have independent bounded
acceptance (21 util and 23 core-shape focused tests); their exact three helper
subtrees are now included in the 119 verified deactive nodes above. PJRT
ABI-prefix and loader round 3 reviews
also have bounded acceptance. The latest `cargo test --workspace` run with
the real MinGW C compiler exited zero; its log is
`.gitnexus/rust-jax/leader-workspace-native-test-20261211.log`.
Root counted **310 passing tests across 37 result summaries** in this run.
This includes C ABI fixtures, not a real PJRT backend. The subsequent guarded
index refresh retained 235 files, 5,137 nodes, and 8,504 edges with unchanged
upstream checksums. Local MCP verified zero cycles, zero `/jax/` files, all
nine requested core/util/native source and test paths, and both axis contexts.
The loader's struct/impl name needs exact-UID disambiguation. Evidence:
`.gitnexus/rust-jax/analyze-rust-guard-axis-native-20261211.json` and
`.gitnexus/rust-jax/leader-axis-native-gates-verified-20261211.json`.
Concurrent implementation requires another refresh before global acceptance.

The current frozen snapshot passed 329 tests across 38 result summaries,
workspace formatting, and strict workspace Clippy. A guarded refresh retained
243 files, 5,396 nodes, and 8,991 edges with unchanged upstream checksums;
current local MCP structural gates passed. Receipts are
`.gitnexus/rust-jax/leader-workspace-error-ordered-summary-20261212.json` and
`.gitnexus/rust-jax/analyze-rust-guard-error-ordered-20261212.json`.
The tests did not detect a subsequently confirmed ordered-collection P2:
the second insertion hash ran without the second equality probe. The fix is
assigned and its nodes remain active.

PJRT error transport now has independent bounded acceptance in
`reviews/pjrt-error-transport.review.md`: 25 jaxlib tests/doc checks, strict
focused Clippy, formatting, and warning-clean real C fixture compilation.
This does not complete a Python wrapper or a real backend.

The final ordered-set second-probe review has no remaining findings, including
the decisive membership/list-divergence assertion (33 focused util tests).
PJRT initialization also has bounded acceptance with five real fixture tests
and the expected compile-fail lifetime diagnostic. The next root checkpoint
passed 337 tests across 39 result summaries, workspace formatting, and strict
workspace Clippy. Commit `94f1982` and both remote checkpoint branches were
verified on private `minhhhduc/jax`; reference/analysis/build/worktree data is
excluded from Git.

The current handoff includes the technically reviewed native device branch,
the completed Primitive contract, and the completed native/core ownership
audit; see
`dispatch.md` and `git-worktrees.md`. The primary checkout uses
`work/jax-0.12.1-port` for reviewed integration. No branch implementation is
counted as integrated or complete before review and root checks. Nested build-cache
ignoring and the corrected plugin-initialization contract are complete as
bounded preparation. The CI UUID and
ResultStore fixes and the final MSYS DWORD/signal fix have independent
acceptance. Native backend execution, PyTree integration,
Unix runtime verification, and native locale decoding remain active.

| State | Owner | Actual work |
| --- | --- | --- |
| In progress | Root leader | Triage, shared integration decisions, and dispatch. |
| Pending user decision | Q-06 / native client | Device branch through `cdbf12f` has bounded technical acceptance; undefined callback-factory policy still prevents integration. |
| Research complete | Primitive contract | Callback/trace/registration handoff is recorded; implementation is not claimed. |
| Research complete | Native/core ownership audit | Source-backed thread/lifetime boundaries are recorded; no unsupported Send/Sync or array implementation was added. |
| Bounded review complete | Axis and loader reviewers | Axis ordering/index diagnostics and loader closed-state/ownership fixes accepted; no full-module or backend completion. |
| Bounded review complete | CI authors/reviewers | MSYS round 4, ResultStore round 3, and UUID NTSTATUS fixes accepted; remaining provider/Unix limits stay active. |
| Bounded graph verified | Root leader | 135 completion IDs verified; full-scope remaining work stays active. |

## Earlier checkpoints

Ordered/shared equation parameter mappings are integrated through `48c34c1`.
The latest workspace passed **428 tests across 46 result summaries**,
formatting, and strict Clippy; receipt:
`.gitnexus/rust-jax/leader-workspace-core-params-summary-20261212.json`.
The guarded index at `4b7e574` retained **313 files and 6,640 nodes**. Local
MCP verified all **83 Rust files**, five requested symbol identities, zero
cycles/excluded paths, and unchanged upstream and canonical graph checksums.
Receipt: `.gitnexus/rust-jax/leader-core-params-checkpoint-gates-verified-20261212.json`.
Later documentation-only changes do not invalidate those scoped source hashes.

The accepted eager/fallible effects projections, `last_used`, equation
identity, and dead-variable cleanup are integrated through `e6dcbbf`. The
combined checkpoint passed **426 tests across 46 result summaries**,
workspace formatting, and strict workspace Clippy; 98 source paths are hashed
in `.gitnexus/rust-jax/leader-workspace-effects-last-use-cleanup-summary-20261212.json`.
The subsequent guarded index at `75ce458` retained **310 files and 6,610
nodes**. Local MCP inspection verified all **83 Rust files**, no excluded
paths or cycles, and five requested symbol identities; upstream checksums and
the canonical graph/reference checksums stayed unchanged. Receipt:
`.gitnexus/rust-jax/leader-latest-checkpoint-gates-verified-20261212.json`.
The new helper/effects graph nodes remain active pending completion
audits; no global completion claim follows from the passing workspace.

The device contract is audited through byte 296 and requires shared client
ownership matching native PyDevice keepalive. The device branch's technical
fixes are under re-review; Q-06 is still pending. Primitive and native/core
thread-safety contracts record the next source-defined work and unresolved
integration boundaries without adding a fake execution path.

The accepted auxiliary merge, Jaxpr constructor corrections, Store marker fix,
and Frame slice are integrated through `bd20619`. The combined checkpoint
passed **412 tests across 45 result summaries**, workspace formatting, and
strict workspace Clippy; 97 source paths are hashed in
`.gitnexus/rust-jax/leader-workspace-constructors-marker-frame-summary-20261212.json`.
The new integrated source requires another guarded Rust index refresh before
current structural/completion claims. The earlier Store sentinel finding is
resolved by `8c2d74b` and its independent review `d293ad6`; its graph candidates
are still active pending the next completion audit.

The independently accepted NameStack slice is integrated through `e39bc4e`.
Its checkpoint passed **384 tests across 43 result summaries**, workspace
formatting, and strict workspace Clippy, with 95 source paths hashed in
`.gitnexus/rust-jax/leader-workspace-name-stack-integrated-summary-20261212.json`.
The subsequent guarded primary Rust refresh at `540672d` retained **285 files
and 6,193 nodes**, with unchanged upstream checksums. Local MCP verified zero
cycles/excluded paths, the three source-info source/test paths, and four exact
symbol identities. The same source snapshot supports the bounded 14-node
deactivation receipt above; inferred graph edges remain subject to source checks.
NameStack's general dataclass decorator macro and all native traceback/context
work remain active; bounded metadata behavior does not complete those gates.

PJRT client fix `10ae143` passed technical re-review, but its undefined
callback-error-factory abort policy remains an explicit user question under
R-19. The client slice is not integrated or marked complete while that
decision is pending. Independent work continues.

The accepted core identity/provider, DebugInfo, and native attributes slices
are integrated. Checkpoint `f66032b` passed **364 tests across 42 result
summaries**, workspace formatting, and strict workspace Clippy. Receipt:
`.gitnexus/rust-jax/leader-workspace-core-ir-integrated-summary-20261212.json`.
The accepted Store/EqualStore implementation and suppressed-error-context fix
are integrated as `5110f29`, `3c2341b`, and review commit `0f2eb43`. Their
integrated checkpoint passed **372 tests across 42 result summaries**,
workspace formatting, and strict workspace Clippy. Receipt:
`.gitnexus/rust-jax/leader-workspace-stores-integrated-summary-20261212.json`.
These bounded deliveries do not complete their parent modules or authorize
graph deactivation. A later root source review identified an additional open
Store sentinel-identity finding in `reviews/linear-util-marker.review.md`;
the passing checkpoint did not exercise that case. All Store candidates
remain active pending a fix and independent review.

The subsequent guarded Rust refresh at `485ed6f` retained **277 files and
6,072 nodes**, with upstream metadata/database checksums unchanged. Local MCP
inspection found zero cycles, zero excluded reference/worktree/build paths,
all seven requested source/test paths, and four exact symbol identities.
Ambiguous names were resolved with UIDs; inferred edges and cross-language
gaps remain subject to source inspection. Receipt:
`.gitnexus/rust-jax/leader-stores-integrated-gates-verified-20261212.json`.
Branch-only work is absent from this primary-checkout index by design.
External NumPy is excluded from the port and runtime dependencies; **JAX's
own `jax.numpy` remains fully required** under R-20.

Historical bounded assignments (`full_scope_queue_luna`, `cache_interface_luna`,
and `lru_review_luna`) and their prior artifacts are described below as
evidence, not as current agent assignments.

The assignment rows were refreshed after root verified that earlier workers
were unloaded. See [dispatch](dispatch.md) for current ownership; historical
test results below do not prove that a worker is still running. Typing fix
round 1 has an independent [review](reviews/typing-protocols-fix-round1.review.md)
with all four findings addressed. Its concrete Rust enum-conversion error
does not need an invented `EnumValueError` alias: the source behavior is the
standard `ValueError` category. Dynamic protocols and native arrays remain
active. Root's frozen integration snapshot passed 234 tests across 24 targets,
formatting, and Clippy with warnings denied. A guarded Rust GitNexus refresh
indexed 162 files / 3,082 nodes / 6,026 edges; zero cycles and zero `/jax/`
files were verified, with unchanged upstream checksums. New core/CI/version
work requires another global refresh. See [dispatch](dispatch.md) for receipts,
the completed util graph mutation and its verification prerequisites.

Earlier canonical working checkpoint: **64 deactive / 285,470 active nodes** and
**55 deactive / 355,092 active edges**, revision
`b79d411a5a1fa9b55651287ff11586b83ac7a41181b16595b9c38ee5afb656c4`.
This retains the original 11 cache-interface nodes and adds only the 53
owned util-helper nodes. All 24 util crossing edges and the util file parent
remain active. Root verified exact node IDs, all edge-state rules, unchanged
util source hashes, and the unchanged reference checksum; receipt:
`.degraph/util-sequences-canonical-deactivation-20261211.json`.

There is no three-translator batch claim. Hardware and sourcemap are in
review/partial handoff, while deprecations has focused-green evidence with
broader warning-provider parity still active; source translation continues
under the confirmed semantic and native-boundary decisions.

The compilation-cache interface slice is now a bounded completion only:
`file:jax/jax/_src/compilation_cache_interface.py` and its verified 10
descendants are deactive in `jax-v0-12-1-full-working-20261211` (11 nodes,
10 internal edges). Its 12 crossing edges and all consumers remain active.
The immutable reference graph remains fully active. Evidence is recorded in
`.degraph/cache-interface-canonical-deactivation-20261211.json` and the
facade review; this does not mark the project or any other source subtree
complete.

Independent re-review of only the path test helper/runtime assertion found no
remaining finding: `cargo test --test path_test` passed 7/7 and
`cargo clippy --test path_test -- -D warnings` passed. The hardware module is
now exported and compiles. The hardware owner renamed the shadowing binding
and replaced the hand-rolled
statvfs ABI with `libc::statvfs`; `libc 0.2.191` is wired as a Unix-only target
dependency. Windows-host focused hardware tests pass 9/9 and Clippy passes, but
Linux execution and `/dev/shm` statvfs remain unverified on available targets.
`cargo fmt --check` passes after the bounded worker edits.

Independent source review routed one remaining hardware limit to root: Linux
execution and `/dev/shm` statvfs behavior remain unverified because no Linux
target is installed. The owner fixed OS traversal ordering, logging capture,
and the Unix ABI; Windows tests cover those seams.

Deprecations bounded behavior is now green (13/13, Clippy), including shared
Python repr escaping, typed `KeyError` lookup failures, arbitrary class
factories, callsite/module/once warning filters, error promotion, callback
capture, category-aware UserWarning delivery, and default stderr delivery.
Remaining active parity work is full
Python warnings-stack/module integration and translated caller/provider
coverage; no whole deprecation subtree completion is claimed.
The LRU oversized-value default path now calls
`deprecations::warn_with_category(message, "UserWarning", 1)` and maps provider
promotion into `LruCacheError::Warning`; an explicitly supplied warning sink
remains a separate adapter.

## Where to observe

- Rust implementation and focused tests: [src/_src](../../src/_src) and
  [tests](../../tests).
- Full allocation/path manifest: [work-queue.md](work-queue.md) and
  [work-queue.json](work-queue.json).
- Decorator lookup before decorator translation:
  [decorator-macro-map.md](decorator-macro-map.md).
- Provider questions/frontier: [foundation-frontier.md](contracts/foundation-frontier.md).
- Plan, ownership, and acceptance gates:
  [full-port plan](../superpowers/plans/2026-12-10-full-jax-port.md).
- Live assignment snapshot: [dispatch.md](dispatch.md).

## Confirmed user decisions

- Use a fresh partition parse from the pinned JAX 0.12.1 checkout.
- Preserve native C/C++ unchanged; no separate native-port project or platform
  gate blocks Python-to-Rust translation. Native end-to-end claims still need
  concrete adapter/provider evidence.
- Preserve all JAX semantics, including Python integer precision/sentinels,
  errors, logging, caching, decorators, and transformation composition.
- Decorator map lookup is mandatory. When source/spec behavior is clear,
  equivalent Rust macro forms are authorized and the map is updated after
  review; only genuine semantic ambiguity requires user escalation.

Only behavior genuinely indeterminate from source/spec blocks a dependent
slice; ordinary Rust syntax and a missing prior macro-map entry do not.

## Earlier bounded integration/review handoff

- Version source `jax/jax/version.py` -> `src/version.rs`, exported by
  `src/lib.rs::version`; `tests/version_test.rs` has 8/8 focused tests passing.
  The version target's standalone Clippy and current all-target integration
  checks pass.
  Review remains active for source-equivalent local-date behavior on unsupported
  operating-system families.

- `jax/jax/_src/deprecations.py` -> `src/_src/deprecations.rs`, with focused
  `tests/deprecation_test.rs` translated from `jax/tests/deprecation_test.py`.
- Connected graph node `file:jax/_src/deprecations.py` is active with 10 owned
  children. Implement the registry, acceleration, warning/error escalation,
  deprecated-attribute lookup, eagerly registered IDs, and exact source-shaped
  messages; test `x`, `y`, `z`, unknown `w`, lifecycle, and warning/error paths.
- The implementation is present and focused-green (13/13 tests, Clippy);
  `warn_with_category` now gives other providers (including LRU) a shared
  category-aware UserWarning seam. Delivery/filtering remains active for full
  source-provider parity.
- Inspect `jax/jax/_src/internal_test_util/deprecation_module.py` as a fixture
  caller but do not edit it. Preserve all source-defined semantics; report only
  a truly indeterminate dynamic-value representation as a narrow blocker.

## Scope and graph authority

- The queue covers 1,281 inventory references as 1,278 canonical tasks,
  including source files, stubs, notebooks, embedded fences, and generated
  candidates. It is allocation/path coverage, not a second graph authority.
- Canonical full-scope depgraph authority for current dispatch: reference and
  working graphs `jax-v0-12-1-full-reference-20261211` and
  `jax-v0-12-1-full-working-20261211`, source `D:/work/projects/rust-jax`,
  pinned checkout revision `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.
  Before the first bounded mutation both were revision
  `1b023c38462339b73882e2563159e44a09e4212176c07bad04a3925a7fbb9e00` with
  285,534 nodes and 355,147 edges all active. The latest verified working
  state has 243 nodes and 223 edges deactive, as recorded at the top of this
  ledger; the first 11-node/10-edge transaction is historical. The reference graph and its
  SHA-256 `536F5277DCFE59144E390088C2F7BFF69D5C20F7E8CCBC2ACDADC5C758F62C3A`
  are unchanged. The older inventory/failure records remain historical and
  are not treated as completion.
- Scoped foundation evidence for frozen dictionary, compilation-cache
  interface, and monitoring remains separate from full-project completion.
  Active/deactive graph state is changed only by the coordinator with evidence.

## Verification limits

### GitNexus isolation incident (historical; current receipt supersedes it)

The 2026-12-10 refresh initially exposed a default-store versus nested-store
mismatch. That incident is resolved for current review: the guarded script
now writes only `.gitnexus/rust-jax`. That historical receipt reported 123 files,
2,344 nodes, and 4,847 edges with upstream metadata/lbug hashes unchanged.
The index excludes `/jax/`, has full source retention, and reports no import
cycles. Whole-index semantic freshness is still not claimed while concurrent
non-cache work is active; cache-slice freshness is separately proven in the
facade review and deactivation receipt. The connected JAX upstream store and
all immutable depgraph references remain preserved.

- The nine currently implemented focused test targets pass 84 tests (10
  compilation cache, 13 deprecations, 8 frozen dict, 9 hardware, 11
  monitoring, 7 path, 7 sourcemap, 8 version, 12 LRU). Latest all-target
  tests, all-target Clippy with `-D warnings`, and workspace formatting pass.
  Linux-only statvfs behavior remains unverified because no Linux target is
  installed.
- Earlier integrated results (29 foundation tests and prior all-targets/doc/
  Clippy runs) are historical and must be refreshed after current changes.
- The latest guarded Rust receipt is
  `.gitnexus/rust-jax/analyze-rust-guard.last.json`; it is structural review
  evidence only, not semantic parity or whole-project completion evidence.
- The LRU implementation/review remains a separate active slice. Its focused
  cache-interface consumer was included in the cache facade verification, but
  no LRU graph status was changed by that bounded mutation.
- No graph state, source inventory status, or whole-project completion state is
  changed by this progress document.
