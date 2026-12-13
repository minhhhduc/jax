# Read-only cleanup inventory — 2026-12-13

This is an inventory only. No worktree, branch, remote ref, target directory,
cache, process, or tool was deleted, pruned, reset, force-updated, or closed.
The primary checkout is `D:/work/projects/rust-jax`; the pinned upstream
checkout `jax/`, `.gitnexus/`, and `.degraph/` are excluded from cleanup
decisions.

## Checkpoint and safety observations

- Primary local HEAD is `eb13c6efc52861e00460042cda87959568dbfd1f`
  (`work/jax-0.12.1-port`). It has three pre-existing tracked documentation
  modifications and five pre-existing untracked primary documents; none are
  cleanup candidates.
- The requested active/queued worktrees are retained without qualification:
  `windows-cpu-build`, `mesh-feasible-enumerator`, `sourcemap-json-compat`,
  `sourcemap-mapping-stop`, and `integrated-source-fidelity-20261213`.
- The worktree scan found 37 registered worktrees (primary plus 36 secondary)
  and no reparse-point directories beneath `.worktrees`. A process scan found
  no `cargo`, `rustc`,
  `bazel`, `clang`, or `gcc` process; only GitNexus/Codex `node` MCP
  processes were present. This does not authorize closing those processes.
- The local branch and remote branch are compared by exact OID below. `remote
  same` means the exact local HEAD is present at `origin`; `remote mismatch`
  means the remote OID is recorded and must be preserved until the owner
  reconciles it; `remote absent` means no matching remote branch was found.
- `git ls-remote` and `gh` were read-only. `gh auth status` confirmed the
  authenticated GitHub account; the repository had only PR #1
  (`work/core-primitive-state`) and PR #2 (`work/core-traversal`) open. No PR
  was changed.

## Worktree and remote inventory

All rows below were clean except where explicitly marked. The relation is
against primary local HEAD `eb13c6e`: `equal`, `HEAD ancestor`, `primary
ancestor`, or `diverged`.

| Worktree / branch | HEAD | Worktree status | Remote status | Relation to primary |
|---|---|---|---|---|
| primary `work/jax-0.12.1-port` | `eb13c6e` | 3 tracked modifications + 5 untracked primary docs | remote `f0d07be` mismatch | equal locally |
| `work/core-cleanup` | `5ff761c` | clean | same | diverged |
| `work/core-generic-effects` | `998ac61` | clean | same | diverged |
| `work/core-ir` | `30766f3` | clean | same | diverged |
| `work/core-params` | `cc75acc` | clean | same | diverged |
| `work/core-primitive-state` | `0ffc980` | clean | same | diverged; PR #1 |
| `work/core-trace-state` | `65df4e1` | clean | same | diverged |
| `work/core-traversal` | `2e47229` | clean | same | diverged; PR #2 |
| `work/core-utils` | `0d63bff` | clean | same | diverged |
| `work/dataclass-macro` | `1118d40` | clean | same | diverged |
| `work/debug-info` | `2216e6a` | clean | same | diverged |
| `work/effects-fallible` | `16266b9` | clean | same | diverged |
| `work/effects-order` | `b2987dd` | clean | same | diverged |
| `work/integrated-foundation-20261213` | `d667560` | clean | remote absent | HEAD ancestor |
| `work/integrated-mesh-dataclass-20261213` | `4530645` | clean | remote `8d7c8b0` mismatch | diverged |
| `work/integrated-pjrt-client-20261213` | `6acf2d6` | clean | same | HEAD ancestor |
| `work/integrated-source-fidelity-20261213` | `eb13c6e` | clean | same | equal; retain |
| `work/linear-aux` | `33808da` | clean | same | diverged |
| `work/mesh-assignment-helpers` | `9f35181` | clean | remote `f659240` mismatch | diverged |
| `work/mesh-device-grid` | `6db19a9` | clean | same | diverged |
| `work/mesh-feasible-enumerator` | `8ec9013` | 1 untracked review | remote `8bc7348` mismatch | diverged; retain |
| `work/mesh-grid-compat-fix` | `6a15636` | clean | same | diverged |
| `work/mesh-physical-topology` | `47237ec` | clean | same | diverged |
| `work/mesh-prime-factors` | `2eef010` | clean | same | diverged |
| `work/mesh-v5-handlers` | `e265645` | clean | same | diverged |
| `work/pjrt-native` | `39c0f88` | clean | same | diverged |
| `work/property-descriptors` | `52252ab` | clean | same | diverged |
| `work/source-info` | `675849f` | clean | same | diverged |
| `work/sourcemap-decoder-eof` | `8118186` | clean | same | diverged |
| `work/sourcemap-generator-errors` | `86479ec` | clean | remote `85a2ba5` mismatch | diverged |
| `work/sourcemap-json-compat` | `96ecfad` | clean | remote absent; retain | primary ancestor |
| `work/sourcemap-live-sequences` | `c137a93` | clean | same | diverged |
| `work/sourcemap-mapping-stop` | `9fa11c1` | clean | same; retain | primary ancestor |
| `work/util-callable-names` | `dbaa833` | clean | same | diverged |
| `work/util-pprint-bytes` | `160ae19` | clean | same | diverged |
| `work/util-pyargs` | `ef14620` | clean | same | diverged |
| `work/windows-cpu-build` | `7941b0b` | clean | remote `3670e3c` mismatch; retain | diverged |

The full OIDs, absolute worktree paths, and branch refs were obtained from
`git worktree list --porcelain`, local ref inspection, and
`git ls-remote origin refs/heads/work/*`. Short OIDs in this table are only
labels; the remote mismatch rows above record the exact remote OID where it
matters. In particular, `mesh-feasible-enumerator` has a newer local frozen
review candidate than its pushed branch, so neither its worktree nor its
untracked review may be discarded.

## Ignored build outputs and caches

Recursive file-size measurements include ignored files under each worktree's
`target/` and exclude the primary target from the worktree total:

- all 35 worktree targets containing output: **36,133,785,471 bytes / 33.65
  GiB**;
- required active targets (`windows-cpu-build`, `mesh-feasible-enumerator`,
  `sourcemap-json-compat`, `sourcemap-mapping-stop`, and
  `integrated-source-fidelity-20261213`): **5,094,181,473 bytes / 4.74 GiB**;
- other worktree targets: approximately **28.91 GiB**, potentially
  rebuildable but not safe to remove until each owner confirms no active
  process or retained local artifact is needed;
- primary `target/`: **6,993,112,176 bytes / 6.51 GiB**, excluded from this
  inventory's cleanup candidates.

The largest non-required target outputs are `sourcemap-live-sequences` (1.97
GiB), `dataclass-macro` (1.86 GiB), `property-descriptors` (1.65 GiB),
`mesh-device-grid` (1.57 GiB), `core-trace-state` (1.47 GiB), and `util-pyargs`
(1.44 GiB). These are rebuildable outputs, not permission to remove their
source worktrees or refs; current agent ownership must be checked first.

The clearest integrated-worktree candidates for a later owner-approved review
are `integrated-foundation-20261213` (clean and an ancestor of primary, with no
target directory found), `integrated-pjrt-client-20261213` (clean and an
ancestor of primary; 0.12 GiB target), and the stale local checkout of
`integrated-mesh-dataclass-20261213` (1.98 GiB target, while its remote branch
is at `8d7c8b0`). These are only candidates: preserve their branch history and
reconcile the remote/local OID before any directory removal.

## Windows CPU evidence and tool status

`windows-cpu-build/target/windows-cpu-build-cache/` is **1,068,429,786 bytes /
1.00 GiB** and is retained. It contains the hash-recorded XLA archive and
extraction, Bazel 8.8.2 plus its sidecar checksum, `prerequisite-verification.log`,
and the un-applied export-overlay patch. The contract records the XLA archive
SHA-256, Bazel SHA-256, and overlay SHA-256; these are provenance evidence
needed for the pending native build gate.

No MSVC, Visual Studio, LLVM/clang-cl, Windows SDK, Bazel-global cache, or
installer artifact was found in the workspace cache or at the bounded standard
paths documented by the Windows prerequisite audit. The host's verified
compiler is MSYS2 MinGW g++ 15.2.0; it does not satisfy the pinned MSVC/clang-cl
ABI gate. There is therefore no verified unused MSVC/LLVM installer artifact
to remove. The Bazel/XLA evidence and actual LLVM/MSVC availability checks
remain needed; no tool installation or download was performed by this audit.

## Retained logs, reviews, and proof records

The migration review and contract documents under `docs/migration/` are tracked
or intentionally untracked evidence and must be retained until the root ledger
closes their scopes. In particular, retain the mesh assignment/enumerator and
physical-topology review chains, the source-map review chains, the integrated
LRU transient review, and the Windows CPU prerequisite contract. The primary
checkout currently has five untracked review/contract documents; the
enumerator worktree has `docs/migration/reviews/mesh-feasible-enumerator-fix-round1.review.md`.

Receipt and graph/index logs under `.gitnexus/` and `.degraph/` were explicitly
excluded from cleanup decisions. Root's current gate receipt
`.gitnexus/rust-jax/leader-mesh-dataclass-integrated-gates-verified-20261213.json`
and the upstream source-context logs remain proof records for the ledger; no
cleanup action should remove or rewrite them. This inventory does not enumerate
those excluded stores.

## Required next owner checks

1. Root should confirm current agent assignments for every non-retained source
   worktree before considering its directory or target output unused.
2. Root should checkpoint/reconcile all remote mismatch rows, especially the
   newer local `mesh-feasible-enumerator` candidate and integrated mesh
   checkpoint, before any cleanup.
3. Only after those checks may root remove rebuildable `target/` outputs or
   worktree directories. Resolve every absolute final path under
   `D:/work/projects/rust-jax/.worktrees`, check process handles again, and
   preserve branch refs/history and unique untracked documents. No recursive
   deletion or `git worktree prune` was run for this inventory.
