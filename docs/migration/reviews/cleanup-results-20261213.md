# Build-target cleanup receipt — 2026-12-13

Cleanup was limited to ignored Cargo build output directories. No source
worktree, branch/ref, Git metadata, `jax/`, `.gitnexus/`, or `.degraph/` data
was removed.

## Removed

Each path below was resolved beneath
`D:/work/projects/rust-jax/.worktrees`, verified to be a direct `target`
directory with no reparse points, checked against active build-process command
lines, measured immediately before removal, and confirmed absent afterward.

| Worktree | Absolute path | Bytes |
| --- | --- | ---: |
| core-cleanup | `D:/work/projects/rust-jax/.worktrees/core-cleanup/target` | 556,312,648 |
| core-generic-effects | `D:/work/projects/rust-jax/.worktrees/core-generic-effects/target` | 1,458,360,589 |
| core-ir | `D:/work/projects/rust-jax/.worktrees/core-ir/target` | 1,209,666,672 |
| core-params | `D:/work/projects/rust-jax/.worktrees/core-params/target` | 561,225,773 |
| core-primitive-state | `D:/work/projects/rust-jax/.worktrees/core-primitive-state/target` | 511,597,999 |
| core-trace-state | `D:/work/projects/rust-jax/.worktrees/core-trace-state/target` | 1,578,211,435 |
| core-traversal | `D:/work/projects/rust-jax/.worktrees/core-traversal/target` | 1,406,556,089 |
| core-utils | `D:/work/projects/rust-jax/.worktrees/core-utils/target` | 551,760,506 |
| dataclass-macro | `D:/work/projects/rust-jax/.worktrees/dataclass-macro/target` | 1,996,307,037 |
| debug-info | `D:/work/projects/rust-jax/.worktrees/debug-info/target` | 1,136,489,693 |
| effects-fallible | `D:/work/projects/rust-jax/.worktrees/effects-fallible/target` | 1,186,132,370 |
| effects-order | `D:/work/projects/rust-jax/.worktrees/effects-order/target` | 1,185,398,623 |
| linear-aux | `D:/work/projects/rust-jax/.worktrees/linear-aux/target` | 1,143,623,409 |
| mesh-assignment-helpers | `D:/work/projects/rust-jax/.worktrees/mesh-assignment-helpers/target` | 681,496,894 |
| mesh-device-grid | `D:/work/projects/rust-jax/.worktrees/mesh-device-grid/target` | 1,685,850,271 |
| mesh-grid-compat-fix | `D:/work/projects/rust-jax/.worktrees/mesh-grid-compat-fix/target` | 561,216,782 |
| mesh-physical-topology | `D:/work/projects/rust-jax/.worktrees/mesh-physical-topology/target` | 689,571,138 |
| mesh-prime-factors | `D:/work/projects/rust-jax/.worktrees/mesh-prime-factors/target` | 382,430,262 |
| mesh-v5-handlers | `D:/work/projects/rust-jax/.worktrees/mesh-v5-handlers/target` | 551,119,518 |
| property-descriptors | `D:/work/projects/rust-jax/.worktrees/property-descriptors/target` | 1,770,908,294 |
| source-info | `D:/work/projects/rust-jax/.worktrees/source-info/target` | 1,173,885,015 |
| sourcemap-decoder-eof | `D:/work/projects/rust-jax/.worktrees/sourcemap-decoder-eof/target` | 451,844,506 |
| sourcemap-generator-errors | `D:/work/projects/rust-jax/.worktrees/sourcemap-generator-errors/target` | 551,122,544 |
| sourcemap-live-sequences | `D:/work/projects/rust-jax/.worktrees/sourcemap-live-sequences/target` | 2,118,471,434 |
| util-callable-names | `D:/work/projects/rust-jax/.worktrees/util-callable-names/target` | 416,072,893 |
| util-pprint-bytes | `D:/work/projects/rust-jax/.worktrees/util-pprint-bytes/target` | 505,288,608 |
| util-pyargs | `D:/work/projects/rust-jax/.worktrees/util-pyargs/target` | 1,542,706,596 |

**Total removed:** 27 directories, **27,563,627,598 bytes** (about 25.67 GiB).

## Retained

- The primary checkout target, `jax/`, `.gitnexus/`, and `.degraph/` stores.
- All of `windows-cpu-build`, including its `target/windows-cpu-build-cache`
  provenance cache and logs.
- Targets for `mesh-feasible-enumerator`, `sourcemap-json-compat`,
  `sourcemap-mapping-stop`, `integrated-source-fidelity-20261213`, and
  `integrated-enumerator-20261213`.
- `integrated-pjrt-client-20261213/target` and `pjrt-native/target`, because
  they contain native PJRT test fixtures and generated DLL outputs.
- `integrated-mesh-dataclass-20261213/target`, because its local checkout has
  a recorded remote-branch mismatch requiring owner reconciliation.

During the final process check, active Cargo/Rust workers were compiling in
`integrated-enumerator-20261213` and `sourcemap-json-compat`; neither target
was touched. No build process referenced any removed worktree.

## Validation

- Every removed target was checked for a resolved absolute path directly under
  `.worktrees/<worktree>/target`; target and descendants had no reparse points.
- Each removed path was confirmed absent after `Remove-Item -LiteralPath
  ... -Recurse -Force`.
- No worktree or Git ref operation was run; no source file was changed.
- Temporary cleanup helper was removed after use. The only intended new
  artifact is this receipt.

## GitHub tracking cleanup

Historical draft PRs #1 (Primitive state) and #2 (Jaxpr traversal) were closed as superseded after root verified their accepted integration/correction commits are ancestors of the port branch. Their branches and review history remain intact. Draft PR #3 tracks the full port; main was not merged or changed.
