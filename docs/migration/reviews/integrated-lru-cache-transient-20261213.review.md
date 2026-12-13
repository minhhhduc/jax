# Integrated LRU-cache transient review

Review scope: diagnose one transient failure observed while assembling the
dataclass, DeviceGrid, and physical-topology candidates at integrated source
SHA `8d7c8b0ec9e630e6a11e466aea2816e3c9058e30`. This document records the
incident without changing the LRU-cache implementation or claiming that the
incident is resolved.

## Observed failure

The initial MinGW-configured command was:

```text
CC=C:\tools\msys64\mingw64\bin\x86_64-w64-mingw32-gcc.exe
PATH=C:\tools\msys64\mingw64\bin;{existing PATH}
cargo test --workspace --all-targets --quiet
```

It ran in the integrated worktree in tool session `47560`. The first failing
15-test binary was `lru_cache_test`: its child `lock_holder_child` summary
appeared immediately before the parent summary, which reported `7 passed; 8
failed`. Because the command used `--quiet`, the individual test names and
failure diagnostics were not retained in the session output. No local log file
was created, so the original inner error is unrecovered and cannot be
localized more narrowly.

This is a confirmed test-binary/count observation, not evidence that eight
specific LRU tests or a particular cache operation failed.

## Read-only fixture/state inspection

The LRU fixture helper constructs each path from the test name, process ID,
and nanosecond timestamp (`tests/lru_cache_test.rs::fixture_path`). The lock
holder child receives its path and ready-marker through child-only environment
variables. The logging test changes process-local logging state guarded by
the implementation's mutex/`OnceLock` registries, but inspection found no
unprotected shared fixture path or deterministic cross-test overwrite.

The shared compile-fixture helper uses Cargo's normal default target directory
unless a test supplies one. The property custom-target test supplies a
process-ID/nanosecond-specific directory; it does not share that directory
with another test process. Cargo owns locking for concurrent builds in the
default target directory. No concrete custom-target-directory race was found.

## Focused follow-up

Seven focused LRU reruns were performed without source changes:

- five sequential `cargo test --test lru_cache_test --no-default-features`
  runs; each passed 15/15;
- two concurrent invocations of the same target with
  `--test-threads=8`; both passed 15/15.

The related 15-test `core_jaxpr_test` and `source_info_util_test` targets also
passed their focused runs. These checks did not reproduce the incident. The
most plausible explanation remains transient harness/concurrent-run
interference, but that is only a hypothesis; no source race or deterministic
fixture collision was established and no fix is proposed.

## Integrated gate context

Root's fresh authoritative gate later passed 559 tests across 63 summaries,
with 145 source paths unchanged. The recorded verification receipt is
`.gitnexus/rust-jax/leader-mesh-dataclass-integrated-gates-verified-20261213.json`.
The isolated Rust index receipt reported 425 files, 8,160 nodes, zero cycles or
leaks, and 23 exact contexts; its known nine-implementation Effect lower-bound
remains separate active scope. These gates do not retroactively recover the
original LRU failure, so the LRU subtree remains active.

The bounded mesh closure may rely on its three independent focused suites and
the root workspace gates, but neither this review nor those gates claims that
the transient LRU incident is resolved.

No source, Cargo, graph, index, native, or production test changes were made
for this diagnosis.
