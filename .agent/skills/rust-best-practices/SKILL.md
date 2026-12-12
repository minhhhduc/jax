---
name: rust-best-practices
description: Use when writing or reviewing Rust ownership, types, errors, concurrency, performance, tests, or Cargo configuration in this project.
license: MIT
metadata:
  author: apollographql
  upstream-version: "1.1.2"
  upstream-commit: "02e1fc572a830921a7109d34b566289d05117389"
  adaptation: "Rust JAX project constraints and focused verification"
---

# Rust Best Practices

Adapted from [Apollo GraphQL's skill](https://github.com/apollographql/skills/tree/02e1fc572a830921a7109d34b566289d05117389/skills/rust-best-practices). Its MIT license is included in [LICENSE](LICENSE). The reference chapters retain upstream content; project requirements govern conflicting recommendations.

## Project contract

Read [requirements](../../../docs/requirements.md) and the relevant [architecture](../../../docs/architectures/README.md). Keep upstream-like paths, Python-like API names, function/macro parity, and Python-free build/test/runtime. Rust idioms guide implementation without redesigning the agreed API or hierarchy.

Inspect actual Cargo manifests, the toolchain, and MSRV before using version-sensitive features. No platform, backend, crate layout, or toolchain version is implied by this skill. Do not add dependencies, change lints/toolchain, or reorganize modules solely to match a reference example.

## Load only relevant references

| Concern | Reference |
| --- | --- |
| Borrowing, naming, iterators, extraction | [Coding styles](references/chapter_01.md) |
| Existing lint configuration and Clippy | [Linting](references/chapter_02.md) |
| Allocation, profiling, release measurements | [Performance](references/chapter_03.md) |
| Structured errors and propagation | [Error handling](references/chapter_04.md) |
| Behavior tests and test scope | [Testing](references/chapter_05.md) |
| Generics and dynamic dispatch | [Dispatch](references/chapter_06.md) |
| State invariants | [Type state](references/chapter_07.md) |
| Public documentation and rationale | [Documentation](references/chapter_08.md) |
| Ownership, lifetimes, Send/Sync | [Pointers](references/chapter_09.md) |

## Apply to the change

- Borrow when ownership transfer is unnecessary. Introduce clones or shared ownership only for a stated lifetime/sharing requirement; do not silence compiler errors with arbitrary `'static` or unsafe code.
- Preserve shape/dtype semantics and native buffer ownership. Avoid conversions and allocations that erase upstream behavior or copy device buffers unexpectedly.
- Propagate expected failures through the project's existing error model. Do not add `thiserror`, `anyhow`, snapshot frameworks, or other dependencies just because a reference mentions them.
- Choose dispatch based on the actual extension boundary and measured cost. Do not add typestate, boxing, or wrappers without a concrete invariant or interface need.
- Keep unsafe code behind a documented, validated boundary; consult [native integration](../integrate-jax-native/SKILL.md) for FFI changes.
- Add focused checks for behavior changed. Keep numerical tolerances explicit; use Rust tests and existing expected data without a Python oracle.
- Run formatting, compilation, Clippy, and tests appropriate to available targets. Enable only feature combinations supported by the project; `--all-features` is not automatic for alternative native backends. Report unavailable checks rather than claiming success.

For performance changes, measure representative workloads in release mode. Distinguish compilation, dispatch, transfer, and execution costs; synchronize asynchronous work before interpreting timings.
