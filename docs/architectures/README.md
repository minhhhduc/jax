# Architecture: JAX for Rust

Status: Rust calls native code directly without using Python. Under Q-04 (2026-12-19), Linux/WSL2 CPU is the active initial real PJRT backend target (keeping Windows CPU in scope). The composable public API/operator/macro facade (R-08/R-10/R-11) and `PyTree`-to-`RustTree` naming migration (R-24) are implemented; remaining runtime/backend coverage continues to be tracked against [requirements](../requirements.md).

## Contents

| Document | Scope |
| --- | --- |
| [Overview](overview.md) | Translation boundaries and subsystem responsibilities. |
| [Execution flows](execution-flows.md) | Cross-checked JIT, AD, and batching branches, plus core design rules. |
| [APIs and macros](api-macros.md) | Public Rust API facade, operator overloading, attribute/bang macros, and Python compatibility. |
| [Native code and FFI](native-ffi.md) | Rust bindings to C/C++, `RustTree` layer, adapters, and CPython integration blockers. |
| [Ndarray host values](ndarray-host.md) | Approved reference/test values use `ndarray`; no custom host-array execution engine or native kernel reimplementation. |
| [Host device grids](host-device-grids.md) | Approved DeviceGrid/provider boundary for NumPy-dependent host mesh metadata. |
| [Source layout](source-layout.md) | Upstream-to-Rust path mappings and the proposed directory tree. |
| [Migration and validation](migration-validation.md) | Using upstream graphs for translation and a separate GitNexus index to inspect Rust. |
| [Depgraph lookup](depgraph-navigation.md) | Optional read-only navigation of the completed translation inventory. |
| [Evidence and limitations](evidence.md) | Analysis baseline, graph coverage, and unverified areas. |

## Maintaining this documentation

Use GitHub issues and linked PRs for current scope, progress and verification. The [source inventory](../migration/source-inventory.md) records the baseline. Earlier plans and progress snapshots are historical.

- Write all project documentation in English.
- Record product requirements and scope in [requirements](../requirements.md), and describe implementation decisions in the relevant architecture document.
- Each topic is an initial foundation, not a complete implementation design for the entire library.
- Add separate documents when designing arrays/types, tracing/Jaxpr, autodiff, batching, lowering/compilation, sharding/devices, numerical namespaces, or the toolchain in detail. Update this index instead of combining everything into one document.
- Distinguish confirmed decisions, proposals, open questions, and verification evidence. Splitting documentation does not change the agreed Rust module hierarchy.
