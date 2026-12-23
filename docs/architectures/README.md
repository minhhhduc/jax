# Architecture: JAX for Rust

Status: Rust calls native code directly without using Python. Windows CPU directly is the selected initial platform; binding coverage, API representation and a real Python-free backend still require implementation and verification. See [requirements](../requirements.md).

## Contents

| Document | Scope |
| --- | --- |
| [Overview](overview.md) | Translation boundaries and subsystem responsibilities. |
| [Execution flows](execution-flows.md) | Cross-checked JIT, AD, and batching branches, plus core design rules. |
| [APIs and macros](api-macros.md) | Functions, function-like macros, attribute macros, and Python compatibility. |
| [Native code and FFI](native-ffi.md) | Rust bindings to C/C++, adapters, and CPython integration blockers. |
| [Host device grids](host-device-grids.md) | Approved DeviceGrid/provider boundary for NumPy-dependent host mesh metadata. |
| [Source layout](source-layout.md) | Upstream-to-Rust path mappings and the proposed directory tree. |
| [Migration and validation](migration-validation.md) | Using upstream graphs for translation and a separate GitNexus index to inspect Rust. |
| [Depgraph state and navigation](depgraph-navigation.md) | Persistent active/deactive states, subtree propagation, baseline preservation, and resumable translation slices. |
| [Evidence and limitations](evidence.md) | Analysis baseline, graph coverage, and unverified areas. |

## Maintaining this documentation

Full-scope execution is coordinated by the [full-port plan](../superpowers/plans/2026-12-10-full-jax-port.md), [source inventory](../migration/source-inventory.md), and [worker prompt](../migration/prompts/translator.md). Read the [actual progress ledger](../migration/progress.md) before assuming any planned API or graph coverage exists.

- Write all project documentation in English.
- Record product requirements and scope in [requirements](../requirements.md), and describe implementation decisions in the relevant architecture document.
- Each topic is an initial foundation, not a complete implementation design for the entire library.
- Add separate documents when designing arrays/types, tracing/Jaxpr, autodiff, batching, lowering/compilation, sharding/devices, numerical namespaces, or the toolchain in detail. Update this index instead of combining everything into one document.
- Distinguish confirmed decisions, proposals, open questions, and verification evidence. Splitting documentation does not change the agreed Rust module hierarchy.
