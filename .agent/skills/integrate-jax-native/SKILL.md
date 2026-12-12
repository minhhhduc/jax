---
name: integrate-jax-native
description: Use when connecting Rust JAX to C/C++, designing native bindings or adapters, or reviewing unsafe buffer, callback, ABI, or CPython boundaries.
---

# Integrate JAX Native Components

Read [requirements](../../../docs/requirements.md) and [native architecture](../../../docs/architectures/native-ffi.md). Preserve backend implementations while exposing a Python-free Rust path.

## Locate the actual boundary

Trace the upstream Python wrapper through its native entry point. Distinguish argument/type/tracing orchestration that must become Rust from native algorithms that stay unchanged. A nanobind export or `_jax.pjit` callable is evidence of a Python-facing entry point, not proof of a Python-free ABI.

Inspect the underlying headers, implementation, build dependencies, and runtime assumptions. Use a suitable existing native interface; do not assume PJRT covers all compiler, tracing, or dispatch needs. If the only available path requires CPython, report that capability as blocked pending an independent integration design. Do not embed Python, invoke a Python bridge, or silently drop the capability.

## Design the smallest binding

- Add only the necessary binding or thin adapter for ABI, ownership, and errors. Keep it separate from existing native algorithms and preserve upstream-equivalent paths.
- Document signatures, calling conventions, layout/alignment, nullability, initialization, lengths, and valid discriminants. Validate foreign values before constructing Rust references or constrained Rust types. Null checks alone do not establish pointer validity; an unprovable ownership/lifetime contract is a blocker.
- Specify who owns and frees each allocation, using which allocator, and when asynchronous work or callbacks may access it. Tie handle/buffer lifetimes to native completion and borrowing rules.
- Keep panic unwinding and C++ exceptions from crossing an incompatible ABI. Preserve native error details in the Rust error model and release resources on failure paths.
- Justify thread-safety and aliasing assumptions, especially `Send`/`Sync`, concurrent device access, callbacks, and destruction. Isolate unsafe operations behind safe wrappers only when their contracts can be upheld; document `SAFETY` reasoning and unsafe caller obligations.
- Select binding tools from actual interface needs and existing dependencies. No particular crate, ABI, platform, or backend has been chosen by this skill.

## Evidence

Check successful calls and relevant failure, lifetime, and cleanup paths. Exercise Rust-to-native-and-back using the real linked native component; a mock alone does not validate ABI compatibility. Use sanitizers or Miri where applicable, explicitly noting unsupported foreign calls and untested hardware.

Verify build/test/runtime without Python. Report unavailable toolchains or backends and the precise integration gap instead of claiming native compatibility from a successful Rust type-check.
