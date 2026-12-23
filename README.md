# rust-jax

Python-free Rust port of JAX `0.12.1` (workspace crates: `rust-jax`, `jaxlib`, and `jax-macros`), keeping upstream module paths (`jax/` -> `src/`) and leaving the original C/C++ native boundary intact.

## Prerequisites

- **Rust**: `1.100.1` (`rust-version = "1.100.1"`, locked dependencies in `Cargo.lock`)
- **C++17 compiler**:
  - Linux: `g++` / `c++` (`cc` for C fixtures)
  - macOS: `c++` (`cc` for C fixtures)
  - Windows GNU: MinGW-w64 `gcc` / `g++`
  - Windows MSVC: `cl.exe` (via Visual Studio Developer Command Prompt)
- **Abseil source** (`20260526.0`):
  - Provide via `JAXLIB_ABSEIL_SOURCE=/path/to/abseil-cpp-20260526.0`, or place under `.gitnexus/native-deps/abseil-cpp-20260526.0`.

## Build & Verify

Disable debuginfo on Windows test builds to keep `target/` small:

```bash
# Linux / macOS
export CARGO_PROFILE_DEV_DEBUG=0
export CARGO_PROFILE_TEST_DEBUG=0
cargo check --locked --workspace --lib --bins
cargo test --locked -p jaxlib -- --skip cpu_pjrt_plugin_loads_and_exposes_addressable_devices
cargo test --locked --test build_rocm_tools_contract_batch_test
```

```powershell
# Windows (PowerShell)
$env:CARGO_PROFILE_DEV_DEBUG="0"
$env:CARGO_PROFILE_TEST_DEBUG="0"
$env:CC="C:\tools\msys64\mingw64\bin\gcc.exe"
$env:CXX="C:\tools\msys64\mingw64\bin\g++.exe"
cargo check --locked --workspace --lib --bins
cargo test --locked -p jaxlib
cargo test --locked --test build_rocm_tools_contract_batch_test
```

Run `cargo clean` if `target/` grows beyond 6–8 GiB.

## Real PJRT CPU E2E Test (Linux / WSL2)

`jaxlib/tests/pjrt_cpu_e2e_test.rs` loads a real PJRT C API CPU plugin, compiles a StableHLO `f32[4]` addition program, executes it on device 0, and verifies the host output `[11.0, 22.0, 33.0, 44.0]`.

```bash
export PJRT_CPU_PLUGIN_PATH=/root/pjrt_c_api_cpu_plugin.so
export XLA_FLAGS=--xla_force_host_platform_device_count=4
CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 \
  cargo test --locked -p jaxlib --test pjrt_cpu_e2e_test -- --nocapture
```
