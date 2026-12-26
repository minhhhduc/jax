# rust-jax

Python-free Rust port of JAX `0.12.1` (workspace crates: `rust-jax`, `jaxlib`, and `jax-macros`), keeping upstream module paths (`jax/` -> `src/`) and leaving the original C/C++ native boundary intact.

## Highlights

- **Unified `jax::Array` public facade**: Python-close array construction (`jnp::array`), arithmetic operator overloading (`+`, `-`, `*`, `/`, unary `-`), and borrowing helpers (`to_host()`, `as_f32_vec()`, `block_until_ready()`).
- **Composable transforms & macros**: Equivalent function (`jax::jit(f)`), bang-macro (`jax::macros::jit!(f)`), and stacked attribute-macro (`#[jax::jit]`, `#[jax::vmap]`, `#[jax::grad]`) forms sharing one core and preserving Python decorator order.
- **`RustTree` (`jax::tree_util`)**: Python-free Rust tree registry, flattening/unflattening, and derive/attribute macros (`#[register_rusttree_node_class]`, `#[register_rusttree_with_keys_class]`), renamed from `PyTree`.
- **Direct PJRT C API execution**: Loads real PJRT plugins (CPU, GPU, TPU) via `PJRT_CPU_PLUGIN_PATH` / `JAX_PJRT_PLUGIN_PATH` with zero Python runtime dependency.

## Quick Example

```rust
use jax::numpy as jnp;

#[jax::jit]
fn f(a: &jax::Array, b: &jax::Array) -> jax::Array {
    (a + b) * a + 2.0
}

#[jax::jit]
#[jax::vmap]
#[jax::grad]
fn batch_grad(x: &jax::Array) -> jax::Array {
    jnp::sum(x * x)
}

fn main() {
    let a = jnp::array([1.0, 2.0]);
    let b = jnp::array([10.0, 20.0]);
    assert_eq!(f(&a, &b).as_f32_vec().unwrap(), [13.0, 46.0]);

    let g = jax::grad(|x: &jax::Array| jnp::sum(x * x))(&a);
    assert_eq!(g.as_f32_vec().unwrap(), [2.0, 4.0]);

    let batch = jnp::array([[1.0, 2.0], [3.0, 4.0]]);
    assert_eq!(
        batch_grad(&batch).as_f32_vec().unwrap(),
        [2.0, 4.0, 6.0, 8.0]
    );
}
```

See [docs/architectures/api-macros.md](docs/architectures/api-macros.md) for API ergonomics, `panic` vs `try_*` behavior, and Rust ownership notes.

## Prerequisites

- **Rust**: `1.100.1` (`rust-version = "1.100.1"`, locked dependencies in `Cargo.lock`)
- **C++17 compiler**:
  - Linux: `g++` / `c++` (`cc` for C fixtures)
  - macOS: `c++` (`cc` for C fixtures)
  - Windows GNU: MinGW-w64 `gcc` / `g++`
  - Windows MSVC: `cl.exe` (via Visual Studio Developer Command Prompt)
- **Abseil source** (`20260526.0`):
  - Minimal subset required by `jaxlib` is vendored under `jaxlib/native/third_party/abseil-cpp-20260526.0` (Apache-2.0). Override with `JAXLIB_ABSEIL_SOURCE=/path/to/abseil-cpp-20260526.0` if needed.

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

## Handwritten Digit Recognition Example (Real MNIST)

`examples/mnist_mlp_jit.rs` trains an MLP (`[784, 256, 10]`, ReLU, on-device SGD) on the real 60,000/10,000 MNIST dataset using only the public `jax::*` and `jax::numpy as jnp` facade (downloads IDX files once via `curl`/`gzip` into `MNIST_DIR`, default `/tmp/jax_example_data`):

```bash
PJRT_CPU_PLUGIN_PATH=/path/to/pjrt_c_api_cpu_plugin.so \
  cargo run --release --example mnist_mlp_jit
```

Verified on WSL2 CPU PJRT (5 epochs): `loss=1.3405 -> 0.1765`, **`test_acc=91.52%`** in **`5.01s`**.

## Verified Parity & Speed vs Python JAX `0.12.1`

- **Status / scope**: Active Python-free port of JAX `0.12.1`. `286` ops (~`18.9%` of exported JAX paths) currently have `>= 10` random-shape Python-recorded parity cases (`python_parity_suite_test`, `python_parity_suite_part2_test`: `1,242/1,242` pass), plus `1,230/1,230` across 13 concrete dtypes (`dtype_parity_suite_test`) and `56/56` live PJRT reference checks on both Tesla T4 GPU and TPU v5e (`45/46 f32` bit-exact, `10/10 bool/i32` exact).
- **Speed** (`Py / Rust`; `> 1.00×` means Rust is faster):

| Backend | Workload | Mode | Python `0.12.1` | Rust JAX | `Py / Rust` |
| --- | --- | --- | ---: | ---: | ---: |
| TPU v5e (`v0.1.3`, 5-run median) | `mm_256` (`×400`) | sync / async | `156.33` / `69.97 µs` | `151.96` / `56.87 µs` | **1.029×** / **1.230×** |
| TPU v5e (`v0.1.3`, 5-run median) | `mm_1024` (`×200`) | sync / async | `169.32` / `70.58 µs` | `165.78` / `56.02 µs` | **1.021×** / **1.260×** |
| TPU v5e (`v0.1.3`, 5-run median) | `mm_4096` (`×60`) | sync / async | `896.63` / `723.80 µs` | `874.41` / `723.53 µs` | **1.025×** / **1.000×** |
| TPU v5e (`v0.1.3`, 5-run median) | `mm_8192` (`×20`) | sync / async | `6899.30` / `6712.06 µs` | `6870.14` / `6715.26 µs` | **1.004×** / **1.000×** |
| TPU v5e (`v0.1.3`, 5-run median) | `vg_4096×2048` (`×100`) | sync / async | `270.45` / `104.47 µs` | `251.12` / `104.21 µs` | **1.077×** / **1.003×** |
| Tesla T4 GPU (`v0.1.2`, Colab) | `mm_2048×2048` (`×80`) | first / loop | `0.280 s` / `4.48 ms` | `0.180 s` / `4.11 ms` | **1.56×** / **1.09×** |
| CPU WSL2 (`v0.1.2`, same `.so`, median) | `mm_256` (`×500`) | sync / async | `437.14` / `400.46 µs` | `403.44` / `387.98 µs` | **1.084×** / **1.032×** |
| CPU WSL2 (`v0.1.2`, same `.so`, median) | `mm_2048` (`×10`) | sync | `69.86 ms` | `61.29 ms` | **1.140×** |

## License & Attribution

Licensed under the Apache License, Version 2.0 ([LICENSE](LICENSE)). See [NOTICE](NOTICE) for upstream Google JAX (`v0.12.1`), OpenXLA PJRT C API, and Abseil C++ attributions.
