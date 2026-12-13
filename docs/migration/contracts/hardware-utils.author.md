# Hardware probe fidelity

This slice ports the pure host probes in JAX 0.12.1
`jax/_src/hardware_utils.py` at the pinned baseline. It does not initialize
CUDA, HIP, PJRT, KFD, or any other native backend.

`num_available_tpu_chips_and_device_id` preserves the source glob traversal
order, `.0` PCI-function filter, trimmed vendor/device reads, recognized-ID
mapping, arbitrary-precision chip count, and last-recognized-enum result.
Missing vendor paths are filtered like `glob.glob`; errors from a path that
was actually yielded remain read failures. NVIDIA visibility and transparent
huge-page checks retain Python `exists`/trimmed-text behavior.

AMD probing preserves the `/dev/dxg` shortcut, KFD `listdir` order, existence
and file-size guards, ASCII-only property reads, `simd_count` word boundaries,
debug-versus-warning phases, and the `-1` outer-probe sentinel. `stop_at` is
represented by `BigInt`, so zero, negative, and arbitrarily large thresholds
retain the source comparison and early-return behavior. The log callback is
cloned under the handler mutex and invoked after releasing it, allowing a
reentrant callback.

`get_shm_size_in_mb` uses the platform `statvfs` adapter and preserves the
source missing/error-to-zero behavior. Function-like macros forward once to
the same implementations. The remaining native device initialization and
provider/runtime frontiers are intentionally active.
