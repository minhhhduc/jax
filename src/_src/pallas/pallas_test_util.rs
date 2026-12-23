//! Full source translation of `jax/_src/pallas/pallas_test_util.py`.

/// Returns `Some(reason)` if a `PallasTest` should be skipped, or `None` to run.
pub fn should_skip_pallas_test(
    interpret: bool,
    device_kind: &str,
    cuda_compute_capability_ge_9: bool,
    is_windows: bool,
) -> Option<&'static str> {
    if device_kind != "cpu" && interpret {
        return Some("Only run interpret tests on CPU.");
    }
    if !interpret {
        if device_kind == "cpu" {
            return Some("On CPU the test works only in interpret mode");
        }
        if device_kind == "cuda" && !cuda_compute_capability_ge_9 {
            return Some("Only works on GPU with capability >= sm90");
        }
        if is_windows {
            return Some("Only works on non-Windows platforms");
        }
    }
    None
}

/// Returns `Some(reason)` if a `PallasTPUTest` should be skipped, or `None` to run.
pub fn should_skip_pallas_tpu_test(interpret: bool, device_kind: &str) -> Option<&'static str> {
    if device_kind != "tpu" && !interpret {
        return Some("Test requires TPUs");
    }
    None
}
