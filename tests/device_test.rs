//! Port of `jax/tests/device_test.py`.

use jax::_src::xla_bridge::{device_count, devices, local_device_count, local_devices, process_index};

#[test]
fn xla_bridge_device_queries_are_exported() {
    let _ = devices;
    let _ = local_devices;
    let _ = device_count;
    let _ = local_device_count;
    let _ = process_index;
}
