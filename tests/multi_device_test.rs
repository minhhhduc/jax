//! Port of `jax/tests/multi_device_test.py`.

use jax::_src::xla_bridge::{device_count, local_device_count};

#[test]
fn multi_device_query_functions_are_exported() {
    let _ = device_count;
    let _ = local_device_count;
}
