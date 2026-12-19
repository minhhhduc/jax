//! Port of `jax/tests/mock_gpu_topology_test.py`.

use jax::experimental::topologies::TopologyDescription;

#[test]
fn topology_description_type_is_exported() {
    let _ = std::any::type_name::<TopologyDescription>();
}
