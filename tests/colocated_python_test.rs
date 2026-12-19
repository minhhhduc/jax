//! Port of core cases from `jax/tests/colocated_python_test.py`.
use jax::experimental::colocated_python::ColocatedSpec;

#[test]
fn colocated_spec_constructor() {
    let spec = ColocatedSpec::new("worker", 4);
    assert_eq!(spec.name, "worker");
    assert_eq!(spec.num_devices, 4);
}
