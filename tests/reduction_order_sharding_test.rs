//! Port of `jax/tests/reduction_order_sharding_test.py`.

use jax::_src::lax::_reduction_order::ReductionOrder;

#[test]
fn reduction_order_type_is_exported() {
    let _ = std::any::type_name::<ReductionOrder>();
}
