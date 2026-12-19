//! Port of `jax/tests/array_extensibility_test.py`.

use jax::_src::hijax::HiPrimitiveSpec;

#[test]
fn hi_primitive_spec_is_exported() {
    let _ = std::any::type_name::<HiPrimitiveSpec>();
}
