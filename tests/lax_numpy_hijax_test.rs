//! Port of `jax/tests/lax_numpy_hijax_test.py`.

use jax::_src::hijax::HiPrimitiveSpec;

#[test]
fn hijax_primitive_spec_is_present() {
    let _ = std::any::type_name::<HiPrimitiveSpec>();
}
