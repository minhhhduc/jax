//! Port of `jax/tests/aot_test.py`.

use jax::_src::stages::{Compiled, Lowered, Wrapped};

#[test]
fn aot_stage_types_are_exported() {
    let _ = std::any::type_name::<Wrapped>();
    let _ = std::any::type_name::<Lowered>();
    let _ = std::any::type_name::<Compiled>();
}
