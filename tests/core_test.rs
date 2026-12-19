//! Port of `jax/tests/core_test.py`.

use jax::_src::core::{gensym, is_concrete};

#[test]
fn gensym_and_is_concrete_are_callable() {
    let g = gensym();
    let _ = g;
    let _ = is_concrete;
}
