extern crate jax;

use std::sync::Arc;

#[jax::_src::util::immutable]
struct ExternalImmutable {
    value: u64,
}

fn main() {
    let value = Arc::new(ExternalImmutable { value: 4 });
    let copied = ExternalImmutable::__deepcopy__(&value, &());
    assert!(Arc::ptr_eq(&value, &copied));
}
