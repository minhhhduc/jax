//! First-use initialization of the host-type registry.
//!
//! The source installs its abstractifiers at module import; the port must do
//! the same before any `typeof_value`/`typecheck` lookup, and concurrent first
//! callers must observe a fully populated registry.

use std::sync::Arc;
use std::thread;

use jax::_src::core::{CoreIrValue, ShapedArray, typeof_value};

fn value_of<T: Send + Sync + 'static>(value: T) -> CoreIrValue {
    Arc::new(value) as CoreIrValue
}

#[test]
fn concurrent_first_use_sees_every_registration() {
    let workers: Vec<_> = (0..8)
        .map(|_| {
            thread::spawn(|| {
                let actual = typeof_value(&value_of(7_i64)).expect("int mapping installed");
                assert_eq!(
                    actual.comparison().expect("shaped comparison").dtype,
                    jax::_src::dtypes::DType::Int32
                );
                typeof_value(&value_of(1.5_f64)).expect("float mapping installed");
                assert!(jax::_src::core::is_literalable(&value_of(7_i64)));
                assert!(!jax::_src::core::typecheck(
                    &jax::_src::core::AbstractValueRef::new(ShapedArray::new(
                        Vec::new(),
                        jax::_src::dtypes::DType::Float32,
                        false
                    )),
                    &value_of(7_i64),
                ));
            })
        })
        .collect();
    for worker in workers {
        worker.join().expect("worker completes without a panic");
    }
}
