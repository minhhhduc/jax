//! Port of `jax/tests/mutable_array_test.py`.

use std::sync::{Arc, RwLock};

#[test]
fn rust_rwlock_array_supports_in_place_updates() {
    let buf = Arc::new(RwLock::new(vec![1.0_f64, 2.0, 3.0]));
    {
        let mut w = buf.write().unwrap();
        w[1] = 42.0;
    }
    assert_eq!(*buf.read().unwrap(), vec![1.0, 42.0, 3.0]);
}
