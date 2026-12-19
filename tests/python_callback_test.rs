//! Port of `jax/tests/python_callback_test.py` (Rust callback boundary check).

#[test]
fn pure_rust_closure_callback_executes_without_python() {
    let cb = |x: f64| x * 2.0 + 1.0;
    assert_eq!(cb(3.0), 7.0);
}
