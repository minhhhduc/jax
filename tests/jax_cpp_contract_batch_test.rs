#[path = "../examples/jax_cpp/prog.rs"]
#[allow(dead_code)]
mod prog;

#[test]
fn jax_cpp_contract_preserves_dot_and_division() {
    assert_eq!(prog::apply(&[1.0, 2.0], (1, 2), &[3.0, 4.0], (2, 1), 2.0).unwrap(), vec![5.5]);
    assert!(prog::apply(&[1.0], (1, 1), &[1.0], (1, 1), 0.0).is_err());
}
