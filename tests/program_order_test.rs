//! Port of core cases from `jax/tests/program_order_test.py`.
use jax::_src::program_order::ProgramOrderOptions;

#[test]
fn program_order_validation_rules() {
    assert!(ProgramOrderOptions::new(true, true, true, vec![]).is_ok());
    assert!(ProgramOrderOptions::new(true, false, false, vec!["a".into()]).is_err());
    assert!(ProgramOrderOptions::new(false, true, false, vec![]).is_err());
}
