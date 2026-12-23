//! Port of core cases from `jax/tests/overlap_test.py`.
use jax::experimental::overlap::{
    is_overlap_enabled, program_order_options, with_overlap,
};

#[test]
fn overlap_guard_restores_previous_state() {
    assert!(!is_overlap_enabled());
    {
        let _g = with_overlap(true);
        assert!(is_overlap_enabled());
    }
    assert!(!is_overlap_enabled());
}

#[test]
fn overlap_guard_nests_and_restores_each_previous_value() {
    let _outer = with_overlap(true);
    assert!(is_overlap_enabled());
    {
        let _inner = with_overlap(false);
        assert!(!is_overlap_enabled());
    }
    assert!(is_overlap_enabled());
}

#[test]
fn program_order_contract_validates_options() {
    let options = program_order_options(true, (false, false), vec![]).unwrap();
    assert!(options.enforce);
    assert!(program_order_options(true, (false, false), vec!["x".into()]).is_err());
    assert!(program_order_options(false, (true, false), vec![]).is_err());
    let options = program_order_options(false, (false, false), vec!["x".into()]).unwrap();
    assert_eq!(options.exclude_argnames, ["x"]);
}
