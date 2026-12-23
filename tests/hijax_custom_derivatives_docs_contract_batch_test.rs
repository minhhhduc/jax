use jax::_src::hijax_examples::{
    clip_gradient, fixed_point, newton_sqrt, positive_function_derivative, sin_times_y,
    sin_times_y_jvp, sin_times_y_vjp, stable_log1pexp, stable_log1pexp_derivative,
    DerivativeRuleContract,
};
use jax::docs::hijax_custom_derivatives::{notebook_contract, NOTEBOOK_EXPORTS};

#[test]
fn notebook_contract_covers_custom_derivative_transforms() {
    let contract = notebook_contract();
    assert!(contract.custom_jvp && contract.custom_vjp && contract.batching);
    assert!(contract.linearization && contract.residuals && contract.zero_cotangents);
    assert!(NOTEBOOK_EXPORTS.contains(&"SinTimesY"));
}

#[test]
fn derivative_rule_metadata_preserves_hijax_transform_contracts() {
    let rule = DerivativeRuleContract::new("SinTimesY", 2, true, true, false, 2).unwrap();
    assert_eq!(rule.input_count, 2);
    assert!(rule.has_vjp && rule.has_jvp);
    assert!(DerivativeRuleContract::new("invalid", 0, false, false, false, 0).is_err());
}

#[test]
fn custom_jvp_vjp_and_clipping_formulas_match_source_rules() {
    assert!((sin_times_y(0.5, 2.0) - 0.958_851).abs() < 1e-5);
    assert!((sin_times_y_jvp(0.5, 2.0, 1.0, 0.25) - (0.5_f64.cos() * 2.0 + 0.5_f64.sin() * 0.25)).abs() < 1e-12);
    assert_eq!(sin_times_y_vjp(0.5, 2.0, 3.0).1, 0.5_f64.sin() * 3.0);
    assert_eq!(clip_gradient(3.0, -0.75, 0.75).unwrap(), 0.75);
    assert!(clip_gradient(0.0, 1.0, -1.0).is_err());
}

#[test]
fn stable_and_implicit_derivative_contracts_preserve_edges() {
    assert!((stable_log1pexp(100.0) - 100.0).abs() < 1e-12);
    assert!((stable_log1pexp_derivative(100.0) - 1.0).abs() < 1e-12);
    assert!((positive_function_derivative(0.0).unwrap() - 1.0).abs() < 1e-12);
    assert!((newton_sqrt(2.0).unwrap() - 2.0_f64.sqrt()).abs() < 1e-6);
    assert!(fixed_point(|_, x| x + 1.0, 0.0, 0.0, 3).is_err());
}
