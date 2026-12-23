use jax::docs::notebooks::autodiff_cookbook as cookbook;
use jax::docs::notebooks::autodiff_remat as remat;
use jax::docs::notebooks::Custom_derivative_rules_for_Python_code as custom;

#[test]
fn autodiff_cookbook_contract_covers_transform_families() {
    let contract = cookbook::notebook_contract();
    assert!(contract.reverse_mode && contract.forward_mode && contract.jacobians);
    assert!(contract.hessians && contract.staging && contract.batching && contract.numerical_checks);
    assert!(cookbook::NOTEBOOK_EXPORTS.contains(&"hvp"));
    cookbook::validate_grad_contract(
        &[0],
        &[cookbook::DType::Float32],
        &[],
        cookbook::DType::Float32,
        false,
        false,
    )
    .unwrap();
    assert!(cookbook::validate_grad_contract(&[], &[], &[], cookbook::DType::Float32, false, false).is_err());
}

#[test]
fn remat_notebook_contract_preserves_policy_and_name_surface() {
    let contract = remat::notebook_contract();
    assert!(contract.checkpoint_binding && contract.save_policies && contract.named_residuals);
    assert!(contract.forward_reverse_ad && contract.nested_checkpointing);
    assert!(contract.native_recomputation_boundary);
    assert!(remat::NOTEBOOK_EXPORTS.contains(&"checkpoint_policies"));
    let primitive = jax::_src::core::PrimitiveRef::from(&jax::_src::core::primitive("add"));
    let params = jax::_src::core::JaxprParams::default();
    let call = remat::PolicyCall {
        primitive: &primitive,
        avals: &[],
        params: &params,
    };
    assert_eq!(
        remat::checkpoint_dots()(&call),
        remat::dots_saveable()(&call)
    );
}

#[test]
fn custom_derivative_notebook_contract_uses_shared_jvp_vjp_wrappers() {
    let contract = custom::notebook_contract();
    assert!(contract.custom_jvp && contract.custom_vjp && contract.nondiff_args);
    assert!(contract.symbolic_zeros && contract.batching && contract.implicit_differentiation);
    assert!(contract.checkpointing);
    let jvp = custom::custom_jvp(|x: f64| x * x)
        .with_nondiff_argnums(vec![2, 1, 2])
        .defjvp(|x: f64, dx: f64| (x * x, 2.0 * x * dx));
    assert_eq!(jvp.nondiff_argnums(), &[1, 2]);
    assert_eq!(jvp.call_jvp(3.0, 2.0).unwrap(), (9.0, 12.0));
    let vjp = custom::custom_vjp(|x: f64| x * x).defvjp(
        |x: f64| (x * x, x),
        |x: f64, g: f64| 2.0 * x * g,
    );
    assert_eq!(vjp.call_bwd(3.0, 2.0).unwrap(), 12.0);
}

#[test]
fn custom_derivative_helpers_preserve_source_edge_contracts() {
    assert!((custom::sin_times_y(0.5, 2.0) - 0.958_851).abs() < 1e-5);
    assert!((custom::stable_log1pexp(100.0) - 100.0).abs() < 1e-12);
    assert!(custom::clip_gradient(0.0, 1.0, -1.0).is_err());
    assert!((custom::newton_sqrt(2.0).unwrap() - 2.0_f64.sqrt()).abs() < 1e-6);
    assert!(custom::DerivativeRuleContract::new("invalid", 0, false, false, false, 0).is_err());
}
