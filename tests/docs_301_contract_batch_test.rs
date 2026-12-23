use std::collections::BTreeMap;

use jax::docs::docs_301 as docs;

#[test]
fn docs_301_directory_contract_is_complete() {
    let contract = docs::docs_301_contract();
    assert!(contract.custom_jvp && contract.custom_vjp && contract.nondiff_args);
    assert!(contract.symbolic_zeros && contract.generic_batching && contract.optimize_remat);
    assert!(contract.hijax && contract.gradient_accumulators && contract.linearization);
    assert!(contract.batching);
    assert_eq!(docs::DOCS_301.len(), 2);
    assert!(docs::docs_301_exported("custom_jvp"));
    assert!(docs::docs_301_exported("HiPrim"));
    assert!(docs::docs_301_exported("generic_batching"));
}

#[test]
fn custom_derivative_options_preserve_source_contracts() {
    let jvp = docs::custom_jvp(|x: f64| x * x)
        .with_nondiff_argnums(vec![3, 1, 3])
        .defjvp_with_symbolic_zeros(|x: f64, dx: f64| (x * x, 2.0 * x * dx), true);
    assert_eq!(jvp.nondiff_argnums(), &[1, 3]);
    assert!(jvp.symbolic_zeros() && jvp.has_jvp());
    assert_eq!(jvp.call(3.0), 9.0);
    assert_eq!(jvp.call_jvp(3.0, 2.0).unwrap(), (9.0, 12.0));

    let vjp = docs::custom_vjp(|x: f64| x * x * x)
        .with_nondiff_argnums(vec![2, 0, 2])
        .defvjp_with_options(
            |x: f64| (x * x * x, x),
            |res: f64, cotangent: f64| 3.0 * res * cotangent,
            false,
            true,
            true,
        )
        .unwrap();
    assert_eq!(vjp.nondiff_argnums(), &[0, 2]);
    assert!(vjp.has_vjp() && vjp.optimize_remat() && vjp.generic_batching());
    assert_eq!(vjp.call_fwd(2.0).unwrap(), (8.0, 2.0));
    assert_eq!(vjp.call_bwd(2.0, 3.0).unwrap(), 18.0);
    assert!(docs::custom_vjp(|x: f64| x)
        .defvjp_with_options(|x: f64| (x, x), |res: f64, ct: f64| res + ct, true, true, false)
        .is_err());
    assert!(docs::validate_defjvps(&[0]).is_err());
}

#[test]
fn hijax_contract_preserves_primitive_and_shape_boundaries() {
    let mut params = BTreeMap::new();
    params.insert("scale".to_owned(), "2".to_owned());
    params.insert("_hidden".to_owned(), "ignored".to_owned());
    let prim = docs::HiPrim::from_contract(
        "Mul",
        Some(vec!["f32[2]".to_owned()]),
        Some("f32[2]".to_owned()),
        Some(params),
        false,
    )
    .unwrap();
    assert_eq!(prim.repr(), "Mul");
    assert_eq!(prim.pp_params().len(), 1);
    assert!(prim.dce(&[false]).is_none() && prim.dce(&[true]).is_some());
    assert_eq!(
        docs::unmap_avals(3, &[vec![2, 3]], &[Some(1)]).unwrap(),
        vec![vec![2]]
    );
    assert_eq!(
        docs::bdims_at_front(3, &[vec![2, 3]], &[Some(1)]).unwrap(),
        vec![vec![3, 2]]
    );
    assert!(docs::HiType::new("T").lo_ty().is_err());
}
