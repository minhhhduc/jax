use std::collections::BTreeSet;

use jax::docs::jep;

#[test]
fn active_jep_directory_contract_is_complete() {
    let contract = jep::jep_contract();
    assert!(contract.sequencing_effects && contract.remat_policies);
    assert!(contract.typing_protocols && contract.shard_map_specs && contract.jex_native_boundary);
    assert!(contract.shard_map_transpose && contract.custom_derivatives);
    assert!(contract.pluggable_prng && contract.array_protocol && contract.stateful_rng);
    assert!(contract.custom_vjp_update && contract.omnistaging_jaxpr);
    assert!(contract.typed_keys && contract.type_promotion);
    assert_eq!(jep::JEP_DOCS.len(), 14);
    assert!(jep::JEP_EXPORTS.contains(&"jax.random.key"));
}

#[test]
fn jep_frontends_reuse_prng_typing_and_effect_contracts() {
    let spec = jep::default_prng_impl();
    assert_eq!(spec.name(), "threefry2x32");
    assert_eq!(spec.key_shape(), &[2]);
    assert!(jep::PRNGKey(7, None).is_ok());
    assert!(jep::resolve_prng_impl(Some("invalid")).is_err());
    assert!(jep::DTypeLike::name("float32").provider_dtype().is_err());
    assert!(jep::DeprecatedArg::new().same_identity(&jep::DeprecatedArg::new()) == false);
    assert!(jep::Effects::new().is_empty());
}

#[test]
fn jep_frontends_reuse_sharding_derivative_rng_and_promotion_helpers() {
    let options = jep::ShardMapOptions::new(true, ["i"]).unwrap();
    assert_eq!(options.auto_axes, vec!["i"]);
    let axes = jep::selected_manual_axes(&["i".into(), "j".into()], &BTreeSet::from(["i".into()])).unwrap();
    assert_eq!(axes, BTreeSet::from(["i".to_owned()]));
    assert_eq!(jep::normalize_nondiff_argnums(vec![2, 1, 2]), vec![1, 2]);
    assert_eq!(jep::promoted_dtype(jep::DType::Int32, jep::DType::Float32).unwrap(), jep::DType::Float32);
    assert_eq!(jep::stateful_key_count(0, &[2, 3]).unwrap(), 6);
    assert_eq!(
        jep::canonicalize_size(None, &[&[2usize, 1][..], &[1usize, 3][..]]).unwrap(),
        vec![2, 3]
    );
}
