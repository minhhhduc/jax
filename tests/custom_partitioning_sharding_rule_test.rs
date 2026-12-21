//! Port of core cases from `jax/tests/custom_partitioning_sharding_rule_test.py`.
use std::collections::BTreeMap;

use jax::_src::custom_partitioning_sharding_rule::{
    check_factor, str_to_sdy_sharding_rule, str_to_sdy_sharding_rule_with_options, ArrayDimension,
    CompoundFactor, SdyShardingRule, SdyShardingRuleOptions, BATCHING,
};

#[test]
fn sdy_sharding_rule_validation() {
    assert!(check_factor("batch_0").is_ok());
    assert!(check_factor("").is_err());
    assert!(check_factor("9abc").is_err());
    assert!(check_factor("a-b").is_err());
    assert!(
        SdyShardingRule::new(vec![vec!["m".into(), "k".into()]], vec![vec!["m".into()]]).is_ok()
    );
    assert!(SdyShardingRule::new(vec![vec!["1x".into()]], vec![]).is_err());
}

#[test]
fn sharding_rule_parser_and_options_preserve_frontend_contract() {
    let parsed = str_to_sdy_sharding_rule("...0 i j, ...1 i j -> ...i j").unwrap();
    assert_eq!(parsed.operand_mappings.len(), 2);
    assert_eq!(parsed.result_mappings.len(), 1);
    assert_eq!(
        parsed.operand_mappings[0].0[0],
        ArrayDimension::Factor(format!("{BATCHING}0"))
    );
    assert_eq!(
        parsed.result_mappings[0].0[0],
        ArrayDimension::Factor(format!("{BATCHING}0"))
    );

    let parsed = str_to_sdy_sharding_rule_with_options(
        "(i j) -> j",
        SdyShardingRuleOptions {
            factor_sizes: BTreeMap::from([(String::from("i"), 10)]),
            reduction_factors: vec![String::from("i")],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(parsed.factor_sizes.get("i"), Some(&10));
    assert_eq!(parsed.reduction_factors, ["i"]);

    assert!(CompoundFactor::new(vec![BATCHING.into(), String::from("i")]).is_err());
    assert!(str_to_sdy_sharding_rule("i ... -> j")
        .unwrap_err()
        .contains("Ellipsis can only be used at the beginning"));
    assert!(str_to_sdy_sharding_rule("i; j -> j")
        .unwrap_err()
        .contains("Unknown character"));
}
