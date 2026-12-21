//! Port of core cases from `jax/tests/custom_partitioning_test.py`.
use std::collections::BTreeMap;

use jax::_src::custom_partitioning::{
    reject_static_tracers, CustomPartitioning, ShardingRuleInput, ShardingRuleSelection,
};
use jax::_src::custom_partitioning_sharding_rule::SdyShardingRuleOptions;
use jax::experimental::custom_partitioning::CustomPartitioningOptions;

#[test]
fn custom_partitioning_options_preserve_fields() {
    let opts = CustomPartitioningOptions::new("part_fn", vec![0, 2]);
    assert_eq!(opts.name, "part_fn");
    assert_eq!(opts.static_argnums, vec![0, 2]);
}

#[test]
fn custom_partitioning_definition_resolves_frontend_rule_contract() {
    let opts = CustomPartitioningOptions::new("part_fn", vec![0]);
    let definition = opts
        .define_partition(
            true,
            ShardingRuleInput::Text("(i j) -> j".into()),
            SdyShardingRuleOptions {
                factor_sizes: BTreeMap::from([(String::from("i"), 8)]),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(definition.decode_shardings);
    assert!(matches!(
        definition.sharding_rule,
        ShardingRuleSelection::Descriptor(_)
    ));

    let deferred = opts
        .define_partition(false, ShardingRuleInput::Callback, Default::default())
        .unwrap();
    assert_eq!(
        deferred.sharding_rule,
        ShardingRuleSelection::DeferredCallback
    );

    let error = opts
        .define_partition(
            false,
            ShardingRuleInput::Callback,
            SdyShardingRuleOptions {
                permutation_factors: vec!["i".into()],
                ..Default::default()
            },
        )
        .unwrap_err();
    assert!(error.contains("Unknown keyword arguments"));
    assert!(reject_static_tracers(false).is_ok());
    assert!(reject_static_tracers(true)
        .unwrap_err()
        .contains("JAX Tracer object"));

    let mut custom = CustomPartitioning::new(opts);
    custom
        .def_partition(false, ShardingRuleInput::None, Default::default())
        .unwrap();
    assert_eq!(
        custom.definition.unwrap().sharding_rule,
        ShardingRuleSelection::None
    );
}
