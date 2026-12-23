//! Port of `jax/_src/custom_partitioning.py` (custom partitioning metadata).

use super::custom_partitioning_sharding_rule::{
    str_to_sdy_sharding_rule_with_options, SdyShardingRule, SdyShardingRuleOptions,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CustomPartitioningOptions {
    pub name: String,
    pub static_argnums: Vec<usize>,
}

impl CustomPartitioningOptions {
    pub fn new(name: impl Into<String>, mut static_argnums: Vec<usize>) -> Self {
        static_argnums.sort_unstable();
        static_argnums.dedup();
        Self {
            name: name.into(),
            static_argnums,
        }
    }

    pub fn validate_static_argnums(&self, arity: usize) -> Result<(), String> {
        if let Some(index) = self.static_argnums.iter().find(|&&index| index >= arity) {
            return Err(format!(
                "static_argnums contains argument index {index} outside the range [0, {arity})."
            ));
        }
        Ok(())
    }

    /// Validates the frontend portion of `def_partition` and resolves a text
    /// sharding rule before the native partitioner is invoked.
    pub fn define_partition(
        &self,
        decode_shardings: bool,
        sharding_rule: ShardingRuleInput,
        rule_options: SdyShardingRuleOptions,
    ) -> Result<CustomPartitioningDefinition, String> {
        let selection = match sharding_rule {
            ShardingRuleInput::None => {
                reject_rule_options(&rule_options)?;
                ShardingRuleSelection::None
            }
            ShardingRuleInput::Text(rule) => ShardingRuleSelection::Descriptor(
                str_to_sdy_sharding_rule_with_options(&rule, rule_options)?,
            ),
            ShardingRuleInput::Descriptor(rule) => {
                reject_rule_options(&rule_options)?;
                ShardingRuleSelection::Descriptor(rule)
            }
            ShardingRuleInput::Callback => {
                reject_rule_options(&rule_options)?;
                ShardingRuleSelection::DeferredCallback
            }
        };
        Ok(CustomPartitioningDefinition {
            decode_shardings,
            sharding_rule: selection,
        })
    }
}

/// Frontend-owned custom-partitioning state. Native tracing/lowering consumes
/// the stored definition after this API has validated it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CustomPartitioning {
    pub options: CustomPartitioningOptions,
    pub definition: Option<CustomPartitioningDefinition>,
}

impl CustomPartitioning {
    pub fn new(options: CustomPartitioningOptions) -> Self {
        Self {
            options,
            definition: None,
        }
    }

    pub fn def_partition(
        &mut self,
        decode_shardings: bool,
        sharding_rule: ShardingRuleInput,
        rule_options: SdyShardingRuleOptions,
    ) -> Result<(), String> {
        self.definition = Some(self.options.define_partition(
            decode_shardings,
            sharding_rule,
            rule_options,
        )?);
        Ok(())
    }
}

/// The accepted `def_partition(sharding_rule=...)` input shapes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShardingRuleInput {
    None,
    Text(String),
    Descriptor(SdyShardingRule),
    Callback,
}

/// The rule state retained by the frontend until native lowering runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShardingRuleSelection {
    None,
    Descriptor(SdyShardingRule),
    DeferredCallback,
}

/// Validated `def_partition` metadata passed to the native partitioner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CustomPartitioningDefinition {
    pub decode_shardings: bool,
    pub sharding_rule: ShardingRuleSelection,
}

/// Rejects static arguments that are still tracers before entering native
/// custom-partitioning callbacks.
pub fn reject_static_tracers(has_tracer: bool) -> Result<(), String> {
    if has_tracer {
        Err("Found a JAX Tracer object passed as an argument to a custom_partitioning function in a position indicated as static by static_argnums. ".to_owned())
    } else {
        Ok(())
    }
}

pub fn reject_callbacks_without_sharding_rule(
    has_sharding_rule: bool,
    has_propagate_user_sharding: bool,
    has_infer_sharding_from_operands: bool,
) -> Result<(), String> {
    if !has_sharding_rule
        && (has_propagate_user_sharding || has_infer_sharding_from_operands)
    {
        return Err(
            "Shardy is used, but sharding propagation callbacks instead of sharding_rule are provided. Need to provide sharding_rule to migrate to Shardy."
                .to_owned(),
        );
    }
    Ok(())
}

fn reject_rule_options(options: &SdyShardingRuleOptions) -> Result<(), String> {
    if options.factor_sizes.is_empty()
        && options.reduction_factors.is_empty()
        && options.need_replication_factors.is_empty()
        && options.permutation_factors.is_empty()
    {
        return Ok(());
    }
    Err(format!(
        "Unknown keyword arguments: factor_sizes={:?}, reduction_factors={:?}, need_replication_factors={:?}, permutation_factors={:?}",
        options.factor_sizes,
        options.reduction_factors,
        options.need_replication_factors,
        options.permutation_factors,
    ))
}
