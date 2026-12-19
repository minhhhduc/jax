//! Port of `jax/_src/custom_partitioning_sharding_rule.py` (SDY sharding rule metadata).

/// Validates a factor name (starts with ASCII letter, contains only ASCII alphanumeric or `_`).
pub fn check_factor(factor: &str) -> Result<(), String> {
    let mut chars = factor.chars();
    let Some(first) = chars.next() else {
        return Err("Factor name cannot be empty".to_owned());
    };
    if !first.is_ascii_alphabetic() {
        return Err(format!(
            "Factor names have to start with a letter, but got '{first}'"
        ));
    }
    for ch in chars {
        if ch != '_' && !ch.is_ascii_alphanumeric() {
            return Err(format!("Unknown character '{ch}'"));
        }
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SdyShardingRule {
    pub operand_mappings: Vec<Vec<String>>,
    pub result_mappings: Vec<Vec<String>>,
}

impl SdyShardingRule {
    pub fn new(
        operand_mappings: Vec<Vec<String>>,
        result_mappings: Vec<Vec<String>>,
    ) -> Result<Self, String> {
        for group in operand_mappings.iter().chain(result_mappings.iter()) {
            for factor in group {
                check_factor(factor)?;
            }
        }
        Ok(Self {
            operand_mappings,
            result_mappings,
        })
    }
}
