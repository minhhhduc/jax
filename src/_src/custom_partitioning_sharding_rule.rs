//! Front-end contract for `jax/_src/custom_partitioning_sharding_rule.py`.

use std::collections::BTreeMap;
use std::fmt;

/// The internal marker used by JAX after replacing a leading `...`.
pub const BATCHING: &str = "\u{2026}";
pub const BATCHING_DIM_FACTOR_PREFIX: &str = "?";

fn is_batching(factor: &str) -> bool {
    factor == BATCHING
        || factor
            .strip_prefix(BATCHING)
            .is_some_and(|suffix| !suffix.is_empty() && suffix.chars().all(|c| c.is_ascii_digit()))
}

pub fn is_batching_factor(factor: &str) -> bool {
    is_batching(factor)
}

pub fn get_batching_group(factor: &str) -> Option<String> {
    if !is_batching(factor) {
        return None;
    }
    Some(factor.strip_prefix(BATCHING).unwrap_or_default().to_owned())
}

pub fn get_batching_dim_factor_name(batch_group: &str, batch_dim_order: usize) -> String {
    format!("{BATCHING_DIM_FACTOR_PREFIX}{batch_group}_{batch_dim_order}")
}

/// Validates a factor name (starts with a letter, contains only letters, digits, or `_`).
pub fn check_factor(factor: &str) -> Result<(), String> {
    let mut chars = factor.chars();
    let Some(first) = chars.next() else {
        return Err("Factor name cannot be empty".to_owned());
    };
    if !first.is_alphabetic() {
        return Err(format!(
            "Factor names have to start with a letter, but got '{first}'"
        ));
    }
    for ch in chars {
        if ch != '_' && !ch.is_alphanumeric() {
            return Err(format!("Unknown character '{ch}'"));
        }
    }
    Ok(())
}

/// A dimension represented by two or more factors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompoundFactor(pub Vec<String>);

impl CompoundFactor {
    pub fn new(factors: Vec<String>) -> Result<Self, String> {
        if factors.len() < 2 {
            return Err("A compound factor should contain at least two factors".to_owned());
        }
        for factor in &factors {
            if is_batching(factor) {
                return Err("Ellipsis can't be used in a compound factor".to_owned());
            }
            check_factor(factor)?;
        }
        Ok(Self(factors))
    }
}

/// One dimension in an [`ArrayMapping`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArrayDimension {
    Factor(String),
    Compound(CompoundFactor),
}

/// The factor mapping for one operand or result value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArrayMapping(pub Vec<ArrayDimension>);

impl ArrayMapping {
    pub fn new(dim_mappings: Vec<ArrayDimension>) -> Result<Self, String> {
        for (index, dimension) in dim_mappings.iter().enumerate() {
            if let ArrayDimension::Factor(factor) = dimension {
                if is_batching(factor) {
                    if index != 0 {
                        return Err(
                            "Ellipsis can only be used at the beginning of a dimension".to_owned()
                        );
                    }
                } else {
                    check_factor(factor)?;
                }
            }
        }
        Ok(Self(dim_mappings))
    }

    fn from_factors(factors: Vec<String>) -> Result<Self, String> {
        Self::new(factors.into_iter().map(ArrayDimension::Factor).collect())
    }
}

/// Options accepted by [`str_to_sdy_sharding_rule_with_options`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SdyShardingRuleOptions {
    pub factor_sizes: BTreeMap<String, usize>,
    pub reduction_factors: Vec<String>,
    pub need_replication_factors: Vec<String>,
    pub permutation_factors: Vec<String>,
}

/// A validated Shardy sharding rule descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SdyShardingRule {
    pub operand_mappings: Vec<ArrayMapping>,
    pub result_mappings: Vec<ArrayMapping>,
    pub factor_sizes: BTreeMap<String, usize>,
    pub reduction_factors: Vec<String>,
    pub need_replication_factors: Vec<String>,
    pub permutation_factors: Vec<String>,
}

impl SdyShardingRule {
    /// Compatibility constructor for rules made only from whole-dimension factors.
    pub fn new(
        operand_mappings: Vec<Vec<String>>,
        result_mappings: Vec<Vec<String>>,
    ) -> Result<Self, String> {
        let operand_mappings = operand_mappings
            .into_iter()
            .map(ArrayMapping::from_factors)
            .collect::<Result<Vec<_>, _>>()?;
        let result_mappings = result_mappings
            .into_iter()
            .map(ArrayMapping::from_factors)
            .collect::<Result<Vec<_>, _>>()?;
        Self::from_mappings(
            operand_mappings,
            result_mappings,
            SdyShardingRuleOptions::default(),
        )
    }

    pub fn from_mappings(
        operand_mappings: Vec<ArrayMapping>,
        result_mappings: Vec<ArrayMapping>,
        options: SdyShardingRuleOptions,
    ) -> Result<Self, String> {
        let mut factors_inferrable = BTreeMap::<String, bool>::new();
        for mapping in operand_mappings.iter().chain(result_mappings.iter()) {
            for dimension in &mapping.0 {
                match dimension {
                    ArrayDimension::Factor(factor) => {
                        factors_inferrable.insert(factor.clone(), true);
                    }
                    ArrayDimension::Compound(compound) => {
                        for factor in &compound.0 {
                            factors_inferrable.entry(factor.clone()).or_insert(false);
                        }
                    }
                }
            }
        }

        for factor in options.factor_sizes.keys() {
            if !factors_inferrable.contains_key(factor) {
                return Err(format!(
                    "Factor {factor} is not used in the rule, but size is provided"
                ));
            }
        }
        for (factor, inferable) in &factors_inferrable {
            if !inferable && !options.factor_sizes.contains_key(factor) {
                return Err(format!(
                    "Factor {factor} is only used in compound factors; must specify its size"
                ));
            }
            if *inferable && options.factor_sizes.contains_key(factor) {
                return Err(format!(
                    "Factor {factor} represents a whole dimension; do not specify its size"
                ));
            }
        }

        let mut special_factors = BTreeMap::<String, &'static str>::new();
        for (kind, factors) in [
            ("reduction_factors", &options.reduction_factors),
            (
                "need_replication_factors",
                &options.need_replication_factors,
            ),
            ("permutation_factors", &options.permutation_factors),
        ] {
            let mut seen = BTreeMap::new();
            for factor in factors {
                if seen.insert(factor, ()).is_some() {
                    return Err(format!("{kind} contains duplicated factors"));
                }
                if !factors_inferrable.contains_key(factor) {
                    return Err(format!("Factor {factor} in {kind} is not used in the rule"));
                }
                if let Some(previous_kind) = special_factors.insert(factor.clone(), kind) {
                    return Err(format!(
                        "Factor {factor} can only be in one of the reduction, need replication, or permutation factor sets (already in {previous_kind})"
                    ));
                }
            }
        }

        Ok(Self {
            operand_mappings,
            result_mappings,
            factor_sizes: options.factor_sizes,
            reduction_factors: options.reduction_factors,
            need_replication_factors: options.need_replication_factors,
            permutation_factors: options.permutation_factors,
        })
    }
}

impl fmt::Display for SdyShardingRule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "SdyShardingRule({:?}, {:?}, {:?})",
            self.operand_mappings, self.result_mappings, self.factor_sizes
        )?;
        for (kind, factors) in [
            ("reduction_factors", &self.reduction_factors),
            ("need_replication_factors", &self.need_replication_factors),
            ("permutation_factors", &self.permutation_factors),
        ] {
            if !factors.is_empty() {
                write!(f, " {kind}={factors:?}")?;
            }
        }
        Ok(())
    }
}

fn parse_values(rule: &str) -> Result<Vec<ArrayMapping>, String> {
    if rule.is_empty() {
        return Ok(vec![ArrayMapping::new(Vec::new())?]);
    }

    let mut all_values = Vec::new();
    let mut value = Vec::new();
    let mut current_factor: Option<String> = None;
    let mut current_compound: Option<Vec<String>> = None;
    let chars: Vec<char> = rule.chars().collect();
    let mut index = 0;

    let push_factor = |value: &mut Vec<ArrayDimension>,
                       current_compound: &mut Option<Vec<String>>,
                       factor: String| {
        if let Some(compound) = current_compound {
            compound.push(factor);
        } else {
            value.push(ArrayDimension::Factor(factor));
        }
    };

    while index < chars.len() {
        let ch = chars[index];
        index += 1;
        if ch == BATCHING.chars().next().unwrap() {
            if current_factor.is_some() || current_compound.is_some() || !value.is_empty() {
                return Err("Ellipsis can only be used at the beginning of a dimension".to_owned());
            }
            let start = index;
            while index < chars.len() && chars[index].is_ascii_digit() {
                index += 1;
            }
            let group = if start == index {
                "0".to_owned()
            } else {
                let digits: String = chars[start..index].iter().collect();
                let normalized = digits.trim_start_matches('0');
                if normalized.is_empty() {
                    "0".to_owned()
                } else {
                    normalized.to_owned()
                }
            };
            push_factor(
                &mut value,
                &mut current_compound,
                format!("{BATCHING}{group}"),
            );
            continue;
        }

        if ch == '(' || ch == ')' || ch == ',' || ch == ' ' {
            if let Some(factor) = current_factor.take() {
                push_factor(&mut value, &mut current_compound, factor);
            }
            match ch {
                '(' => {
                    if current_compound.is_some() {
                        return Err(
                            "Compound factors should be one level, nested brackets are not allowed"
                                .to_owned(),
                        );
                    }
                    current_compound = Some(Vec::new());
                }
                ')' => {
                    let Some(factors) = current_compound.take() else {
                        return Err("Brackets are not balanced".to_owned());
                    };
                    value.push(ArrayDimension::Compound(CompoundFactor::new(factors)?));
                }
                ',' => {
                    all_values.push(ArrayMapping::new(value)?);
                    value = Vec::new();
                }
                ' ' => {}
                _ => unreachable!(),
            }
        } else if ch == '_' || ch.is_ascii_digit() || ch.is_alphabetic() {
            if let Some(factor) = &mut current_factor {
                factor.push(ch);
            } else {
                current_factor = Some(ch.to_string());
            }
        } else {
            return Err(format!("Unknown character '{ch}'"));
        }
    }

    if current_compound.is_some() {
        return Err(format!("Brackets are not balanced in rule: '{rule}'"));
    }
    if let Some(factor) = current_factor {
        push_factor(&mut value, &mut current_compound, factor);
    }
    all_values.push(ArrayMapping::new(value)?);
    Ok(all_values)
}

fn parse_rule(rule: &str) -> Result<(Vec<ArrayMapping>, Vec<ArrayMapping>), String> {
    let normalized = rule.split_whitespace().collect::<Vec<_>>().join(" ");
    if normalized.contains(BATCHING) {
        return Err(format!("Unknown character '{BATCHING}'"));
    }
    let mut normalized = normalized;
    if normalized.contains('.') {
        normalized = normalized.replace("...", BATCHING);
        if normalized.contains('.') {
            return Err("Character '.' must be used inside ellipsis '...'".to_owned());
        }
    }
    let mut parts = normalized.split("->");
    let Some(operands) = parts.next() else {
        return Err(format!("There is no -> in rule: '{normalized}'"));
    };
    let Some(results) = parts.next() else {
        return Err(format!("There is no -> in rule: '{normalized}'"));
    };
    if parts.next().is_some() {
        return Err(format!("There is no -> in rule: '{normalized}'"));
    }
    Ok((parse_values(operands)?, parse_values(results)?))
}

/// Parses an Einsum-like rule with default factor options.
pub fn str_to_sdy_sharding_rule(rule: &str) -> Result<SdyShardingRule, String> {
    str_to_sdy_sharding_rule_with_options(rule, SdyShardingRuleOptions::default())
}

/// Parses an Einsum-like rule and validates its factor options.
pub fn str_to_sdy_sharding_rule_with_options(
    rule: &str,
    options: SdyShardingRuleOptions,
) -> Result<SdyShardingRule, String> {
    let (operand_mappings, result_mappings) = parse_rule(rule)?;
    SdyShardingRule::from_mappings(operand_mappings, result_mappings, options)
}
