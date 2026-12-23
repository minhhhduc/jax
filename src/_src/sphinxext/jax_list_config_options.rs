//! Contracts from `jax/docs/sphinxext/jax_list_config_options.py`.

use std::collections::BTreeSet;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ConfigOptionType {
    Named(String),
    Enum(Vec<String>),
    EnumClass(Vec<String>),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ConfigOption {
    pub name: String,
    pub option_type: ConfigOptionType,
    pub default_repr: String,
    pub help: Option<String>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FieldItem {
    pub label: String,
    pub content: String,
}

pub fn create_field_item(label: impl Into<String>, content: impl Into<String>) -> FieldItem {
    FieldItem { label: label.into(), content: content.into() }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ConfigSection {
    pub name: String,
    pub title: String,
    pub fields: Vec<FieldItem>,
    pub help: Option<String>,
}

pub const DEPRECATIONS: &[&str] = &["jax_serialization_version"];
pub const LOGGER_NAME: &str = "jax_list_config_options";

fn title_case(name: &str) -> String {
    name.replace("jax_", "_")
        .split('_')
        .filter(|part| !part.is_empty())
        .map(|part| {
            let mut chars = part.chars();
            chars.next().map_or_else(String::new, |first| first.to_uppercase().collect::<String>() + chars.as_str())
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn repr(value: &str) -> String {
    if value.parse::<f64>().is_ok() || matches!(value, "True" | "False" | "None") {
        value.to_owned()
    } else {
        format!("'{value}'")
    }
}

fn type_content(option_type: &ConfigOptionType) -> String {
    match option_type {
        ConfigOptionType::Named(name) => name.clone(),
        ConfigOptionType::Enum(values) => format!(
            "Enum values: {}",
            values.iter().map(|value| repr(value)).collect::<Vec<_>>().join(", ")
        ),
        ConfigOptionType::EnumClass(values) => format!("Enum values: {}", values.join(", ")),
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ConfigOptionDirective;

impl ConfigOptionDirective {
    pub fn run(&self, options: &[ConfigOption]) -> Vec<ConfigSection> {
        let deprecated = DEPRECATIONS.iter().copied().collect::<BTreeSet<_>>();
        let mut options = options.iter().filter(|option| !deprecated.contains(option.name.as_str())).collect::<Vec<_>>();
        options.sort_by(|left, right| left.name.cmp(&right.name));
        options
            .into_iter()
            .map(|option| ConfigSection {
                name: option.name.clone(),
                title: title_case(&option.name),
                fields: vec![
                    create_field_item("Type", type_content(&option.option_type)),
                    create_field_item("Default Value", repr(&option.default_repr)),
                    create_field_item("Configuration String", repr(&option.name)),
                    create_field_item("Environment Variable", option.name.to_uppercase()),
                ],
                help: option.help.clone(),
            })
            .collect()
    }
}

pub const fn setup() -> (&'static str, bool, bool, &'static str) {
    ("0.1", true, true, "list_config_options")
}
