//! Contract-only model conversion runner options and report formatting.

use crate::_src::core::CoreIrError;

use super::{converters::ALL_CONVERTERS, flax_models::{unsupported, value_error}, model_harness};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelTestOptions {
    pub converters: Vec<String>,
    pub examples: Vec<String>,
    pub example_prefix: String,
    pub write_markdown: bool,
    pub fail_on_error: bool,
}

impl Default for ModelTestOptions {
    fn default() -> Self {
        Self {
            converters: ALL_CONVERTERS.iter().map(|converter| converter.name.to_owned()).collect(),
            examples: Vec::new(), example_prefix: String::new(), write_markdown: true, fail_on_error: false,
        }
    }
}

impl ModelTestOptions {
    pub fn validate(&self) -> Result<(), CoreIrError> {
        if self.converters.is_empty() { return Err(value_error("WARNING: No converters found to test! Exiting")); }
        if self.examples.iter().any(|name| !model_harness::all_harness_names().iter().any(|known| known == name)) {
            return Err(value_error("unknown model example"));
        }
        Ok(())
    }

    pub fn selected_examples<'a>(&self, names: impl IntoIterator<Item = &'a str>) -> Vec<&'a str> {
        names.into_iter().filter(|name| {
            (self.examples.is_empty() || self.examples.iter().any(|item| item == name)) &&
            (self.example_prefix.is_empty() || name.starts_with(&self.example_prefix))
        }).collect()
    }
}

pub fn validate_argv_len(len: usize) -> Result<(), CoreIrError> {
    if len > 1 { Err(value_error("Too many command-line arguments.")) } else { Ok(()) }
}

pub fn crop_convert_error(message: &str) -> String {
    let message = message.replace("\\n", "\n").replace("\\t", "\t");
    if let Some(index) = message.find("Some ops in the model are custom ops") {
        return message[index..].to_owned();
    }
    if let Some(index) = message.find("Some ops are not supported by the native TFLite runtime") {
        let rest = &message[index..];
        return rest.split_once("\nDetails:\n").map_or_else(|| rest.to_owned(), |(_, details)| {
            format!("Some ops are not supported by the native TFLite runtime\n{}", details.split_once("\n\n").map_or(details, |(ops, _)| ops))
        });
    }
    message
}

pub fn markdown_anchor(header: &str) -> String {
    let mut out = String::from("#");
    for c in header.to_ascii_lowercase().chars() {
        if c.is_ascii_alphanumeric() || c == '_' || c == '-' { out.push(c); }
        else if c == ' ' { out.push('-'); }
    }
    out
}

pub fn render_summary(results: &[(String, Vec<(String, String)>)], converters: &[String]) -> String {
    let mut out = format!("| Example | {}\n|{}\n", converters.iter().map(|name| format!("{name} |")).collect::<String>(), " --- |".repeat(converters.len() + 1));
    for (example, rows) in results {
        out.push_str(&format!("| `{example}` |"));
        for (_, error) in rows { out.push_str(if error.is_empty() { " YES |" } else { " [NO] |" }); }
        out.push('\n');
    }
    out
}

pub fn run_runtime() -> Result<(), CoreIrError> {
    Err(unsupported("jax2tf.tests.models_test_main TensorFlow/Flax runtime"))
}
