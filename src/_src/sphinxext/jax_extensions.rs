//! Contracts from `jax/docs/sphinxext/jax_extensions.py`.

use std::fmt;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RoleLink {
    pub title: String,
    pub rawtext: String,
    pub refuri: String,
    pub internal: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ExtensionError {
    InvalidIssue(String),
}

impl fmt::Display for ExtensionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidIssue(message) => formatter.write_str(message),
        }
    }
}

impl std::error::Error for ExtensionError {}

pub fn jax_issue_role(rawtext: &str, text: &str) -> Result<RoleLink, ExtensionError> {
    let issue = text.trim_start_matches('#');
    if issue.is_empty() || !issue.chars().all(|character| character.is_ascii_digit()) {
        return Err(ExtensionError::InvalidIssue(format!(
            "Invalid content in {rawtext}: expected an issue or PR number."
        )));
    }
    Ok(RoleLink {
        title: format!("#{issue}"),
        rawtext: rawtext.to_owned(),
        refuri: format!("https://github.com/jax-ml/jax/issues/{issue}"),
        internal: true,
    })
}

fn unescape(text: &str) -> String {
    text.replace(r"\<", "<").replace(r"\>", ">").replace(r"\`", "`")
}

pub fn doi_role(text: &str) -> RoleLink {
    let text = unescape(text);
    let (title, part) = match text.rfind('<') {
        Some(open) if text.ends_with('>') => (
            text[..open].trim().to_owned(),
            text[open + 1..text.len() - 1].trim().to_owned(),
        ),
        _ => (format!("DOI:{text}"), text.clone()),
    };
    RoleLink {
        title,
        rawtext: text.clone(),
        refuri: format!("https://doi.org/{part}"),
        internal: false,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LegacyDirective {
    pub has_content: bool,
    pub optional_arguments: usize,
    pub node_class: &'static str,
}

pub const LEGACY_DIRECTIVE: LegacyDirective = LegacyDirective {
    has_content: true,
    optional_arguments: 1,
    node_class: "admonition",
};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExtensionSetup {
    pub version: &'static str,
    pub parallel_read_safe: bool,
    pub parallel_write_safe: bool,
    pub directives: &'static [&'static str],
    pub roles: &'static [&'static str],
}

pub const fn setup() -> ExtensionSetup {
    ExtensionSetup {
        version: "1.0",
        parallel_read_safe: true,
        parallel_write_safe: true,
        directives: &["legacy"],
        roles: &["jax-issue", "doi"],
    }
}
