use std::path::Path;

use jax::_src::docs_conf::{
    ensure_intersphinx_cache_dir, intersphinx_cache_dir, inventory_requests, linkcode_resolve,
    preserve_forward_ref, redirect_target, setup_event, superseded_target, LinkcodeInfo,
    AUTODOC_TYPE_ALIASES, EXTENSIONS, HTML_THEME_OPTIONS, INTERSPHINX_MAPPING,
    NB_EXECUTION_EXCLUDE_PATTERNS, REDIRAFFE_REDIRECTS, SUPERSEDED_PAGES,
};

#[test]
fn documentation_options_preserve_source_metadata_and_filters() {
    assert_eq!(EXTENSIONS.len(), 16);
    assert_eq!(HTML_THEME_OPTIONS.show_toc_level, 2);
    assert!(HTML_THEME_OPTIONS.use_repository_button);
    assert_eq!(AUTODOC_TYPE_ALIASES[0], ("ArrayLike", "jax.typing.ArrayLike"));
    assert!(NB_EXECUTION_EXCLUDE_PATTERNS.contains(&"401/cute-dsl.*"));
    assert!(REDIRAFFE_REDIRECTS.len() > 70);
}

#[test]
fn intersphinx_requests_keep_cache_paths_and_provider_urls() {
    let root = Path::new("docs");
    assert_eq!(intersphinx_cache_dir(root), Path::new("docs/intersphinx_cache"));
    assert_eq!(INTERSPHINX_MAPPING.len(), 4);
    let requests = inventory_requests(root);
    assert_eq!(requests[0].url, "https://data-apis.org/array-api/2023.12/objects.inv");
    assert_eq!(requests[0].cache_path, Path::new("docs/intersphinx_cache/array_api.inv"));
    assert!(requests[0].user_agent.contains("JAX-docs"));
    let temp = std::env::temp_dir().join("rust-jax-docs-conf-contract");
    let created = ensure_intersphinx_cache_dir(&temp).unwrap();
    assert!(created.is_dir());
    std::fs::remove_dir_all(temp).unwrap();
}

#[test]
fn linkcode_redirect_and_superseded_page_contracts_match_source() {
    let info = LinkcodeInfo {
        domain: "py",
        module: "jax.numpy",
        fullname: "sin",
        source_file: Some("numpy/lax_numpy.py"),
        source_line: Some(10),
        source_len: 3,
    };
    assert_eq!(
        linkcode_resolve(info),
        Some("https://github.com/jax-ml/jax/blob/main/jax/numpy/lax_numpy.py#L10-L13".to_owned())
    );
    assert!(linkcode_resolve(LinkcodeInfo { domain: "rs", ..info }).is_none());
    assert_eq!(redirect_target("quickstart.md"), Some("notebooks/thinking_in_jax.md"));
    assert_eq!(superseded_target("debugging/flags"), Some("../201/debugging.html".to_owned()));
    assert!(superseded_target("missing").is_none());
    assert_eq!(SUPERSEDED_PAGES.len(), 59);
}

#[test]
fn setup_and_forward_reference_contracts_are_source_shaped() {
    assert_eq!(setup_event(), "html-page-context");
    assert!(preserve_forward_ref("jax.typing.ArrayLike"));
    assert!(!preserve_forward_ref("numpy.ndarray"));
}
