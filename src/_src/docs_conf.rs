//! Frontend contracts from `jax/docs/conf.py`.
//!
//! Rust owns the documentation metadata and redirect/link contracts. Sphinx,
//! Jupyter, and inventory downloads remain external documentation providers.

use std::io;
use std::path::{Path, PathBuf};

pub const PROJECT: &str = "JAX";
pub const COPYRIGHT: &str = "2024, The JAX Authors";
pub const AUTHOR: &str = "The JAX authors";
pub const VERSION: &str = "";
pub const RELEASE: &str = "";
pub const NEEDS_SPHINX: &str = "2.1";
pub const LANGUAGE: &str = "en";
pub const MAIN_DOC: &str = "index";
pub const HTML_THEME: &str = "sphinx_book_theme";
pub const HTML_LOGO: &str = "_static/jax_logo_250px.png";
pub const HTML_FAVICON: &str = "_static/favicon.png";
pub const HTMLHELP_BASENAME: &str = "JAXdoc";
pub const EPUB_TITLE: &str = PROJECT;
pub const COPYBUTTON_PROMPT_TEXT: &str = r">>> |\.\.\. |\$ |In \[\d*\]: | {2,5}\.\.\.: | {5,8}: ";
pub const AUTODOC_TYPEHINTS: &str = "description";
pub const AUTODOC_TYPEHINTS_DESCRIPTION_TARGET: &str = "all";
pub const NAPOLEAN_USE_RTYPE: bool = false;
pub const AUTOSUMMARY_GENERATE: bool = true;
pub const MYST_HEADING_ANCHORS: u8 = 3;
pub const MYST_ALL_LINKS_EXTERNAL: bool = false;
pub const NB_EXECUTION_MODE: &str = "force";
pub const NB_EXECUTION_ALLOW_ERRORS: bool = false;
pub const NB_MERGE_STREAMS: bool = true;
pub const NB_EXECUTION_SHOW_TB: bool = true;
pub const NB_EXECUTION_TIMEOUT: u64 = 100;
pub const PYGMENTS_STYLE: Option<&str> = None;
pub const COPYBUTTON_PROMPT_IS_REGEXP: bool = true;

pub const EXTENSIONS: &[&str] = &[
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.linkcode",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "matplotlib.sphinxext.plot_directive",
    "myst_nb",
    "sphinx_remove_toctrees",
    "sphinx_copybutton",
    "jax_extensions",
    "jax_list_config_options",
    "sphinx_design",
    "sphinxext.rediraffe",
    "source_include",
    "sphinxcontrib.mermaid",
];

pub const SOURCE_SUFFIX: &[&str] = &[".rst", ".ipynb", ".md"];
pub const TEMPLATES_PATH: &[&str] = &["_templates"];
pub const HTML_STATIC_PATH: &[&str] = &["_static"];
pub const HTML_CSS_FILES: &[&str] = &["style.css"];
pub const MYST_ENABLE_EXTENSIONS: &[&str] = &["dollarmath"];
pub const MYST_REF_DOMAINS: &[&str] = &["py"];
pub const REMOVE_FROM_TOCTREES: &[&str] = &["_autosummary/*"];
pub const EPUB_EXCLUDE_FILES: &[&str] = &["search.html"];
pub const SUPPRESS_WARNINGS: &[&str] = &[
    "ref.citation",
    "ref.footnote",
    "myst.header",
    "misc.highlighting_failure",
];
pub const EXCLUDE_PATTERNS: &[&str] = &[
    "build/html",
    "build/jupyter_execute",
    "notebooks/README.md",
    "README.md",
    "notebooks/*.md",
    "pallas/gpu/quickstart.md",
    "pallas/tpu/quickstart.md",
    "pallas/pipelining.md",
    "pallas/gpu/pipelining.md",
    "pallas/tpu/pipelining.md",
    "pallas/tpu/distributed.md",
    "pallas/tpu/sparse.md",
    "pallas/tpu/matmul.md",
    "pallas/tpu/core_map.md",
    "pallas/tpu/sparsecore.md",
    "pallas/tpu/fuser.md",
    "jep/9407-type-promotion.md",
    "autodidax.md",
    "autodidax2_part1.md",
    "array_refs.md",
    "hijax_custom_derivatives.md",
    "hijax_types.md",
    "parallel.md",
    "ffi.ipynb",
];
pub const NB_EXECUTION_EXCLUDE_PATTERNS: &[&str] = &[
    "notebooks/neural_network_with_tfds_data.*",
    "notebooks/Neural_Network_and_Data_Loading.*",
    "jep/9407-type-promotion.*",
    "notebooks/autodiff_remat.*",
    "notebooks/layout.*",
    "pallas/pipelining.*",
    "pallas/gpu/pipelining.*",
    "pallas/tpu/pipelining.*",
    "pallas/tpu/distributed.*",
    "pallas/tpu/sparse.*",
    "pallas/tpu/matmul.*",
    "pallas/tpu/core_map.*",
    "pallas/tpu/sparsecore.*",
    "pallas/tpu/fuser.*",
    "distributed_data_loading.*",
    "notebooks/cute_dsl_jax.*",
    "401/cute-dsl.*",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HtmlThemeOptions {
    pub show_toc_level: u8,
    pub repository_url: &'static str,
    pub use_repository_button: bool,
    pub navigation_with_keys: bool,
    pub article_header_start: &'static [&'static str],
}

pub const HTML_THEME_OPTIONS: HtmlThemeOptions = HtmlThemeOptions {
    show_toc_level: 2,
    repository_url: "https://github.com/jax-ml/jax",
    use_repository_button: true,
    navigation_with_keys: false,
    article_header_start: &["toggle-primary-sidebar.html", "breadcrumbs"],
};

pub const AUTODOC_TYPE_ALIASES: &[(&str, &str)] = &[
    ("ArrayLike", "jax.typing.ArrayLike"),
    ("DTypeLike", "jax.typing.DTypeLike"),
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IntersphinxTarget {
    pub name: &'static str,
    pub url: &'static str,
    pub inventory_file: &'static str,
}

pub const INTERSPHINX_MAPPING: &[IntersphinxTarget] = &[
    IntersphinxTarget {
        name: "array_api",
        url: "https://data-apis.org/array-api/2023.12/",
        inventory_file: "array_api.inv",
    },
    IntersphinxTarget {
        name: "python",
        url: "https://docs.python.org/3/",
        inventory_file: "python.inv",
    },
    IntersphinxTarget {
        name: "numpy",
        url: "https://numpy.org/doc/stable/",
        inventory_file: "numpy.inv",
    },
    IntersphinxTarget {
        name: "scipy",
        url: "https://scipy.github.io/devdocs/",
        inventory_file: "scipy.inv",
    },
];

pub const INVENTORY_USER_AGENT: &str = "Mozilla/5.0 (compatible; JAX-docs/1.0)";

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InventoryRequest {
    pub name: &'static str,
    pub url: String,
    pub cache_path: PathBuf,
    pub user_agent: &'static str,
}

pub fn intersphinx_cache_dir(docs_dir: impl AsRef<Path>) -> PathBuf {
    docs_dir.as_ref().join("intersphinx_cache")
}

pub fn ensure_intersphinx_cache_dir(docs_dir: impl AsRef<Path>) -> io::Result<PathBuf> {
    let path = intersphinx_cache_dir(docs_dir);
    std::fs::create_dir_all(&path)?;
    Ok(path)
}

pub fn inventory_requests(docs_dir: impl AsRef<Path>) -> Vec<InventoryRequest> {
    let cache_dir = intersphinx_cache_dir(docs_dir);
    INTERSPHINX_MAPPING
        .iter()
        .map(|target| InventoryRequest {
            name: target.name,
            url: format!("{}objects.inv", target.url),
            cache_path: cache_dir.join(target.inventory_file),
            user_agent: INVENTORY_USER_AGENT,
        })
        .collect()
}

pub const LATEX_ELEMENTS: &[(&str, &str)] = &[];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LatexDocument {
    pub source_start: &'static str,
    pub target_name: &'static str,
    pub title: &'static str,
    pub author: &'static str,
    pub document_class: &'static str,
}

pub const LATEX_DOCUMENTS: &[LatexDocument] = &[LatexDocument {
    source_start: MAIN_DOC,
    target_name: "JAX.tex",
    title: "JAX Documentation",
    author: AUTHOR,
    document_class: "manual",
}];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ManPage {
    pub source_start: &'static str,
    pub name: &'static str,
    pub description: &'static str,
    pub author: &'static str,
    pub section: u8,
}

pub const MAN_PAGES: &[ManPage] = &[ManPage {
    source_start: MAIN_DOC,
    name: "jax",
    description: "JAX Documentation",
    author: AUTHOR,
    section: 1,
}];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TexinfoDocument {
    pub source_start: &'static str,
    pub target_name: &'static str,
    pub title: &'static str,
    pub author: &'static str,
    pub menu_entry: &'static str,
    pub description: &'static str,
    pub category: &'static str,
}

pub const TEXINFO_DOCUMENTS: &[TexinfoDocument] = &[TexinfoDocument {
    source_start: MAIN_DOC,
    target_name: "JAX",
    title: "JAX Documentation",
    author: AUTHOR,
    menu_entry: "JAX",
    description: "One line description of project.",
    category: "Miscellaneous",
}];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LinkcodeInfo<'a> {
    pub domain: &'a str,
    pub module: &'a str,
    pub fullname: &'a str,
    pub source_file: Option<&'a str>,
    pub source_line: Option<usize>,
    pub source_len: usize,
}

/// Resolve a source location after the Rust-side caller has supplied the
/// provider's inspected location.
pub fn linkcode_resolve(info: LinkcodeInfo<'_>) -> Option<String> {
    if info.domain != "py"
        || info.module.is_empty()
        || info.fullname.is_empty()
        || info.module.split('.').next() != Some("jax")
    {
        return None;
    }
    let filename = info.source_file?;
    let mut url = format!("https://github.com/jax-ml/jax/blob/main/jax/{filename}");
    if let Some(line) = info.source_line.filter(|line| *line > 0) {
        url.push_str(&format!("#L{line}-L{}", line + info.source_len));
    }
    Some(url)
}

pub const REDIRAFFE_REDIRECTS: &[(&str, &str)] = &[
    ("rank_promotion_warning.rst", "101/rank_promotion_warning.rst"),
    ("notes.rst", "index.rst"),
    ("type_promotion.rst", "101/type_promotion.rst"),
    ("default_dtypes.md", "101/default_dtypes.md"),
    ("notebooks/host-offloading.ipynb", "201/memory-spaces.md"),
    ("notebooks/convolutions.ipynb", "101/convolutions.md"),
    ("custom_pytrees.md", "101/pytrees.md"),
    ("jax-primitives.md", "601/jax-primitives.md"),
    ("jaxpr.md", "601/jaxpr.md"),
    ("jax-101/01-jax-basics.md", "key-concepts.md"),
    ("jax-101/02-jitting.md", "jit-compilation.md"),
    ("jax-101/03-vectorization.md", "automatic-vectorization.md"),
    ("jax-101/04-advanced-autodiff.md", "automatic-differentiation.md"),
    ("jax-101/05-random-numbers.md", "random-numbers.md"),
    ("jax-101/05.1-pytrees.md", "pytrees.md"),
    ("jax-101/06-parallelism.md", "parallel.md"),
    ("jax-101/07-state.md", "stateful-computations.md"),
    ("jax-101/08-pjit.rst", "parallel.md"),
    ("jax-101/index.rst", "jax-101.rst"),
    ("tutorials.rst", "jax-101.rst"),
    ("notebooks/external_callbacks.md", "external-callbacks.md"),
    ("notebooks/How_JAX_primitives_work.md", "601/jax-primitives.md"),
    ("jax.extend.ffi.rst", "jax.ffi.rst"),
    ("Custom_Operation_for_GPUs.md", "ffi.md"),
    ("notebooks/quickstart.md", "quickstart.md"),
    ("quickstart.md", "notebooks/thinking_in_jax.md"),
    ("pallas/quickstart.md", "pallas/index.rst"),
    ("advanced_guide.rst", "advanced_guides.rst"),
    ("user_guides.rst", "advanced_guides.rst"),
    ("working_with_pytrees.md", "pytrees.md"),
    ("notebooks/Distributed_arrays_and_automatic_parallelization.md", "parallel.md"),
    ("notebooks/explicit-sharding.md", "parallel.md"),
    ("sharded-computation.md", "parallel.md"),
    ("new_docs/101/arrays.md", "101/arrays.md"),
    ("new_docs/101/errors.rst", "101/errors.rst"),
    ("new_docs/101/index.rst", "101/index.rst"),
    ("new_docs/101/pytrees.md", "101/pytrees.md"),
    ("new_docs/101/random.md", "101/random.md"),
    ("new_docs/101/state.md", "101/state.md"),
    ("new_docs/101/transformations.md", "101/transformations.md"),
    ("new_docs/201/aot.md", "201/aot.md"),
    ("new_docs/201/callbacks.md", "201/callbacks.md"),
    ("new_docs/201/control-flow.md", "201/control-flow.md"),
    ("new_docs/201/controlling-xla.md", "201/controlling-xla.md"),
    ("new_docs/201/debugging.md", "201/debugging.md"),
    ("new_docs/201/gpu-memory.md", "201/gpu-memory.md"),
    ("new_docs/201/index.rst", "201/index.rst"),
    ("new_docs/201/jit.md", "201/jit.md"),
    ("new_docs/201/placement.md", "201/placement.md"),
    ("new_docs/201/precision.md", "201/precision.md"),
    ("new_docs/201/profiling.md", "201/profiling.md"),
    ("new_docs/201/shard-map.md", "201/shard-map.md"),
    ("new_docs/201/sharding.md", "201/sharding.md"),
    ("new_docs/201/slow-compilation.md", "201/slow-compilation.md"),
    ("new_docs/301/cookbook.md", "301/cookbook.md"),
    ("new_docs/301/custom-derivatives.md", "301/custom-derivatives.md"),
    ("new_docs/301/custom-jvp-vjp.md", "301/custom-jvp-vjp.md"),
    ("new_docs/301/hijax-types.md", "301/hijax-types.md"),
    ("new_docs/301/index.rst", "301/index.rst"),
    ("new_docs/301/refs.md", "301/refs.md"),
    ("new_docs/301/remat.md", "301/remat.md"),
    ("new_docs/301/sharding-ad.md", "301/sharding-ad.md"),
    ("new_docs/301/vjp-objects.md", "301/vjp-objects.md"),
    ("new_docs/401/cute-dsl.md", "401/cute-dsl.md"),
    ("new_docs/401/ffi.md", "401/ffi.md"),
    ("new_docs/401/index.rst", "401/index.rst"),
    ("new_docs/401/pallas.md", "401/pallas.md"),
    ("new_docs/501/compilation-cache.md", "501/compilation-cache.md"),
    ("new_docs/501/data-loading.md", "501/data-loading.md"),
    ("new_docs/501/export.md", "501/export.md"),
    ("new_docs/501/fault-tolerance.rst", "501/fault-tolerance.rst"),
    ("new_docs/501/index.rst", "501/index.rst"),
    ("new_docs/501/multiprocess.md", "501/multiprocess.md"),
    ("new_docs/501/security.md", "501/security.md"),
    ("new_docs/501/shape-polymorphism.md", "501/shape-polymorphism.md"),
    ("new_docs/501/transfer-guard.rst", "501/transfer-guard.rst"),
    ("new_docs/index.rst", "index.rst"),
];

pub fn redirect_target(source: &str) -> Option<&'static str> {
    REDIRAFFE_REDIRECTS
        .iter()
        .find_map(|(from, to)| (*from == source).then_some(*to))
}

pub const SUPERSEDED_PAGES: &[(&str, &str)] = &[
    ("jax-101", "101/index"),
    ("key-concepts", "101/index"),
    ("notebooks/thinking_in_jax", "101/index"),
    ("beginner_guide", "101/index"),
    ("jit-compilation", "201/jit"),
    ("automatic-vectorization", "101/transformations"),
    ("automatic-differentiation", "101/transformations"),
    ("pytrees", "101/pytrees"),
    ("random-numbers", "101/random"),
    ("parallel", "201/sharding"),
    ("control-flow", "201/control-flow"),
    ("tracing", "101/transformations"),
    ("stateful-computations", "101/state"),
    ("notebooks/shard_map", "201/shard-map"),
    ("notebooks/layout", "201/sharding"),
    ("multi_process", "501/multiprocess"),
    ("fault_tolerance", "501/fault-tolerance"),
    ("security", "501/security"),
    ("distributed_data_loading", "501/data-loading"),
    ("notebooks/autodiff_cookbook", "301/cookbook"),
    ("notebooks/autodiff_remat", "301/remat"),
    ("advanced_autodiff", "301/index"),
    ("higher-order", "301/cookbook"),
    ("jacobian-vector-products", "301/cookbook"),
    ("complex-differentiation", "301/cookbook"),
    ("notebooks/Custom_derivative_rules_for_Python_code", "301/custom-jvp-vjp"),
    ("hijax_custom_derivatives", "301/custom-derivatives"),
    ("hijax_types", "301/hijax-types"),
    ("debugging", "201/debugging"),
    ("debugging/index", "201/debugging"),
    ("debugging/checkify_guide", "201/debugging"),
    ("debugging/flags", "201/debugging"),
    ("debugging/print_breakpoint", "201/debugging"),
    ("debugging/slow_tracing_compilation", "201/slow-compilation"),
    ("debugging/xla_metadata", "201/controlling-xla"),
    ("transfer_guard", "501/transfer-guard"),
    ("persistent_compilation_cache", "501/compilation-cache"),
    ("buffer_donation", "201/jit"),
    ("benchmarking", "201/profiling"),
    ("profiling", "201/profiling"),
    ("device_memory_profiling", "201/profiling"),
    ("array_refs", "101/state"),
    ("external-callbacks", "201/callbacks"),
    ("ffi", "401/ffi"),
    ("notebooks/cute_dsl_jax", "401/cute-dsl"),
    ("gradient-checkpointing", "301/remat"),
    ("aot", "201/aot"),
    ("export/index", "501/export"),
    ("export/export", "501/export"),
    ("export/shape_poly", "501/shape-polymorphism"),
    ("xla_flags", "201/controlling-xla"),
    ("async_dispatch", "201/jit"),
    ("concurrency", "501/index"),
    ("gpu_memory_allocation", "201/gpu-memory"),
    ("errors", "101/errors"),
    ("export/jax2tf", "501/export"),
    ("notebooks/neural_network_with_tfds_data", "101/index"),
    ("notebooks/Neural_Network_and_Data_Loading", "101/index"),
    ("notebooks/vmapped_log_probs", "101/transformations"),
];

pub fn superseded_target(pagename: &str) -> Option<String> {
    let target = SUPERSEDED_PAGES
        .iter()
        .find_map(|(page, target)| (*page == pagename).then_some(*target))?;
    Some(format!("{}{}.html", "../".repeat(pagename.matches('/').count()), target))
}

pub const SETUP_EVENT: &str = "html-page-context";

pub const fn setup_event() -> &'static str {
    SETUP_EVENT
}

/// Source monkeypatch contract: JAX-owned forward references stay unevaluated.
pub fn preserve_forward_ref(global_name: &str) -> bool {
    global_name.starts_with("jax")
}
