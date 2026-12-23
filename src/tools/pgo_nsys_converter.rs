//! Port of `jax/tools/pgo_nsys_converter.py` (PGO kernel duration summary helpers).

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PgoConverterOptions {
    pub profile_path: String,
    pub post_process: bool,
    pub pgle_output_path: String,
}

impl PgoConverterOptions {
    pub fn new(profile_path: impl Into<String>) -> Self {
        Self {
            profile_path: profile_path.into(),
            post_process: true,
            pgle_output_path: "/opt/paxml/workspace/lhs_pbtxt/temp.pbtxt".into(),
        }
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        if self.profile_path.is_empty() {
            Err("profile_path is required")
        } else if self.pgle_output_path.is_empty() {
            Err("pgle_output_path is required")
        } else {
            Ok(())
        }
    }
}

pub const PGO_NSYS_CONVERTER_PUBLIC_EXPORTS: &[&str] = &[
    "PgoConverterOptions",
    "KernelProfileEntry",
    "aggregate_kernel_durations",
    "report_name",
    "parse_kernel_name",
];

pub fn has_pgo_nsys_converter_export(name: &str) -> bool {
    PGO_NSYS_CONVERTER_PUBLIC_EXPORTS.contains(&name)
}

pub fn report_name(help_reports: &str) -> &'static str {
    if help_reports.contains("nvtx_kern_sum") {
        "nvtx_kern_sum"
    } else {
        "nvtxkernsum"
    }
}

pub fn parse_kernel_name(nvtx_range: &str) -> Option<&str> {
    let start = nvtx_range.find("hlo_op=")? + "hlo_op=".len();
    let end = nvtx_range[start..].rfind('#')? + start;
    Some(&nvtx_range[start..end])
}

#[derive(Debug, Clone, PartialEq)]
pub struct KernelProfileEntry {
    pub name: String,
    pub duration_ns: u64,
}

/// Selects the maximum instruction cost per kernel name, matching `--post_process`.
pub fn aggregate_kernel_durations(entries: &[KernelProfileEntry]) -> Vec<(String, u64)> {
    let mut totals = std::collections::BTreeMap::<String, u64>::new();
    for e in entries {
        let total = totals.entry(e.name.clone()).or_insert(0);
        *total = (*total).max(e.duration_ns);
    }
    let mut out: Vec<(String, u64)> = totals.into_iter().collect();
    out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out
}

pub fn format_cost_lines(entries: &[KernelProfileEntry]) -> String {
    aggregate_kernel_durations(entries)
        .into_iter()
        .map(|(name, duration_ns)| {
            format!(
                "costs {{ name: \"{name}\" cost_us: {} }}\n",
                duration_ns as f64 / 1000.0
            )
        })
        .collect()
}
