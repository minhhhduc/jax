//! Rust contract helpers for `jax/build/rocm/run_single_gpu.py`.

use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

pub const DEFAULT_LOG_DIR: &str = "./logs";

pub fn extract_filename(path: &Path) -> String { path.file_stem().and_then(|name| name.to_str()).unwrap_or_default().into() }

pub fn combine_json_reports(base_dir: &Path) -> io::Result<usize> {
    let mut reports = Vec::new();
    for entry in fs::read_dir(base_dir)? {
        let path = entry?.path();
        if path.file_name().and_then(|name| name.to_str()).is_some_and(|name| name.ends_with("_log.json")) {
            reports.push(serde_json::from_slice::<Value>(&fs::read(path)?).map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?);
        }
    }
    fs::write(base_dir.join("final_compiled_report.json"), serde_json::to_vec_pretty(&reports).map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?)?;
    Ok(reports.len())
}

pub fn combine_csv_reports(base_dir: &Path) -> io::Result<usize> {
    let mut output = String::new();
    let mut files = 0;
    for entry in fs::read_dir(base_dir)? {
        let path = entry?.path();
        if !path.file_name().and_then(|name| name.to_str()).is_some_and(|name| name.ends_with("_log.csv")) { continue; }
        let content = fs::read_to_string(path)?;
        if files == 0 { output.push_str(&content); }
        else if let Some((_, rows)) = content.split_once('\n') { output.push_str(rows); }
        files += 1;
    }
    fs::write(base_dir.join("final_compiled_report.csv"), output)?;
    Ok(files)
}

pub fn parse_test_log(path: &Path) -> io::Result<Vec<PathBuf>> {
    let mut modules = BTreeMap::new();
    for line in fs::read_to_string(path)?.lines() {
        let report: Value = serde_json::from_str(line).map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
        if let Some(nodeid) = report.get("nodeid").and_then(Value::as_str) {
            let module = nodeid.split("::").next().unwrap_or_default();
            if module.ends_with(".py") { modules.insert(module.to_owned(), PathBuf::from(module)); }
        }
    }
    Ok(modules.into_values().collect())
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TestPlan {
    pub module: PathBuf,
    pub gpu: usize,
    pub continue_on_fail: bool,
    pub environment: BTreeMap<String, String>,
    pub command: Vec<String>,
}

pub fn test_plan(module: &Path, gpu: usize, continue_on_fail: bool, base_dir: &Path) -> TestPlan {
    let file = extract_filename(module);
    let mut command = vec!["pytest".into(), "--json-report".into(), format!("--json-report-file={}/{file}_log.json", base_dir.display()), format!("--csv={}/{file}_log.csv", base_dir.display()), "--csv-columns".into(), "id,module,name,file,status,duration".into(), format!("--html={}/{file}_log.html", base_dir.display()), "--reruns".into(), "3".into()];
    if !continue_on_fail { command.push("-x".into()); }
    command.extend(["-v".into(), module.display().to_string()]);
    let mut environment = BTreeMap::new();
    environment.insert("HIP_VISIBLE_DEVICES".into(), gpu.to_string());
    environment.insert("XLA_PYTHON_CLIENT_ALLOCATOR".into(), "default".into());
    TestPlan { module: module.into(), gpu, continue_on_fail, environment, command }
}

pub fn final_report_commands(base_dir: &Path) -> Vec<Vec<String>> {
    vec![vec!["pytest_html_merger".into(), "-i".into(), base_dir.display().to_string(), "-o".into(), base_dir.join("final_compiled_report.html").display().to_string()]]
}

pub fn find_num_gpus(lspci_output: &str) -> usize {
    lspci_output.lines().filter(|line| (line.contains("controller") || line.contains("accel")) && line.contains("AMD/ATI")).count()
}

pub fn parse_args(args: impl IntoIterator<Item = String>) -> Result<(Option<usize>, bool), String> {
    let args = args.into_iter().collect::<Vec<_>>();
    let mut parallel = None;
    let mut continue_on_fail = false;
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "-c" | "--continue_on_fail" => continue_on_fail = true,
            "-p" | "--parallel" => { index += 1; parallel = Some(args.get(index).ok_or("missing parallel value")?.parse().map_err(|_| "invalid parallel value")?); }
            value if value.starts_with("--parallel=") => parallel = Some(value.strip_prefix("--parallel=").unwrap_or_default().parse().map_err(|_| "invalid parallel value")?),
            value => return Err(format!("unrecognized argument {value}")),
        }
        index += 1;
    }
    Ok((parallel, continue_on_fail))
}

pub fn main() -> Result<(), String> {
    let (parallel, continue_on_fail) = parse_args(std::env::args().skip(1))?;
    let _ = (parallel, continue_on_fail, final_report_commands(Path::new(DEFAULT_LOG_DIR)));
    Ok(())
}
