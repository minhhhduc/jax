//! Rust replacement for `jax/build/build.py`.

#[path = "tools/command.rs"]
pub mod command;
#[path = "tools/utils.rs"]
pub mod utils;
#[path = "update_requirements_uv.rs"]
pub mod update_requirements_uv;

use command::{CommandError, CommandBuilder, CommandResult, SubprocessExecutor};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

pub const WHEEL_BUILD_TARGETS: &[(&str, &str)] = &[
    ("jax", "//:jax_wheel"),
    ("jax_editable", "//:jax_wheel_editable"),
    ("jax_source_package", "//:jax_source_package"),
    ("jaxlib", "//jaxlib/tools:jaxlib_wheel"),
    ("jaxlib_editable", "//jaxlib/tools:jaxlib_wheel_editable"),
    ("jax-cuda-plugin", "//jaxlib/tools:jax_cuda{cuda_major_version}_plugin_wheel"),
    ("jax-cuda-plugin_editable", "//jaxlib/tools:jax_cuda{cuda_major_version}_plugin_wheel_editable"),
    ("jax-cuda-pjrt", "//jaxlib/tools:jax_cuda{cuda_major_version}_pjrt_wheel"),
    ("jax-cuda-pjrt_editable", "//jaxlib/tools:jax_cuda{cuda_major_version}_pjrt_wheel_editable"),
    ("jax-rocm-plugin", "//jaxlib/tools:jax_rocm_plugin_wheel"),
    ("jax-rocm-pjrt", "//jaxlib/tools:jax_rocm_pjrt_wheel"),
    ("mosaic-gpu-cuda", "//jaxlib/tools:mosaic_gpu_wheel_cuda{cuda_major_version}"),
    ("jax-oneapi-plugin", "//jaxlib/tools:jax_oneapi_plugin_wheel"),
    ("jax-oneapi-pjrt", "//jaxlib/tools:jax_oneapi_pjrt_wheel"),
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BuildCommand { Build, RequirementsUpdate }

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BuildArgs {
    pub command: BuildCommand,
    pub python_version: String,
    pub bazel_path: Option<PathBuf>,
    pub bazel_startup_options: Vec<String>,
    pub bazel_options: Vec<String>,
    pub dry_run: bool,
    pub verbose: bool,
    pub detailed_timestamped_log: bool,
    pub wheels: Vec<String>,
    pub use_new_wheel_build_rule: bool,
    pub editable: bool,
    pub output_path: PathBuf,
    pub configure_only: bool,
    pub cuda_version: Option<String>,
    pub cuda_major_version: String,
    pub cudnn_version: Option<String>,
    pub disable_nccl: bool,
    pub nccl_version: Option<String>,
    pub cuda_compute_capabilities: Option<String>,
    pub build_cuda_with_clang: bool,
    pub rocm_version: String,
    pub rocm_amdgpu_targets: String,
    pub rocm_path: Option<String>,
    pub oneapi_version: String,
    pub oneapi_intelgpu_targets: String,
    pub use_clang: Option<String>,
    pub clang_path: Option<PathBuf>,
    pub gcc_path: Option<String>,
    pub disable_mkl_dnn: bool,
    pub target_cpu_features: String,
    pub target_cpu: Option<String>,
    pub local_xla_path: Option<String>,
    pub nightly_update: bool,
}

impl Default for BuildArgs {
    fn default() -> Self {
        Self {
            command: BuildCommand::Build,
            python_version: std::env::var("PYTHON_VERSION").unwrap_or_else(|_| "3.13".into()),
            bazel_path: None,
            bazel_startup_options: Vec::new(),
            bazel_options: Vec::new(),
            dry_run: false,
            verbose: false,
            detailed_timestamped_log: false,
            wheels: vec!["jaxlib".into()],
            use_new_wheel_build_rule: false,
            editable: false,
            output_path: std::env::current_dir().unwrap_or_default().join("dist"),
            configure_only: false,
            cuda_version: None,
            cuda_major_version: "12".into(),
            cudnn_version: None,
            disable_nccl: false,
            nccl_version: None,
            cuda_compute_capabilities: None,
            build_cuda_with_clang: false,
            rocm_version: "60".into(),
            rocm_amdgpu_targets: "gfx900,gfx906,gfx908,gfx90a,gfx940,gfx941,gfx942,gfx1030,gfx1100,gfx1200,gfx1201".into(),
            rocm_path: None,
            oneapi_version: "2025.1".into(),
            oneapi_intelgpu_targets: String::new(),
            use_clang: None,
            clang_path: None,
            gcc_path: None,
            disable_mkl_dnn: false,
            target_cpu_features: "release".into(),
            target_cpu: None,
            local_xla_path: std::env::var("JAXCI_XLA_GIT_DIR").ok(),
            nightly_update: false,
        }
    }
}

#[derive(Debug)]
pub enum BuildError {
    MissingValue(String),
    InvalidArgument(String),
    InvalidWheel(String),
    InvalidTargetCpu(String),
    InvalidCommand(String),
    Utils(utils::BuildUtilsError),
    Command(CommandError),
    Requirements(update_requirements_uv::RequirementsError),
    Io(std::io::Error),
    Failed(CommandResult),
}

impl fmt::Display for BuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingValue(name) => write!(f, "missing value for {name}"),
            Self::InvalidArgument(value) => write!(f, "unrecognized argument {value}"),
            Self::InvalidWheel(value) => write!(f, "incorrect wheel name {value}"),
            Self::InvalidTargetCpu(value) => write!(f, "invalid target CPU {value}"),
            Self::InvalidCommand(value) => write!(f, "invalid command {value}"),
            Self::Utils(error) => error.fmt(f),
            Self::Command(error) => error.fmt(f),
            Self::Requirements(error) => error.fmt(f),
            Self::Io(error) => error.fmt(f),
            Self::Failed(result) => write!(f, "Command failed with return code {}", result.return_code),
        }
    }
}

impl std::error::Error for BuildError {}
impl From<utils::BuildUtilsError> for BuildError { fn from(error: utils::BuildUtilsError) -> Self { Self::Utils(error) } }
impl From<CommandError> for BuildError { fn from(error: CommandError) -> Self { Self::Command(error) } }
impl From<update_requirements_uv::RequirementsError> for BuildError { fn from(error: update_requirements_uv::RequirementsError) -> Self { Self::Requirements(error) } }
impl From<std::io::Error> for BuildError { fn from(error: std::io::Error) -> Self { Self::Io(error) } }

fn option_value(args: &[String], index: &mut usize, name: &str) -> Result<String, BuildError> {
    let current = &args[*index];
    if let Some(value) = current.strip_prefix(&format!("{name}=")) { return Ok(value.to_owned()); }
    *index += 1;
    args.get(*index).cloned().ok_or_else(|| BuildError::MissingValue(name.into()))
}

fn flag_or_value(args: &[String], index: &mut usize, name: &str) -> Result<String, BuildError> {
    let current = &args[*index];
    if let Some(value) = current.strip_prefix(&format!("{name}=")) { return Ok(value.to_owned()); }
    if args.get(*index + 1).is_some_and(|value| !value.starts_with('-')) {
        *index += 1;
        return Ok(args[*index].clone());
    }
    Ok(String::new())
}

impl BuildArgs {
    pub fn parse_from(args: impl IntoIterator<Item = String>) -> Result<Self, BuildError> {
        let args = args.into_iter().collect::<Vec<_>>();
        let mut parsed = Self::default();
        let command = args.first().ok_or_else(|| BuildError::InvalidCommand("missing command".into()))?;
        parsed.command = match command.as_str() {
            "build" => BuildCommand::Build,
            "requirements_update" => BuildCommand::RequirementsUpdate,
            value => return Err(BuildError::InvalidCommand(value.into())),
        };
        let mut index = 1;
        while index < args.len() {
            let value = args[index].as_str();
            match value {
                "--dry_run" => parsed.dry_run = true,
                "--verbose" => parsed.verbose = true,
                "--detailed_timestamped_log" => parsed.detailed_timestamped_log = true,
                "--use_new_wheel_build_rule" => parsed.use_new_wheel_build_rule = true,
                "--editable" => parsed.editable = true,
                "--configure_only" => parsed.configure_only = true,
                "--disable_nccl" => parsed.disable_nccl = true,
                "--build_cuda_with_clang" => parsed.build_cuda_with_clang = true,
                "--disable_mkl_dnn" => parsed.disable_mkl_dnn = true,
                "--nightly_update" => parsed.nightly_update = true,
                "--python_version" => parsed.python_version = option_value(&args, &mut index, "--python_version")?,
                value if value.starts_with("--python_version=") => parsed.python_version = option_value(&args, &mut index, "--python_version")?,
                "--bazel_path" => parsed.bazel_path = Some(option_value(&args, &mut index, "--bazel_path")?.into()),
                value if value.starts_with("--bazel_path=") => parsed.bazel_path = Some(option_value(&args, &mut index, "--bazel_path")?.into()),
                "--bazel_startup_options" => parsed.bazel_startup_options.push(option_value(&args, &mut index, "--bazel_startup_options")?),
                value if value.starts_with("--bazel_startup_options=") => parsed.bazel_startup_options.push(option_value(&args, &mut index, "--bazel_startup_options")?),
                "--bazel_options" => parsed.bazel_options.push(option_value(&args, &mut index, "--bazel_options")?),
                value if value.starts_with("--bazel_options=") => parsed.bazel_options.push(option_value(&args, &mut index, "--bazel_options")?),
                "--wheels" => parsed.wheels = option_value(&args, &mut index, "--wheels")?.split(',').map(str::to_owned).collect(),
                value if value.starts_with("--wheels=") => parsed.wheels = option_value(&args, &mut index, "--wheels")?.split(',').map(str::to_owned).collect(),
                "--output_path" => parsed.output_path = option_value(&args, &mut index, "--output_path")?.into(),
                value if value.starts_with("--output_path=") => parsed.output_path = option_value(&args, &mut index, "--output_path")?.into(),
                "--cuda_version" => parsed.cuda_version = Some(option_value(&args, &mut index, "--cuda_version")?),
                value if value.starts_with("--cuda_version=") => parsed.cuda_version = Some(option_value(&args, &mut index, "--cuda_version")?),
                "--cuda_major_version" => parsed.cuda_major_version = option_value(&args, &mut index, "--cuda_major_version")?,
                value if value.starts_with("--cuda_major_version=") => parsed.cuda_major_version = option_value(&args, &mut index, "--cuda_major_version")?,
                "--cudnn_version" => parsed.cudnn_version = Some(option_value(&args, &mut index, "--cudnn_version")?),
                value if value.starts_with("--cudnn_version=") => parsed.cudnn_version = Some(option_value(&args, &mut index, "--cudnn_version")?),
                "--nccl_version" => parsed.nccl_version = Some(option_value(&args, &mut index, "--nccl_version")?),
                value if value.starts_with("--nccl_version=") => parsed.nccl_version = Some(option_value(&args, &mut index, "--nccl_version")?),
                "--cuda_compute_capabilities" => parsed.cuda_compute_capabilities = Some(option_value(&args, &mut index, "--cuda_compute_capabilities")?),
                value if value.starts_with("--cuda_compute_capabilities=") => parsed.cuda_compute_capabilities = Some(option_value(&args, &mut index, "--cuda_compute_capabilities")?),
                "--rocm_version" => parsed.rocm_version = option_value(&args, &mut index, "--rocm_version")?,
                value if value.starts_with("--rocm_version=") => parsed.rocm_version = option_value(&args, &mut index, "--rocm_version")?,
                "--rocm_amdgpu_targets" => parsed.rocm_amdgpu_targets = option_value(&args, &mut index, "--rocm_amdgpu_targets")?,
                value if value.starts_with("--rocm_amdgpu_targets=") => parsed.rocm_amdgpu_targets = option_value(&args, &mut index, "--rocm_amdgpu_targets")?,
                "--rocm_path" => parsed.rocm_path = Some(option_value(&args, &mut index, "--rocm_path")?),
                value if value.starts_with("--rocm_path=") => parsed.rocm_path = Some(option_value(&args, &mut index, "--rocm_path")?),
                "--oneapi_version" => parsed.oneapi_version = option_value(&args, &mut index, "--oneapi_version")?,
                value if value.starts_with("--oneapi_version=") => parsed.oneapi_version = option_value(&args, &mut index, "--oneapi_version")?,
                "--oneapi_intelgpu_targets" => parsed.oneapi_intelgpu_targets = option_value(&args, &mut index, "--oneapi_intelgpu_targets")?,
                value if value.starts_with("--oneapi_intelgpu_targets=") => parsed.oneapi_intelgpu_targets = option_value(&args, &mut index, "--oneapi_intelgpu_targets")?,
                "--use_clang" => parsed.use_clang = Some(flag_or_value(&args, &mut index, "--use_clang")?),
                value if value.starts_with("--use_clang=") => parsed.use_clang = Some(flag_or_value(&args, &mut index, "--use_clang")?),
                "--clang_path" => parsed.clang_path = Some(option_value(&args, &mut index, "--clang_path")?.into()),
                value if value.starts_with("--clang_path=") => parsed.clang_path = Some(option_value(&args, &mut index, "--clang_path")?.into()),
                "--gcc_path" => parsed.gcc_path = Some(option_value(&args, &mut index, "--gcc_path")?),
                value if value.starts_with("--gcc_path=") => parsed.gcc_path = Some(option_value(&args, &mut index, "--gcc_path")?),
                "--target_cpu_features" => parsed.target_cpu_features = option_value(&args, &mut index, "--target_cpu_features")?,
                value if value.starts_with("--target_cpu_features=") => parsed.target_cpu_features = option_value(&args, &mut index, "--target_cpu_features")?,
                "--target_cpu" => parsed.target_cpu = Some(option_value(&args, &mut index, "--target_cpu")?),
                value if value.starts_with("--target_cpu=") => parsed.target_cpu = Some(option_value(&args, &mut index, "--target_cpu")?),
                "--local_xla_path" => parsed.local_xla_path = Some(option_value(&args, &mut index, "--local_xla_path")?),
                value if value.starts_with("--local_xla_path=") => parsed.local_xla_path = Some(option_value(&args, &mut index, "--local_xla_path")?),
                value => return Err(BuildError::InvalidArgument(value.into())),
            }
            index += 1;
        }
        Ok(parsed)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BuildPlatform {
    pub arch: String,
    pub os_name: String,
}

impl Default for BuildPlatform {
    fn default() -> Self {
        Self { arch: std::env::consts::ARCH.into(), os_name: std::env::consts::OS.into() }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BuildPlan {
    pub args: BuildArgs,
    pub target_cpu: String,
    pub cuda_major_version: String,
    pub configure_options: String,
    pub wheel_commands: Vec<String>,
    pub wheel_type: String,
    pub custom_wheel_version_suffix: String,
    pub wheel_build_date: String,
    pub wheel_git_hash: String,
}

fn wheel_target(wheel: &str, editable: bool, cuda_major_version: &str) -> Option<String> {
    let key = if editable { format!("{wheel}_editable") } else { wheel.to_owned() };
    WHEEL_BUILD_TARGETS.iter().find(|(name, _)| *name == key.as_str()).map(|(_, target)| target.replace("{cuda_major_version}", cuda_major_version))
}

fn append_option(command: &mut CommandBuilder, value: impl Into<String>) { command.append(value); }

pub fn build_plan(args: &BuildArgs, platform: &BuildPlatform) -> Result<BuildPlan, BuildError> {
    if args.command != BuildCommand::Build { return Err(BuildError::InvalidCommand("build plan requires build".into())); }
    for wheel in &args.wheels {
        if wheel_target(wheel, false, &args.cuda_major_version).is_none() && wheel_target(wheel, true, &args.cuda_major_version).is_none() {
            return Err(BuildError::InvalidWheel(wheel.clone()));
        }
    }
    if args.target_cpu_features != "release" && args.target_cpu_features != "native" && args.target_cpu_features != "default" {
        return Err(BuildError::InvalidArgument(format!("invalid target_cpu_features {}", args.target_cpu_features)));
    }
    if args.bazel_options.iter().any(|option| option.contains("--repo_env=HERMETIC_PYTHON_VERSION=")) {
        return Err(BuildError::InvalidArgument("Please use python_version to set hermetic python version instead of setting --repo_env=HERMETIC_PYTHON_VERSION=<python version> bazel option".into()));
    }
    let bazel = args.bazel_path.clone().unwrap_or_else(|| PathBuf::from("bazel"));
    let mut base = CommandBuilder::new(bazel.display().to_string());
    for option in &args.bazel_startup_options { append_option(&mut base, option.clone()); }
    append_option(&mut base, if args.command == BuildCommand::RequirementsUpdate { "run" } else { "build" });
    let is_freethreaded = args.python_version.ends_with("-ft") || args.python_version.ends_with('t');
    let python_version = args.python_version.trim_end_matches("-ft").trim_end_matches('t');
    append_option(&mut base, format!("--repo_env=HERMETIC_PYTHON_VERSION={python_version}"));
    if is_freethreaded { append_option(&mut base, "--@rules_python//python/config_settings:py_freethreaded=\"yes\""); }
    append_option(&mut base, "--verbose_failures=true");
    let mut wheel_base = base.clone();
    if let Some(path) = &args.local_xla_path {
        append_option(&mut wheel_base, format!("--override_repository=xla=\"{path}\""));
        append_option(&mut wheel_base, format!("--override_module=xla=\"{path}\""));
    }
    if let Some(target_cpu) = &args.target_cpu { append_option(&mut wheel_base, format!("--cpu={target_cpu}")); }
    if args.disable_nccl { append_option(&mut wheel_base, "--config=nonccl"); }

    let clang_local = args.clang_path.is_some() || !(utils::is_linux_x86_64(&platform.arch, &platform.os_name) || utils::is_linux_aarch64(&platform.arch, &platform.os_name));
    let clang_path = if clang_local {
        append_option(&mut wheel_base, if utils::is_linux(&platform.os_name) && args.wheels.iter().any(|wheel| wheel.contains("cuda")) { "--config=cuda_clang_local" } else { "--config=clang_local" });
        let path = args.clang_path.clone().unwrap_or(utils::get_clang_path_or_exit()?);
        let major = utils::get_clang_major_version(&path)?;
        let clangpp = utils::get_clangpp_path(&path)?;
        append_option(&mut wheel_base, format!("--action_env=CLANG_COMPILER_PATH=\"{}\"", path.display()));
        append_option(&mut wheel_base, format!("--repo_env=CC=\"{}\"", path.display()));
        append_option(&mut wheel_base, format!("--repo_env=CXX=\"{}\"", clangpp.display()));
        append_option(&mut wheel_base, format!("--repo_env=BAZEL_COMPILER=\"{}\"", path.display()));
        if major >= 16 { append_option(&mut wheel_base, "--config=clang"); }
        if major < 19 { append_option(&mut wheel_base, "--define=xnn_enable_avxvnniint8=false"); }
        Some(path)
    } else {
        append_option(&mut wheel_base, "--define=xnn_enable_avxvnniint8=false");
        None
    };
    let _ = clang_path;
    let target_cpu = target_cpu_for(args, platform)?;
    if !args.disable_mkl_dnn {
        append_option(&mut wheel_base, if target_cpu == "aarch64" && platform.os_name == "linux" { "--config=mkl_aarch64_threadpool" } else { "--config=mkl_open_source_only" });
    }
    match args.target_cpu_features.as_str() {
        "release" if target_cpu == "x86_64" || target_cpu == "AMD64" => append_option(&mut wheel_base, if platform.os_name == "windows" { "--config=avx_windows" } else { "--config=avx_posix" }),
        "native" if platform.os_name != "windows" => append_option(&mut wheel_base, "--config=native_arch_posix"),
        _ => {}
    }
    let enabled = [("cuda", "CUDA"), ("rocm", "ROCm"), ("oneapi", "OneAPI")].iter().filter_map(|(needle, name)| args.wheels.iter().any(|wheel| wheel.contains(needle)).then_some(*name)).collect::<Vec<_>>();
    if enabled.len() > 1 { return Err(BuildError::InvalidArgument(format!("{} cannot be enabled at the same time", enabled.join(" and ")))); }
    let cuda_major_version = args.cuda_version.as_deref().and_then(|version| version.split('.').next()).unwrap_or(&args.cuda_major_version).to_owned();
    if args.wheels.iter().any(|wheel| wheel.contains("cuda")) {
        append_option(&mut wheel_base, format!("--config=cuda{cuda_major_version}"));
        append_option(&mut wheel_base, if args.build_cuda_with_clang { "--config=build_cuda_with_clang" } else { "--config=build_cuda_with_nvcc" });
        if let Some(value) = &args.cuda_version { append_option(&mut wheel_base, format!("--repo_env=HERMETIC_CUDA_VERSION={value}")); }
        if let Some(value) = &args.cudnn_version { append_option(&mut wheel_base, format!("--repo_env=HERMETIC_CUDNN_VERSION={value}")); }
        if let Some(value) = &args.nccl_version { append_option(&mut wheel_base, format!("--repo_env=HERMETIC_NCCL_VERSION={value}")); }
        if let Some(value) = &args.cuda_compute_capabilities { append_option(&mut wheel_base, format!("--repo_env=HERMETIC_CUDA_COMPUTE_CAPABILITIES={value}")); }
    }
    if args.wheels.iter().any(|wheel| wheel.contains("rocm")) {
        append_option(&mut wheel_base, "--config=rocm");
        if let Some(value) = &args.rocm_path { append_option(&mut wheel_base, format!("--action_env=ROCM_PATH=\"{value}\"")); }
        if !args.rocm_amdgpu_targets.is_empty() { append_option(&mut wheel_base, format!("--action_env=TF_ROCM_AMDGPU_TARGETS={}", args.rocm_amdgpu_targets)); }
    }
    if args.wheels.iter().any(|wheel| wheel.contains("oneapi")) {
        append_option(&mut wheel_base, "--config=oneapi");
        if !args.oneapi_version.is_empty() { append_option(&mut wheel_base, format!("--repo_env=ONEAPI_VERSION={}", args.oneapi_version)); }
        if !args.oneapi_intelgpu_targets.is_empty() { append_option(&mut wheel_base, format!("--action_env=TF_ONEAPI_INTELGPU_TARGETS={}", args.oneapi_intelgpu_targets)); }
    }
    let mut wheel_type = "snapshot".into();
    let mut custom_wheel_version_suffix = String::new();
    let mut wheel_build_date = String::new();
    let mut wheel_git_hash = String::new();
    for option in &args.bazel_options {
        append_option(&mut wheel_base, option.clone());
        if let Some(value) = option.strip_prefix("--define=ML_WHEEL_TYPE=") { wheel_type = value.into(); }
        if let Some(value) = option.strip_prefix("--define=ML_WHEEL_VERSION_SUFFIX=") { custom_wheel_version_suffix = value.replace('-', ""); }
        if let Some(value) = option.strip_prefix("--define=ML_WHEEL_BUILD_DATE=") { wheel_build_date = value.replace('-', ""); }
        if let Some(value) = option.strip_prefix("--define=ML_WHEEL_GIT_HASH=") { wheel_git_hash = value.trim_start_matches('0')[..value.trim_start_matches('0').len().min(9)].into(); }
    }
    let configure_options = utils::get_jax_configure_bazel_options(&wheel_base.get_command_as_list())?;
    let mut wheel_commands = Vec::new();
    for wheel in &args.wheels {
        let mut command = base.clone();
        if args.wheels.iter().any(|value| value.contains("cuda")) { append_option(&mut command, "--config=cuda_libraries_from_stubs"); }
        append_option(&mut command, wheel_target(wheel, args.editable, &cuda_major_version).ok_or_else(|| BuildError::InvalidWheel(wheel.clone()))?);
        if wheel == "jax" && !args.editable { append_option(&mut command, WHEEL_BUILD_TARGETS.iter().find(|(name, _)| *name == "jax_source_package").unwrap().1); append_option(&mut command, "--//jax:build_jaxlib=false"); }
        wheel_commands.push(command.get_command_as_string());
    }
    Ok(BuildPlan { args: args.clone(), target_cpu, cuda_major_version, configure_options, wheel_commands, wheel_type, custom_wheel_version_suffix, wheel_build_date, wheel_git_hash })
}

impl BuildPlan {
    pub fn execute(&self, executor: &SubprocessExecutor) -> Result<Vec<CommandResult>, BuildError> {
        fs::write(".jax_configure.bazelrc", &self.configure_options).map_err(|_| BuildError::InvalidCommand("unable to write .jax_configure.bazelrc".into()))?;
        if self.args.configure_only { return Ok(Vec::new()); }
        let mut results = Vec::new();
        for command in &self.wheel_commands {
            let result = executor.run(command, self.args.dry_run, self.args.detailed_timestamped_log)?;
            if result.return_code != 0 { return Err(BuildError::Failed(result)); }
            results.push(result);
        }
        Ok(results)
    }

    pub fn wheel_output_dir(&self, wheel: &str) -> String {
        let value = if wheel.contains("cuda") { wheel.replace("cuda", &format!("cuda{}", self.cuda_major_version)).replace('-', "_") }
        else if wheel.contains("rocm") {
            let replacement = if self.args.editable { format!("rocm{}", self.args.rocm_version) } else { "rocm*".into() };
            wheel.replace("rocm", &replacement).replace('-', "_")
        }
        else if wheel.contains("oneapi") { wheel.replace('-', "_") } else { wheel.into() };
        value
    }

    pub fn copy_outputs(&self) -> Result<usize, BuildError> {
        let mut copied = 0;
        for wheel in &self.args.wheels {
            let bazel_dir = if wheel == "jax" { Path::new("bazel-bin/dist") } else { Path::new("bazel-bin/jaxlib/tools/dist") };
            let wheel_dir = self.wheel_output_dir(wheel);
            if self.args.editable {
                let source = bazel_dir.join(&wheel_dir);
                let destination = self.args.output_path.join(&wheel_dir);
                utils::copy_dir_recursively(&source, &destination)?;
                copied += 1;
                continue;
            }
            let suffix = match self.wheel_type.as_str() {
                "release" => self.custom_wheel_version_suffix.clone(),
                "nightly" | "custom" => format!(".dev{}{}", self.wheel_build_date, if self.wheel_type == "custom" { format!("+{}{}", self.wheel_git_hash, self.custom_wheel_version_suffix) } else { String::new() }),
                _ => "dev0+selfbuilt".into(),
            };
            let tag = if matches!(wheel.as_str(), "jax" | "jax-cuda-pjrt" | "jax-rocm-pjrt" | "jax-oneapi-pjrt") { "py" } else { "cp" };
            copied += copy_matching(bazel_dir, &self.args.output_path, &format!("{}*{}-{}*.whl", wheel_dir, suffix, tag))?;
            if wheel == "jax" { copied += copy_matching(bazel_dir, &self.args.output_path, &format!("{}*{}.tar.gz", wheel_dir, suffix))?; }
        }
        Ok(copied)
    }
}

fn wildcard_match(pattern: &str, value: &str) -> bool {
    let parts = pattern.split('*').collect::<Vec<_>>();
    if parts.len() == 1 { return value == pattern; }
    if !value.starts_with(parts[0]) { return false; }
    let suffix = parts.last().copied().unwrap_or_default();
    let mut offset = parts[0].len();
    for part in &parts[1..parts.len() - 1] {
        if part.is_empty() { continue; }
        let Some(index) = value[offset..].find(part) else { return false; };
        offset += index + part.len();
    }
    value.len() >= offset + suffix.len() && value.ends_with(suffix)
}

fn target_cpu_for(args: &BuildArgs, platform: &BuildPlatform) -> Result<String, BuildError> {
    if let Some(cpu) = &args.target_cpu {
        return match cpu.as_str() {
            "darwin_arm64" => Ok("arm64".into()),
            "darwin_x86_64" => Ok("x86_64".into()),
            "ppc" => Ok("ppc64le".into()),
            "aarch64" => Ok("aarch64".into()),
            value => Err(BuildError::InvalidTargetCpu(value.into())),
        };
    }
    if args.bazel_options.iter().any(|option| option.contains("darwin_arm64")) {
        return Ok("arm64".into());
    }
    if args.bazel_options.iter().any(|option| option.contains("aarch64") || option.contains("arm64") || option == "--cpu=aarch64" || option == "--cpu=arm64") {
        return Ok(if platform.os_name == "linux" { "aarch64" } else { "arm64" }.into());
    }
    if args.bazel_options.iter().any(|option| option.contains("x86_64") || option.contains("amd64") || option == "--cpu=x86_64" || option == "--cpu=amd64") {
        return Ok("x86_64".into());
    }
    Ok(platform.arch.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wildcard_match_supports_multiple_segments() {
        assert!(wildcard_match("jaxlib*dev0+selfbuilt-cp*.whl", "jaxlib-0.1-dev0+selfbuilt-cp313.whl"));
        assert!(!wildcard_match("jaxlib*dev0+selfbuilt-cp*.whl", "jaxlib-0.1-dev0+selfbuilt-py3.whl"));
    }
}

fn copy_matching(src: &Path, dst: &Path, pattern: &str) -> Result<usize, BuildError> {
    fs::create_dir_all(dst).map_err(|_| BuildError::InvalidCommand("unable to create output directory".into()))?;
    let mut copied = 0;
    for entry in fs::read_dir(src).map_err(|_| BuildError::InvalidCommand("unable to read Bazel output directory".into()))? {
        let entry = entry.map_err(|_| BuildError::InvalidCommand("unable to read Bazel output entry".into()))?;
        if entry.path().is_file() && wildcard_match(pattern, &entry.file_name().to_string_lossy()) {
            fs::copy(entry.path(), dst.join(entry.file_name())).map_err(|_| BuildError::InvalidCommand("unable to copy Bazel output".into()))?;
            copied += 1;
        }
    }
    Ok(copied)
}

pub fn main() -> Result<(), BuildError> {
    let mut args = BuildArgs::parse_from(std::env::args().skip(1))?;
    if args.command == BuildCommand::RequirementsUpdate {
        let options = update_requirements_uv::UpdateOptions { nightly: args.nightly_update, dry_run: args.dry_run, upgrade: true, ..Default::default() };
        update_requirements_uv::update_all(&std::env::current_dir()?, &options, &update_requirements_uv::command::SubprocessExecutor::default())?;
        return Ok(());
    }
    args.bazel_path = Some(utils::get_bazel_path(args.bazel_path.as_deref())?.0);
    let plan = build_plan(&args, &BuildPlatform::default())?;
    let executor = SubprocessExecutor::default();
    plan.execute(&executor)?;
    if !args.configure_only { plan.copy_outputs()?; }
    Ok(())
}
