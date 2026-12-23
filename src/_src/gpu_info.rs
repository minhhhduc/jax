//! Port of `jax/_src/gpu_info.py` (host GPU detection helpers).

use std::process::Command;

/// NVIDIA GPU marketing names recognized by JAX's frontend.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum GpuVersion {
    A10,
    A30,
    A100,
    H100,
    H200,
    Gh200,
    B200,
    Gb200,
    B300,
    Gb300,
    Gb10,
    L4,
    L40,
    T4,
    Rtx4090,
    RtxPro4500,
    RtxPro5000,
    RtxPro6000,
    Thor,
    Vr200,
}

impl GpuVersion {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::A10 => "NVIDIA A10",
            Self::A30 => "NVIDIA A30",
            Self::A100 => "NVIDIA A100",
            Self::H100 => "NVIDIA H100",
            Self::H200 => "NVIDIA H200",
            Self::Gh200 => "NVIDIA GH200",
            Self::B200 => "NVIDIA B200",
            Self::Gb200 => "NVIDIA GB200",
            Self::B300 => "NVIDIA B300",
            Self::Gb300 => "NVIDIA GB300",
            Self::Gb10 => "NVIDIA GB10",
            Self::L4 => "NVIDIA L4",
            Self::L40 => "NVIDIA L40",
            Self::T4 => "Tesla T4",
            Self::Rtx4090 => "NVIDIA GeForce RTX 4090",
            Self::RtxPro4500 => "NVIDIA RTX PRO 4500",
            Self::RtxPro5000 => "NVIDIA RTX PRO 5000",
            Self::RtxPro6000 => "NVIDIA RTX PRO 6000",
            Self::Thor => "NVIDIA Thor",
            Self::Vr200 => "NVIDIA VR200",
        }
    }
}

impl std::fmt::Display for GpuVersion {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Match a source device kind against the recognized marketing names.
pub fn gpu_version_from_device_kind(device_kind: &str) -> Option<GpuVersion> {
    // Keep longer names before their prefixes (A100 before A10, for example).
    [
        GpuVersion::RtxPro6000,
        GpuVersion::RtxPro5000,
        GpuVersion::RtxPro4500,
        GpuVersion::Rtx4090,
        GpuVersion::Gb300,
        GpuVersion::B300,
        GpuVersion::Gb200,
        GpuVersion::B200,
        GpuVersion::Gh200,
        GpuVersion::A100,
        GpuVersion::H200,
        GpuVersion::H100,
        GpuVersion::Gb10,
        GpuVersion::Vr200,
        GpuVersion::Thor,
        GpuVersion::A30,
        GpuVersion::A10,
        GpuVersion::L40,
        GpuVersion::L4,
        GpuVersion::T4,
    ]
    .into_iter()
    .find(|version| device_kind.contains(version.as_str()))
}

/// Resolved GPU architecture metadata used by frontend validation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GpuInfo {
    pub gpu_version: Option<GpuVersion>,
    pub arch_name: String,
    pub compute_capability: u32,
}

/// Resolve the static architecture mapping from a recognized GPU version.
pub fn gpu_info_from_version(gpu_version: GpuVersion) -> GpuInfo {
    let (arch_name, compute_capability) = match gpu_version {
        GpuVersion::T4 => ("7.5", 75),
        GpuVersion::A100 | GpuVersion::A30 => ("8.0", 80),
        GpuVersion::A10 => ("8.6", 86),
        GpuVersion::L4 | GpuVersion::L40 | GpuVersion::Rtx4090 => ("8.9", 89),
        GpuVersion::H100 | GpuVersion::H200 | GpuVersion::Gh200 => ("9.0", 90),
        GpuVersion::B200 | GpuVersion::Gb200 => ("10.0", 100),
        GpuVersion::B300 | GpuVersion::Gb300 => ("10.3", 103),
        GpuVersion::Vr200 => ("10.7", 107),
        GpuVersion::RtxPro4500 | GpuVersion::RtxPro5000 | GpuVersion::RtxPro6000 => {
            ("12.0", 120)
        }
        GpuVersion::Gb10 => ("12.1", 121),
        GpuVersion::Thor => ("11.0", 110),
    };
    GpuInfo {
        gpu_version: Some(gpu_version),
        arch_name: arch_name.to_owned(),
        compute_capability,
    }
}

pub fn get_gpu_info_from_version(gpu_version: GpuVersion) -> GpuInfo {
    gpu_info_from_version(gpu_version)
}

pub fn get_device_kind() -> String {
    std::env::var("JAX_DEVICE_KIND").unwrap_or_else(|_| "cpu".to_owned())
}

pub fn get_device_platform() -> String {
    if let Ok(platform) = std::env::var("JAX_DEVICE_PLATFORM") {
        return if matches!(platform.as_str(), "cuda" | "rocm" | "gpu") {
            "gpu".to_owned()
        } else {
            platform
        };
    }
    if get_device_kind().starts_with("NVIDIA") || get_device_kind().starts_with("gfx") {
        "gpu".to_owned()
    } else {
        "cpu".to_owned()
    }
}

pub fn is_gpu_device() -> bool {
    get_device_platform() == "gpu"
}

pub fn get_gpu_info() -> Result<GpuInfo, String> {
    let device_kind = get_device_kind();
    if let Some(version) = gpu_version_from_device_kind(&device_kind) {
        return Ok(gpu_info_from_version(version));
    }
    if is_gpu_device() && device_kind.starts_with("gfx") {
        return Ok(GpuInfo {
            gpu_version: None,
            arch_name: device_kind,
            compute_capability: 0,
        });
    }
    if is_gpu_device() && device_kind.starts_with("NVIDIA") {
        let arch_name = std::env::var("JAX_COMPUTE_CAPABILITY").map_err(|_| {
            format!("Cannot infer architecture of an unknown abstract GPU {device_kind:?}")
        })?;
        let compute_capability = arch_name.replace('.', "").parse::<u32>().map_err(|_| {
            format!("Cannot infer architecture of an unknown abstract GPU {device_kind:?}")
        })?;
        return Ok(GpuInfo {
            gpu_version: None,
            arch_name,
            compute_capability,
        });
    }
    Err(format!("Unsupported GPU device kind: {device_kind}"))
}

/// Query visible NVIDIA GPU names via `nvidia-smi`, or return an empty list.
pub fn get_gpu_names() -> Vec<String> {
    let Ok(output) = Command::new("nvidia-smi")
        .args(["--query-gpu=name", "--format=csv,noheader"])
        .output()
    else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }
    String::from_utf8(output.stdout)
        .map(|s| {
            s.lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}
