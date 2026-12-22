//! Runtime CPU-feature contract for `jaxlib/cpu_feature_guard.pyi`.

use std::fmt;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CpuFeatureError {
    feature: &'static str,
}

impl CpuFeatureError {
    pub const fn feature(&self) -> &'static str {
        self.feature
    }
}

impl fmt::Display for CpuFeatureError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if cfg!(target_os = "macos") {
            write!(
                formatter,
                "This version of jaxlib was built using {} instructions, which your CPU and/or operating system do not support. This error is frequently encountered on macOS when running an x86 Python installation on ARM hardware. In this case, try installing an ARM build of Python. Otherwise, you may be able work around this issue by building jaxlib from source.",
                self.feature
            )
        } else {
            write!(
                formatter,
                "This version of jaxlib was built using {} instructions, which your CPU and/or operating system do not support. You may be able work around this issue by building jaxlib from source.",
                self.feature
            )
        }
    }
}

impl std::error::Error for CpuFeatureError {}

/// Check only instruction sets enabled when this Rust artifact was compiled.
/// The native source uses the same compile-time/runtime split around CPUID.
pub fn check_cpu_features() -> Result<(), CpuFeatureError> {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let checks = [
            (
                "AVX",
                cfg!(target_feature = "avx"),
                is_x86_feature_detected!("avx"),
            ),
            (
                "AVX2",
                cfg!(target_feature = "avx2"),
                is_x86_feature_detected!("avx2"),
            ),
            (
                "FMA",
                cfg!(target_feature = "fma"),
                is_x86_feature_detected!("fma"),
            ),
            (
                "F16C",
                cfg!(target_feature = "f16c"),
                is_x86_feature_detected!("f16c"),
            ),
            (
                "BMI",
                cfg!(target_feature = "bmi1"),
                is_x86_feature_detected!("bmi1"),
            ),
            (
                "BMI2",
                cfg!(target_feature = "bmi2"),
                is_x86_feature_detected!("bmi2"),
            ),
            (
                "LZCNT",
                cfg!(target_feature = "lzcnt"),
                is_x86_feature_detected!("lzcnt"),
            ),
        ];
        for (feature, compiled, available) in checks {
            if compiled && !available {
                return Err(CpuFeatureError { feature });
            }
        }
    }
    Ok(())
}
