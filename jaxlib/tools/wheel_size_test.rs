//! Contract for jaxlib/tools/wheel_size_test.py.

use std::{fmt, path::Path};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WheelSizeError {
    Io(String),
    TooLarge {
        name: String,
        size_mib: u64,
        max_size_mib: u64,
    },
}

impl fmt::Display for WheelSizeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => f.write_str(error),
            Self::TooLarge {
                name,
                size_mib,
                max_size_mib,
            } => write!(
                f,
                "The {name} size is {size_mib} MiB, which is larger than the maximum size {max_size_mib} MiB"
            ),
        }
    }
}

impl std::error::Error for WheelSizeError {}

pub fn verify_wheel_size(path: &Path, max_size_mib: u64) -> Result<u64, WheelSizeError> {
    let size_mib = std::fs::metadata(path)
        .map_err(|error| WheelSizeError::Io(error.to_string()))?
        .len()
        >> 20;
    if size_mib > max_size_mib {
        return Err(WheelSizeError::TooLarge {
            name: path
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or_default()
                .to_owned(),
            size_mib,
            max_size_mib,
        });
    }
    Ok(size_mib)
}

