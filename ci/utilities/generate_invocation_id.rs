//! Generate a UUIDv4 for a Bazel invocation ID.
//!
//! This is the Rust equivalent of JAX's
//! `ci/utilities/generate_invocation_id.py`.  The source uses
//! `uuid.uuid4()`, whose randomness comes from the operating system.  This
//! implementation keeps that boundary explicit and does not use a fallback
//! PRNG, a clock, or a Python runtime.

use std::fmt;
use std::io::{self, Write};

/// A source of cryptographically secure random bytes.
pub trait RandomSource {
    /// Fill `bytes` completely, or return the source failure.
    fn fill_bytes(&mut self, bytes: &mut [u8]) -> io::Result<()>;
}

impl<F> RandomSource for F
where
    F: FnMut(&mut [u8]) -> io::Result<()>,
{
    fn fill_bytes(&mut self, bytes: &mut [u8]) -> io::Result<()> {
        self(bytes)
    }
}

/// Errors while obtaining the bytes needed for an invocation ID.
#[derive(Debug)]
pub enum InvocationIdError {
    Random(io::Error),
}

/// The signed status returned by the Windows CNG `BCryptGenRandom` API.
///
/// NTSTATUS is not a Win32 `GetLastError` value.  Keeping it as a typed
/// source error prevents an NTSTATUS from being rendered through unrelated
/// Win32 error text while retaining its exact numeric value.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BcryptNtStatusError {
    status: i32,
}

impl BcryptNtStatusError {
    pub const fn new(status: i32) -> Self {
        Self { status }
    }

    pub const fn status(self) -> i32 {
        self.status
    }
}

impl fmt::Display for BcryptNtStatusError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "BCryptGenRandom() failed (NTSTATUS 0x{:08X})",
            self.status as u32
        )
    }
}

impl std::error::Error for BcryptNtStatusError {}

/// Apply the Windows `NT_SUCCESS` rule to a BCrypt status.
///
/// Windows defines success as every nonnegative NTSTATUS, including
/// informational statuses.  This pure classifier is shared by the real FFI
/// path and focused tests.
pub const fn classify_bcrypt_status(status: i32) -> Result<(), BcryptNtStatusError> {
    if status >= 0 {
        Ok(())
    } else {
        Err(BcryptNtStatusError::new(status))
    }
}

impl fmt::Display for InvocationIdError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Random(error) => write!(formatter, "failed to generate invocation ID: {error}"),
        }
    }
}

impl std::error::Error for InvocationIdError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Random(error) => Some(error),
        }
    }
}

/// The production operating-system random source.
#[derive(Clone, Copy, Debug, Default)]
pub struct OsRandom;

#[cfg(unix)]
impl RandomSource for OsRandom {
    fn fill_bytes(&mut self, bytes: &mut [u8]) -> io::Result<()> {
        use std::fs::File;
        use std::io::Read;

        let mut source = File::open("/dev/urandom")?;
        source.read_exact(bytes)
    }
}

#[cfg(windows)]
impl RandomSource for OsRandom {
    fn fill_bytes(&mut self, bytes: &mut [u8]) -> io::Result<()> {
        let buffer_length = u32::try_from(bytes.len()).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "random buffer length does not fit in BCryptGenRandom ULONG",
            )
        })?;
        // SAFETY: BCryptGenRandom is called with the documented
        // BCRYPT_USE_SYSTEM_PREFERRED_RNG mode.  A null algorithm handle is
        // required in that mode; `bytes` is a valid writable slice for the
        // duration of the synchronous call, and its length fits in ULONG.
        unsafe {
            let status = BCryptGenRandom(
                std::ptr::null_mut(),
                bytes.as_mut_ptr(),
                buffer_length,
                BCRYPT_USE_SYSTEM_PREFERRED_RNG,
            );
            classify_bcrypt_status(status).map_err(io::Error::other)
        }
    }
}

#[cfg(windows)]
const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;

#[cfg(windows)]
#[link(name = "bcrypt")]
unsafe extern "system" {
    fn BCryptGenRandom(
        h_algorithm: *mut std::ffi::c_void,
        buffer: *mut u8,
        buffer_length: u32,
        flags: u32,
    ) -> i32;
}

#[cfg(not(any(unix, windows)))]
impl RandomSource for OsRandom {
    fn fill_bytes(&mut self, _bytes: &mut [u8]) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "the operating system has no supported secure random source",
        ))
    }
}

/// Generate one lowercase RFC 4122 version-4 UUID using `source`.
pub fn generate_invocation_id_with_source<S: RandomSource>(
    source: &mut S,
) -> Result<String, InvocationIdError> {
    let mut bytes = [0_u8; 16];
    source
        .fill_bytes(&mut bytes)
        .map_err(InvocationIdError::Random)?;

    // RFC 4122 section 4.1.1: version 4 and the variant used by UUIDs.
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;

    Ok(format_uuid(bytes))
}

/// Generate one lowercase RFC 4122 version-4 UUID from the OS source.
pub fn generate_invocation_id() -> Result<String, InvocationIdError> {
    generate_invocation_id_with_source(&mut OsRandom)
}

/// Function-like form sharing the same implementation as
/// [`generate_invocation_id`].
#[macro_export]
macro_rules! generate_invocation_id {
    () => {{ $crate::generate_invocation_id() }};
}

fn format_uuid(bytes: [u8; 16]) -> String {
    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        bytes[0],
        bytes[1],
        bytes[2],
        bytes[3],
        bytes[4],
        bytes[5],
        bytes[6],
        bytes[7],
        bytes[8],
        bytes[9],
        bytes[10],
        bytes[11],
        bytes[12],
        bytes[13],
        bytes[14],
        bytes[15]
    )
}

/// Run the CLI against supplied output streams, returning its process code.
pub fn run_with<W: Write, E: Write>(stdout: &mut W, stderr: &mut E) -> io::Result<i32> {
    match generate_invocation_id() {
        Ok(invocation_id) => {
            writeln!(stdout, "{invocation_id}")?;
            Ok(0)
        }
        Err(error) => {
            writeln!(stderr, "{error}")?;
            Ok(1)
        }
    }
}

#[cfg(not(test))]
fn main() {
    let mut stdout = io::stdout().lock();
    let mut stderr = io::stderr().lock();
    let code = match run_with(&mut stdout, &mut stderr) {
        Ok(code) => code,
        Err(error) => {
            let _ = writeln!(stderr, "{error}");
            1
        }
    };
    if code != 0 {
        std::process::exit(code);
    }
}
