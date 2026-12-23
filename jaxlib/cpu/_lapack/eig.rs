//! `jaxlib.cpu._lapack.eig` enum contract.

#[allow(non_camel_case_types)]
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ComputationMode {
    kComputeEigenvectors = b'V',
    kNoEigenvectors = b'N',
}

impl ComputationMode {
    pub const fn as_char(self) -> char {
        self as u8 as char
    }
}
