//! `jaxlib.cpu._lapack.schur` enum contract.

#[allow(non_camel_case_types)]
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ComputationMode {
    kComputeSchurVectors = b'V',
    kNoComputeSchurVectors = b'N',
}

impl ComputationMode {
    pub const fn as_char(self) -> char {
        self as u8 as char
    }
}

#[allow(non_camel_case_types)]
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Sort {
    kNoSortEigenvalues = b'N',
    kSortEigenvalues = b'S',
}

impl Sort {
    pub const fn as_char(self) -> char {
        self as u8 as char
    }
}
