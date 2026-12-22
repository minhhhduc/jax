//! `jaxlib.cpu._lapack.svd` enum contract.

#[allow(non_camel_case_types)]
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ComputationMode {
    kComputeFullUVt = b'A',
    kComputeMinUVt = b'S',
    kNoComputeUVt = b'N',
}

impl ComputationMode {
    pub const fn as_char(self) -> char {
        self as u8 as char
    }
}
