//! Layout values shared by the Mosaic TPU bindings.

use core::fmt;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TargetTuple {
    pub sublanes: i64,
    pub lanes: i64,
}

impl TargetTuple {
    pub const fn new(sublanes: i64, lanes: i64) -> Self {
        Self { sublanes, lanes }
    }
}

#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Eq, PartialEq)]
pub enum Direction {
    SUBLANES,
    LANES,
    SUBELEMENTS,
}

impl Direction {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SUBLANES => "sublanes",
            Self::LANES => "lanes",
            Self::SUBELEMENTS => "subelements",
        }
    }

    pub const fn repr(self) -> &'static str {
        self.as_str()
    }
}

impl fmt::Debug for Direction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl fmt::Display for Direction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

pub const SUBLANES: Direction = Direction::SUBLANES;
pub const LANES: Direction = Direction::LANES;
pub const SUBELEMENTS: Direction = Direction::SUBELEMENTS;

#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Eq, PartialEq)]
pub enum Replicated {
    REPLICATED,
}

impl Replicated {
    pub const fn as_str(self) -> &'static str {
        "*"
    }

    pub const fn is_false(self) -> bool {
        false
    }
}

impl fmt::Debug for Replicated {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl fmt::Display for Replicated {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

pub const REPLICATED: Replicated = Replicated::REPLICATED;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Offset {
    Value(i64),
    Replicated,
}

impl From<i64> for Offset {
    fn from(value: i64) -> Self {
        Self::Value(value)
    }
}

impl From<Replicated> for Offset {
    fn from(_: Replicated) -> Self {
        Self::Replicated
    }
}

#[allow(non_camel_case_types)]
#[repr(i8)]
#[derive(Clone, Copy, Eq, PartialEq)]
pub enum ImplicitDim {
    MINOR = -1,
    SECOND_MINOR = -2,
    MINOR_AND_SECOND_MINOR = -3,
}

impl ImplicitDim {
    pub const fn as_i8(self) -> i8 {
        self as i8
    }
}

impl fmt::Debug for ImplicitDim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.as_i8())
    }
}

impl fmt::Display for ImplicitDim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.as_i8())
    }
}
