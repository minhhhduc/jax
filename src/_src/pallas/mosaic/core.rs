//! Source translation of `jax/_src/pallas/mosaic/core.py`
//! (`CoreType`, `GridDimensionSemantics`, `SideEffectType`).

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CoreType {
    Tc,
    ScScalarSubcore,
    ScVectorSubcore,
}

impl CoreType {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tc => "tc",
            Self::ScScalarSubcore => "sc_scalar_subcore",
            Self::ScVectorSubcore => "sc_vector_subcore",
        }
    }
}

impl std::fmt::Display for CoreType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GridDimensionSemantics {
    Parallel,
    CoreParallel,
    SubcoreParallel,
    Arbitrary,
}

impl GridDimensionSemantics {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Parallel => "parallel",
            Self::CoreParallel => "core_parallel",
            Self::SubcoreParallel => "subcore_parallel",
            Self::Arbitrary => "arbitrary",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SideEffectType {
    Pure,
    DataflowSideEffecting,
    SideEffecting,
}

impl SideEffectType {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pure => "pure",
            Self::DataflowSideEffecting => "dataflow_side_effecting",
            Self::SideEffecting => "side_effecting",
        }
    }
}
