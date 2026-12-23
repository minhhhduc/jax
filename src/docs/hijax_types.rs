//! Contract facade for `docs/hijax_types.ipynb`.

pub use crate::_src::hijax_examples::{
    get_tuple_element, make_tuple, matmul_rank1, outer, quantize, tuple_type, HiTuple,
    QuantizedArray, QuantizedType, Rank1, TupleType,
};
use crate::_src::hijax::{HiPspec, MappingSpec};

pub const NOTEBOOK_EXPORTS: &[&str] = &[
    "QArrayTy", "Quantize", "Dequantize", "MatmulQ", "QArraySpec", "QArrayP", "Rank1Ty",
    "Outer", "MatmulR1", "HiTup", "TupTy", "TupSpec", "MakeTup", "GetTupElt",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NotebookContract {
    pub custom_types: bool,
    pub lowering: bool,
    pub autodiff: bool,
    pub batching: bool,
    pub partitioning: bool,
    pub tuple_rusttree: bool,
}

pub const fn notebook_contract() -> NotebookContract {
    NotebookContract {
        custom_types: true,
        lowering: true,
        autodiff: true,
        batching: true,
        partitioning: true,
        tuple_rusttree: true,
    }
}

/// `QArrayP.to_lo`: the payload and scale share one partitioning descriptor.
pub fn qarray_partition(name: impl Into<String>) -> (HiPspec, HiPspec) {
    let spec = HiPspec::new(name);
    (spec.clone(), spec)
}

/// `QArraySpec` is a stateless mapping marker for the leading axis.
pub const fn qarray_mapping_spec() -> MappingSpec {
    MappingSpec
}
