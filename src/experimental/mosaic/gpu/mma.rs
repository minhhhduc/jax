//! Source translation of `jax/experimental/mosaic/gpu/mma.py`
//! (`MMALayouts::for_shape` warp-tile selection and `ptx_dtype_str`).

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};
use crate::_src::dtypes::DType;

pub const MMA_WARPGROUP_SIZE: usize = 128;

fn zero_division_error() -> CoreIrError {
    CoreIrError::Source(SourceError::new(
        SourceErrorClass::ZeroDivisionError,
        "integer division or modulo by zero",
    ))
}

/// Warp distribution `(m_warps, n_warps)` along M and N dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MmaWarpConfig {
    pub m_warps: usize,
    pub n_warps: usize,
    pub elems_per_reg: usize,
    pub k: usize,
    pub sub_k: usize,
}

impl MmaWarpConfig {
    pub fn new(bitwidth: usize, m_warps: usize) -> Result<Self, CoreIrError> {
        if bitwidth == 0 {
            return Err(zero_division_error());
        }
        if !matches!(m_warps, 1 | 2 | 4) {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                format!("m_warps must be 1, 2, or 4, but got m_warps={m_warps}"),
            )));
        }
        let n_warps = 4 / m_warps;
        let elems_per_reg = (32 / bitwidth).max(1);
        let k = 8 * elems_per_reg;
        let sub_k = 4 * elems_per_reg;
        Ok(Self {
            m_warps,
            n_warps,
            elems_per_reg,
            k,
            sub_k,
        })
    }

    /// Exact translation of `MMALayouts.for_shape`.
    pub fn for_shape(bitwidth: usize, m: usize, n: usize) -> Result<Self, CoreIrError> {
        for m_warps in [4, 2, 1] {
            let n_warps = 4 / m_warps;
            if m.is_multiple_of(m_warps * 16) && n.is_multiple_of(n_warps * 8) {
                return Self::new(bitwidth, m_warps);
            }
        }
        Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            format!(
                "No valid m_warps in (1, 2, 4) for MMA shape ({m}, {n}): the accumulator tile (m_warps * 16, (4 // m_warps) * 8) must evenly divide the shape."
            ),
        )))
    }
}

/// Exact translation of `_ptx_dtype_str`.
pub fn ptx_dtype_str(dtype: DType, is_signed: Option<bool>) -> Result<String, CoreIrError> {
    match dtype {
        DType::Float8E4M3Fn => Ok("e4m3".to_owned()),
        DType::Float8E5M2 => Ok("e5m2".to_owned()),
        DType::Int8
        | DType::Int16
        | DType::Int32
        | DType::Int64
        | DType::Uint8
        | DType::Uint16
        | DType::Uint32
        | DType::Uint64 => {
            let signed = is_signed.ok_or_else(|| {
                CoreIrError::Source(SourceError::new(
                    SourceErrorClass::ValueError,
                    "is_signed must be specified for integer types",
                ))
            })?;
            let prefix = if signed { "s" } else { "u" };
            let width = match dtype {
                DType::Int8 | DType::Uint8 => 8,
                DType::Int16 | DType::Uint16 => 16,
                DType::Int32 | DType::Uint32 => 32,
                _ => 64,
            };
            Ok(format!("{prefix}{width}"))
        }
        other => Ok(format!("{other:?}")),
    }
}

/// Validate the source `mma` operand shapes before native lowering.
pub fn validate_mma_shape_contract(
    a_shape: &[usize],
    b_shape: &[usize],
    accumulator_shape: &[usize],
) -> Result<(usize, usize, usize), CoreIrError> {
    let [m, k] = a_shape else {
        return Err(value_error(format!(
            "Expected rank-2 A shape, got {a_shape:?}"
        )));
    };
    let [k2, n] = b_shape else {
        return Err(value_error(format!(
            "Expected rank-2 B shape, got {b_shape:?}"
        )));
    };
    let [m2, n2] = accumulator_shape else {
        return Err(value_error(format!(
            "Expected rank-2 accumulator shape, got {accumulator_shape:?}"
        )));
    };
    if m != m2 {
        return Err(value_error(format!("M mismatch: {m} != {m2}")));
    }
    if n != n2 {
        return Err(value_error(format!("N mismatch: {n} != {n2}")));
    }
    if k != k2 {
        return Err(value_error(format!("K mismatch: {k} != {k2}")));
    }
    Ok((*m, *n, *k))
}

/// Validate the source `mma` dtype and accumulator contract.
pub fn validate_mma_dtype_contract(
    operand_dtype: DType,
    other_operand_dtype: DType,
    accumulator_dtype: DType,
    accumulator_signed: Option<bool>,
) -> Result<(), CoreIrError> {
    if operand_dtype != other_operand_dtype {
        return Err(value_error(format!(
            "Dtype mismatch: {operand_dtype} != {other_operand_dtype}"
        )));
    }
    if !matches!(
        operand_dtype,
        DType::Bfloat16
            | DType::Float16
            | DType::Float64
            | DType::Float8E4M3Fn
            | DType::Float8E5M2
            | DType::Int4
            | DType::Int8
    ) {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            format!("Unsupported operand type: {operand_dtype}"),
        )));
    }
    if operand_dtype == DType::Int4 || operand_dtype == DType::Int8 {
        if accumulator_dtype != DType::Int32 {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::NotImplementedError,
                "Only s32 accumulator supported for integer operands",
            )));
        }
        if accumulator_signed != Some(true) {
            return Err(value_error(
                "Only signed accumulator supported for integer operands",
            ));
        }
    } else if operand_dtype == DType::Float64 {
        if accumulator_dtype != DType::Float64 {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::NotImplementedError,
                "Only f64 accumulator supported for f64 operands",
            )));
        }
    } else if accumulator_dtype != DType::Float32 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            "Only f32 accumulator supported for floating operands",
        )));
    }
    Ok(())
}

fn value_error(message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(SourceErrorClass::ValueError, message))
}

use crate::experimental::mosaic::gpu::fragmented_array::{LayoutDim, Tiling};

/// A tiled layout shape as constructed by `MMALayouts` (no `_check_canonical`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MmaTiledLayout {
    /// The (canonicalized) tiling.
    pub tiling: Tiling,
    /// Warp partition dimensions.
    pub warp_dims: Vec<LayoutDim>,
    /// Lane partition dimensions.
    pub lane_dims: Vec<LayoutDim>,
    /// The vectorized dimension.
    pub vector_dim: isize,
}

impl MmaTiledLayout {
    fn new(
        tiles: Vec<Vec<usize>>,
        warp_dims: Vec<LayoutDim>,
        lane_dims: Vec<LayoutDim>,
        vector_dim: isize,
    ) -> Result<Self, CoreIrError> {
        // The source passes `_check_canonical=False` and canonicalizes only the
        // tiling.
        let tiling = Tiling::new(tiles)?.canonicalize()?;
        Ok(Self {
            tiling,
            warp_dims,
            lane_dims,
            vector_dim,
        })
    }
}

/// Source `MMALayouts`: MMA operand/accumulator layouts for a warp configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MmaLayouts {
    /// LHS operand layout.
    pub lhs: MmaTiledLayout,
    /// RHS operand layout.
    pub rhs: MmaTiledLayout,
    /// Accumulator layout.
    pub acc: MmaTiledLayout,
}

impl MmaLayouts {
    /// Source `MMALayouts.__init__`.
    pub fn new(bitwidth: usize, m_warps: usize) -> Result<Self, CoreIrError> {
        let cfg = MmaWarpConfig::new(bitwidth, m_warps)?;
        let (m_warps, n_warps, elems_per_reg, k, sub_k) = (
            cfg.m_warps,
            cfg.n_warps,
            cfg.elems_per_reg,
            cfg.k,
            cfg.sub_k,
        );
        let lhs = MmaTiledLayout::new(
            vec![
                vec![m_warps * 16, k],
                vec![16, sub_k],
                vec![8, sub_k],
                vec![elems_per_reg],
            ],
            vec![LayoutDim::Dim(-7), LayoutDim::Replicated(4 / m_warps)],
            vec![LayoutDim::Dim(-3), LayoutDim::Dim(-2)],
            -1,
        )?;
        let rhs = MmaTiledLayout::new(
            vec![vec![k, n_warps * 8], vec![sub_k, 8], vec![elems_per_reg, 1]],
            vec![LayoutDim::Replicated(4 / n_warps), LayoutDim::Dim(-5)],
            vec![LayoutDim::Dim(-3), LayoutDim::Dim(-4)],
            -2,
        )?;
        let acc = MmaTiledLayout::new(
            vec![
                vec![m_warps * 16, n_warps * 8],
                vec![16, 8],
                vec![8, 8],
                vec![2],
            ],
            vec![LayoutDim::Dim(-7), LayoutDim::Dim(-6)],
            vec![LayoutDim::Dim(-3), LayoutDim::Dim(-2)],
            -1,
        )?;
        Ok(Self { lhs, rhs, acc })
    }

    /// Source `MMALayouts.for_shape`.
    pub fn for_shape(bitwidth: usize, m: usize, n: usize) -> Result<Self, CoreIrError> {
        Self::new(bitwidth, MmaWarpConfig::for_shape(bitwidth, m, n)?.m_warps)
    }
}
