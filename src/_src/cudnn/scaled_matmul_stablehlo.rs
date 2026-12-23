//! Port of `jax/_src/cudnn/scaled_matmul_stablehlo.py`.

use crate::_src::core::{CoreIrError, SourceError, SourceErrorClass};

/// Upstream `block_scaled_dot_name = "__op$block_scaled_dot"`.
pub const BLOCK_SCALED_DOT_NAME: &str = "__op$block_scaled_dot";

/// Upstream `BlockScaleConfig` descriptor.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockScaleConfig {
    pub mode: String,
    pub block_size: usize,
    pub data_type: String,
    pub scale_type: String,
    pub global_scale: Option<f32>,
    pub infer_only: bool,
}

impl BlockScaleConfig {
    pub fn new(
        mode: impl Into<String>,
        block_size: usize,
        data_type: impl Into<String>,
        scale_type: impl Into<String>,
        global_scale: Option<f32>,
        infer_only: bool,
    ) -> Self {
        Self {
            mode: mode.into(),
            block_size,
            data_type: data_type.into(),
            scale_type: scale_type.into(),
            global_scale,
            infer_only,
        }
    }

    /// Validate the source quantization mode before a native lowering.
    pub fn validate(&self) -> Result<(), CoreIrError> {
        if self.block_size == 0 {
            return Err(source_error(
                SourceErrorClass::AssertionError,
                "block_size must be positive",
            ));
        }
        match self.mode.as_str() {
            "mxfp8" | "mxfp4" => {
                if self.global_scale.is_some() {
                    return Err(source_error(
                        SourceErrorClass::AssertionError,
                        "global_scale must be None for MXFP modes",
                    ));
                }
                if self.scale_type != "float8_e8m0fnu" {
                    return Err(source_error(
                        SourceErrorClass::AssertionError,
                        "MXFP modes require float8_e8m0fnu scales",
                    ));
                }
            }
            "nvfp4" => {
                if self.global_scale.is_none() {
                    return Err(source_error(
                        SourceErrorClass::AssertionError,
                        "nvfp4 requires global_scale",
                    ));
                }
                if self.scale_type != "float8_e4m3fn" {
                    return Err(source_error(
                        SourceErrorClass::AssertionError,
                        "nvfp4 requires float8_e4m3fn scales",
                    ));
                }
            }
            other => {
                return Err(value_error(format!("Unrecognized mode: {other}.")));
            }
        }
        if self
            .global_scale
            .is_some_and(|scale| !scale.is_finite() || scale == 0.0)
        {
            return Err(value_error("global_scale must be finite and nonzero"));
        }
        Ok(())
    }
}

/// Upstream `default_layouts(*shapes)` returning reversed axis order per shape.
pub fn default_layouts(shapes: &[&[usize]]) -> Vec<Vec<usize>> {
    shapes
        .iter()
        .map(|s| (0..s.len()).rev().collect())
        .collect()
}

/// Upstream `element_type_to_backend_config_type(dtype)`.
pub fn element_type_to_backend_config_type(dtype: &str) -> Result<&'static str, CoreIrError> {
    match dtype {
        "bf16" | "bfloat16" => Ok("BF16"),
        "f16" | "float16" => Ok("F16"),
        "f32" | "float32" => Ok("F32"),
        other => Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::KeyError,
            format!("Unsupported backend config element type: {other}"),
        ))),
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ScaledMatmulConfig {
    pub preferred_element_type: Option<String>,
}

impl ScaledMatmulConfig {
    pub fn with_dtype(dtype: impl Into<String>) -> Self {
        Self {
            preferred_element_type: Some(dtype.into()),
        }
    }

    pub fn is_fp8(&self) -> bool {
        self.preferred_element_type
            .as_deref()
            .is_some_and(|d| d.starts_with("f8_"))
    }

    pub fn preferred_element_type(&self) -> &str {
        self.preferred_element_type.as_deref().unwrap_or("float32")
    }

    pub fn validate_preferred_element_type(&self) -> Result<(), CoreIrError> {
        match self.preferred_element_type() {
            "float32" | "f32" | "bfloat16" | "bf16" | "float16" | "f16" => Ok(()),
            other => Err(source_error(
                SourceErrorClass::TypeError,
                format!("Only support preferred_element_type in (f32, bf16, f16), but got {other}"),
            )),
        }
    }
}

fn source_error(class: SourceErrorClass, message: impl Into<String>) -> CoreIrError {
    CoreIrError::Source(SourceError::new(class, message))
}

fn value_error(message: impl Into<String>) -> CoreIrError {
    source_error(SourceErrorClass::ValueError, message)
}

/// Source dot-general dimension numbers after ensure_tuple.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DotDimensionNumbers {
    pub lhs_contracting: Vec<usize>,
    pub rhs_contracting: Vec<usize>,
    pub lhs_batch: Vec<usize>,
    pub rhs_batch: Vec<usize>,
}

impl DotDimensionNumbers {
    pub fn new(
        lhs_contracting: impl Into<Vec<usize>>,
        rhs_contracting: impl Into<Vec<usize>>,
        lhs_batch: impl Into<Vec<usize>>,
        rhs_batch: impl Into<Vec<usize>>,
    ) -> Self {
        Self {
            lhs_contracting: lhs_contracting.into(),
            rhs_contracting: rhs_contracting.into(),
            lhs_batch: lhs_batch.into(),
            rhs_batch: rhs_batch.into(),
        }
    }

    pub fn validate(&self, lhs_rank: usize, rhs_rank: usize) -> Result<(), CoreIrError> {
        if self.lhs_contracting.len() != self.rhs_contracting.len() {
            return Err(value_error(
                "lhs and rhs contracting dimensions must have equal size",
            ));
        }
        if self.lhs_batch.len() != self.rhs_batch.len() {
            return Err(value_error(
                "lhs and rhs batch dimensions must have equal size",
            ));
        }
        validate_axes(&self.lhs_contracting, &self.lhs_batch, lhs_rank, "lhs")?;
        validate_axes(&self.rhs_contracting, &self.rhs_batch, rhs_rank, "rhs")
    }
}

fn validate_axes(
    contracting: &[usize],
    batch: &[usize],
    rank: usize,
    side: &str,
) -> Result<(), CoreIrError> {
    if contracting.iter().chain(batch).any(|axis| *axis >= rank) {
        return Err(source_error(
            SourceErrorClass::IndexError,
            format!("{side} dimension number is out of bounds"),
        ));
    }
    let mut seen = Vec::with_capacity(contracting.len() + batch.len());
    for axis in contracting.iter().chain(batch) {
        if seen.contains(axis) {
            return Err(value_error(format!(
                "{side} contracting and batch dimensions must be distinct"
            )));
        }
        seen.push(*axis);
    }
    Ok(())
}

/// Source shape_normalization metadata, without executing a tensor transpose.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NormalizedShape {
    pub shape: [usize; 3],
    pub order: Vec<usize>,
    pub batch_shape: Vec<usize>,
    pub rows_shape: Vec<usize>,
    pub cols_shape: Vec<usize>,
}

pub fn shape_normalization(
    shape: &[usize],
    dimension_numbers: &DotDimensionNumbers,
) -> Result<NormalizedShape, CoreIrError> {
    dimension_numbers.validate(shape.len(), shape.len())?;
    let contracting = &dimension_numbers.lhs_contracting;
    let batch = &dimension_numbers.lhs_batch;
    let mut order = batch.clone();
    order.extend(
        (0..shape.len()).filter(|axis| !contracting.contains(axis) && !batch.contains(axis)),
    );
    order.extend(contracting.iter().copied());
    let batch_shape: Vec<_> = batch.iter().map(|axis| shape[*axis]).collect();
    let rows_shape: Vec<_> = (0..shape.len())
        .filter(|axis| !contracting.contains(axis) && !batch.contains(axis))
        .map(|axis| shape[axis])
        .collect();
    let cols_shape: Vec<_> = contracting.iter().map(|axis| shape[*axis]).collect();
    Ok(NormalizedShape {
        shape: [
            checked_product(&batch_shape)?,
            checked_product(&rows_shape)?,
            checked_product(&cols_shape)?,
        ],
        order,
        batch_shape,
        rows_shape,
        cols_shape,
    })
}

fn checked_product(shape: &[usize]) -> Result<usize, CoreIrError> {
    shape.iter().try_fold(1usize, |product, dim| {
        product
            .checked_mul(*dim)
            .ok_or_else(|| value_error("shape product overflow"))
    })
}

/// Source compute_dot_output_shape.
pub fn compute_dot_output_shape(
    lhs_shape: &[usize],
    rhs_shape: &[usize],
    dimensions: &DotDimensionNumbers,
) -> Result<Vec<usize>, CoreIrError> {
    dimensions.validate(lhs_shape.len(), rhs_shape.len())?;
    if dimensions
        .lhs_batch
        .iter()
        .zip(&dimensions.rhs_batch)
        .any(|(lhs, rhs)| lhs_shape[*lhs] != rhs_shape[*rhs])
    {
        return Err(value_error("batch dimensions must have equal sizes"));
    }
    if dimensions
        .lhs_contracting
        .iter()
        .zip(&dimensions.rhs_contracting)
        .any(|(lhs, rhs)| lhs_shape[*lhs] != rhs_shape[*rhs])
    {
        return Err(value_error("contracting dimensions must have equal sizes"));
    }
    let mut result = dimensions
        .lhs_batch
        .iter()
        .map(|axis| lhs_shape[*axis])
        .collect::<Vec<_>>();
    result.extend(
        (0..lhs_shape.len())
            .filter(|axis| {
                !dimensions.lhs_contracting.contains(axis) && !dimensions.lhs_batch.contains(axis)
            })
            .map(|axis| lhs_shape[axis]),
    );
    result.extend(
        (0..rhs_shape.len())
            .filter(|axis| {
                !dimensions.rhs_contracting.contains(axis) && !dimensions.rhs_batch.contains(axis)
            })
            .map(|axis| rhs_shape[axis]),
    );
    Ok(result)
}

/// Source ensure_tuple: Rust's vectors already carry the canonical form.
pub fn ensure_tuple(dimensions: DotDimensionNumbers) -> DotDimensionNumbers {
    dimensions
}

#[derive(Debug, Clone, PartialEq)]
pub struct ScaledMatmulDescriptor {
    pub lhs_shape: [usize; 3],
    pub rhs_shape: [usize; 3],
    pub lhs_scale_shape: [usize; 3],
    pub rhs_scale_shape: [usize; 3],
    pub output_shape: [usize; 3],
    pub preferred_element_type: String,
}

pub fn validate_scaled_matmul_shapes(
    lhs_shape: &[usize],
    rhs_shape: &[usize],
    lhs_scale_shape: &[usize],
    rhs_scale_shape: &[usize],
) -> Result<[usize; 3], CoreIrError> {
    if lhs_shape.len() != 3
        || rhs_shape.len() != 3
        || lhs_scale_shape.len() != 3
        || rhs_scale_shape.len() != 3
    {
        return Err(source_error(
            SourceErrorClass::TypeError,
            "scaled_matmul expects four rank-3 operands",
        ));
    }
    if lhs_shape[0] != rhs_shape[0] {
        return Err(source_error(
            SourceErrorClass::AssertionError,
            "lhs and rhs batch dimensions must match",
        ));
    }
    if lhs_shape[2] != rhs_shape[2] {
        return Err(source_error(
            SourceErrorClass::AssertionError,
            "lhs and rhs contracting dimensions must match",
        ));
    }
    if lhs_scale_shape[0] != lhs_shape[0]
        || lhs_scale_shape[1] != lhs_shape[1]
        || rhs_scale_shape[0] != rhs_shape[0]
        || rhs_scale_shape[1] != rhs_shape[1]
    {
        return Err(value_error(
            "scale shapes must match batch and row dimensions",
        ));
    }
    if lhs_scale_shape[2] == 0
        || rhs_scale_shape[2] == 0
        || lhs_shape[2] % lhs_scale_shape[2] != 0
        || rhs_shape[2] % rhs_scale_shape[2] != 0
    {
        return Err(source_error(
            SourceErrorClass::AssertionError,
            "scale block count must divide the contracting dimension",
        ));
    }
    Ok([lhs_shape[0], lhs_shape[1], rhs_shape[1]])
}

pub fn build_scaled_matmul_descriptor(
    lhs_shape: &[usize],
    rhs_shape: &[usize],
    lhs_scale_shape: &[usize],
    rhs_scale_shape: &[usize],
    config: &ScaledMatmulConfig,
) -> Result<ScaledMatmulDescriptor, CoreIrError> {
    let output_shape =
        validate_scaled_matmul_shapes(lhs_shape, rhs_shape, lhs_scale_shape, rhs_scale_shape)?;
    config.validate_preferred_element_type()?;
    Ok(ScaledMatmulDescriptor {
        lhs_shape: lhs_shape.try_into().unwrap(),
        rhs_shape: rhs_shape.try_into().unwrap(),
        lhs_scale_shape: lhs_scale_shape.try_into().unwrap(),
        rhs_scale_shape: rhs_scale_shape.try_into().unwrap(),
        output_shape,
        preferred_element_type: config.preferred_element_type().to_owned(),
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatmulSharding {
    pub spec: [Option<Vec<String>>; 3],
}

impl MatmulSharding {
    pub fn new(spec: [Option<Vec<String>>; 3]) -> Self {
        Self { spec }
    }
}

pub fn check_shardings(shardings: &[MatmulSharding]) -> Result<(), CoreIrError> {
    if shardings.len() != 4 {
        return Err(source_error(
            SourceErrorClass::TypeError,
            format!(
                "shardings should container 4 inputs, but got {}",
                shardings.len()
            ),
        ));
    }
    if shardings[0].spec.len() != 3 || shardings[1].spec.len() != 3 {
        return Err(source_error(
            SourceErrorClass::TypeError,
            format!(
                "shardings specs rank should be 3, but got lhs: {} and rhs: {}",
                shardings[0].spec.len(),
                shardings[1].spec.len()
            ),
        ));
    }
    if shardings[0].spec[0] != shardings[1].spec[0] {
        return Err(source_error(
            SourceErrorClass::TypeError,
            "shardings spec for batch dim should be same, but got lhs and rhs",
        ));
    }
    Ok(())
}

pub fn are_specs_overlapping(lhs: Option<&[String]>, rhs: Option<&[String]>) -> bool {
    lhs.is_some_and(|lhs| rhs.is_some_and(|rhs| lhs.iter().any(|axis| rhs.contains(axis))))
}

pub fn enable_reduce_scatter(lhs: &MatmulSharding, rhs: &MatmulSharding) -> bool {
    lhs.spec[2].is_some()
        && lhs.spec[2] == rhs.spec[2]
        && lhs.spec[1].is_some()
        && lhs.spec[1] == rhs.spec[1]
}

pub fn enable_all_reduce(lhs: &MatmulSharding, rhs: &MatmulSharding) -> bool {
    lhs.spec[2].is_some() && lhs.spec[2] == rhs.spec[2] && rhs.spec[1].is_none()
}

pub fn get_output_sharding(shardings: &[MatmulSharding]) -> Result<MatmulSharding, CoreIrError> {
    check_shardings(shardings)?;
    let lhs = &shardings[0];
    let rhs = &shardings[1];
    if enable_reduce_scatter(lhs, rhs) {
        return Ok(lhs.clone());
    }
    let n_spec = if are_specs_overlapping(lhs.spec[1].as_deref(), rhs.spec[1].as_deref()) {
        None
    } else {
        rhs.spec[1].clone()
    };
    Ok(MatmulSharding::new([
        lhs.spec[0].clone(),
        lhs.spec[1].clone(),
        n_spec,
    ]))
}

pub fn get_reduce_scatter_dim(
    lhs: &MatmulSharding,
    rhs: &MatmulSharding,
    output: &MatmulSharding,
) -> Option<usize> {
    if lhs.spec[2].is_none() || lhs.spec[2] != rhs.spec[2] {
        return None;
    }
    if output.spec[1] == lhs.spec[2] {
        return Some(1);
    }
    if output.spec[2] == lhs.spec[2] {
        return Some(2);
    }
    None
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardingPartitionPlan {
    pub argument_shardings: [MatmulSharding; 4],
    pub output_sharding: MatmulSharding,
    pub reduce_scatter_dim: Option<usize>,
    pub all_reduce: bool,
}

pub fn supported_in_out_sharding(
    lhs: &MatmulSharding,
    rhs: &MatmulSharding,
    output: &MatmulSharding,
    reduce_scatter_dim: Option<usize>,
) -> ShardingPartitionPlan {
    let batch = lhs.spec[0].clone();
    let m = lhs.spec[1].clone();
    let n = rhs.spec[1].clone();
    let k = lhs.spec[2].clone();
    let all_reduce = enable_all_reduce(lhs, rhs);
    let (lhs_spec, rhs_spec, out_spec) = match reduce_scatter_dim {
        Some(1) => (
            [batch.clone(), None, k.clone()],
            [batch.clone(), n, k.clone()],
            [batch, k, rhs.spec[1].clone()],
        ),
        Some(2) => (
            [batch.clone(), m.clone(), k.clone()],
            [batch.clone(), None, k.clone()],
            [batch, m, k],
        ),
        Some(_) | None => {
            let k = if all_reduce { k } else { None };
            let (m, n) = if are_specs_overlapping(lhs.spec[1].as_deref(), rhs.spec[1].as_deref()) {
                if output.spec[2] == rhs.spec[1] {
                    (None, n)
                } else {
                    (m, None)
                }
            } else {
                (m, n)
            };
            (
                [batch.clone(), m.clone(), k.clone()],
                [batch.clone(), n.clone(), k],
                [batch, m, n],
            )
        }
    };
    let lhs = MatmulSharding::new(lhs_spec);
    let rhs = MatmulSharding::new(rhs_spec);
    let out = MatmulSharding::new(out_spec);
    ShardingPartitionPlan {
        argument_shardings: [lhs.clone(), rhs.clone(), lhs, rhs],
        output_sharding: out,
        reduce_scatter_dim,
        all_reduce,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuantizePlan {
    pub input_shape: Vec<usize>,
    pub block_size: usize,
    pub blocks: usize,
    pub mode: String,
    pub data_type: String,
    pub scale_type: String,
}

/// Validate the quantization contract; quantization itself remains a native or
/// JAX numerical provider operation.
pub fn quantize_plan(
    input_shape: &[usize],
    config: &BlockScaleConfig,
) -> Result<QuantizePlan, CoreIrError> {
    config.validate()?;
    let contract_dim = *input_shape
        .last()
        .ok_or_else(|| value_error("quantize expects a non-scalar input"))?;
    if contract_dim < config.block_size || contract_dim % config.block_size != 0 {
        return Err(source_error(
            SourceErrorClass::AssertionError,
            "contracting dimension must be a multiple of block_size",
        ));
    }
    Ok(QuantizePlan {
        input_shape: input_shape.to_vec(),
        block_size: config.block_size,
        blocks: contract_dim / config.block_size,
        mode: config.mode.clone(),
        data_type: config.data_type.clone(),
        scale_type: config.scale_type.clone(),
    })
}

pub fn default_mxfp8_config() -> BlockScaleConfig {
    BlockScaleConfig::new("mxfp8", 32, "float8_e4m3fn", "float8_e8m0fnu", None, false)
}

#[derive(Debug, Clone, PartialEq)]
pub struct ScaledDotDescriptor {
    pub lhs_shape: Vec<usize>,
    pub rhs_shape: Vec<usize>,
    pub output_shape: Vec<usize>,
    pub dimensions: DotDimensionNumbers,
    pub preferred_element_type: String,
    pub configs: [BlockScaleConfig; 3],
}

pub fn scaled_dot_general_descriptor(
    lhs_shape: &[usize],
    rhs_shape: &[usize],
    dimensions: DotDimensionNumbers,
    preferred_element_type: Option<&str>,
    configs: Option<[BlockScaleConfig; 3]>,
) -> Result<ScaledDotDescriptor, CoreIrError> {
    let preferred = preferred_element_type.unwrap_or("float32");
    if !matches!(
        preferred,
        "float32" | "f32" | "bfloat16" | "bf16" | "float16" | "f16"
    ) {
        return Err(source_error(
            SourceErrorClass::TypeError,
            format!("Only support preferred_element_type in (f32, bf16, f16), but got {preferred}"),
        ));
    }
    let dimensions = ensure_tuple(dimensions);
    let output_shape = compute_dot_output_shape(lhs_shape, rhs_shape, &dimensions)?;
    let configs = configs.unwrap_or_else(|| {
        let config = default_mxfp8_config();
        [config.clone(), config.clone(), config]
    });
    for config in &configs {
        config.validate()?;
    }
    Ok(ScaledDotDescriptor {
        lhs_shape: lhs_shape.to_vec(),
        rhs_shape: rhs_shape.to_vec(),
        output_shape,
        dimensions,
        preferred_element_type: preferred.to_owned(),
        configs,
    })
}

/// Source ensure_batch_dim shape-only equivalent.
pub fn ensure_batch_dim(
    lhs_shape: &[usize],
    rhs_shape: &[usize],
    dimensions: &DotDimensionNumbers,
) -> (Vec<usize>, Vec<usize>, DotDimensionNumbers) {
    let mut lhs = lhs_shape.to_vec();
    let mut rhs = rhs_shape.to_vec();
    let mut dimensions = dimensions.clone();
    if dimensions.lhs_batch.is_empty() {
        dimensions.lhs_batch.push(lhs.len());
        lhs.push(1);
    }
    if dimensions.rhs_batch.is_empty() {
        dimensions.rhs_batch.push(rhs.len());
        rhs.push(1);
    }
    (lhs, rhs, dimensions)
}

pub fn validate_e8m0_conversion(dtype: &str) -> Result<(), CoreIrError> {
    match dtype {
        "float16" | "f16" | "float32" | "f32" => Ok(()),
        other => Err(value_error(format!(
            "unsupported e8m0 target dtype: {other}"
        ))),
    }
}

/// Native providers consume this descriptor instead of a hand-written kernel.
pub trait ScaledMatmulProvider: Send + Sync {
    fn lower_scaled_matmul(&self, descriptor: &ScaledMatmulDescriptor) -> Result<(), SourceError>;
}
