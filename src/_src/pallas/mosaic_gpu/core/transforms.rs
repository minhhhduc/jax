use super::*;

/// Source `OOBFillMode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OOBFillMode {
    /// Undefined behavior for out-of-bounds accesses.
    Undefined,
    /// Promises accesses stay in bounds.
    PromiseInBounds,
    /// Fills out-of-bounds accesses with zeros.
    Zeros,
}

/// Source `SwizzleTransform`: requires the trailing dimension to match the
/// swizzle width in elements.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SwizzleTransform {
    /// Swizzle width in bytes (32, 64, or 128).
    pub swizzle: usize,
}

impl SwizzleTransform {
    /// Source `__post_init__`.
    pub fn new(swizzle: usize) -> Result<Self, CoreIrError> {
        if !matches!(swizzle, 32 | 64 | 128) {
            return Err(value_error(format!(
                "Swizzle {swizzle} is not supported. Only 32, 64 and 128 are accepted."
            )));
        }
        Ok(Self { swizzle })
    }

    /// Source `UnswizzleRef.swizzle_elems`.
    pub fn swizzle_elems(swizzle: usize, dtype: DType) -> Result<usize, CoreIrError> {
        let bits =
            usize::from(itemsize_bits(dtype).map_err(|error| value_error(error.to_string()))?);
        Ok((swizzle * 8) / bits)
    }
}

impl Transform for SwizzleTransform {
    fn transform_type(&self, x: &AbstractValueRef) -> Result<AbstractValueRef, CoreIrError> {
        let Some(shape) = shape_as_usizes(x)? else {
            return Err(CoreIrError::UnsupportedProvider {
                operation: "SwizzleTransform.transform_type on a ref aval",
            });
        };
        let comparison = x
            .comparison()
            .ok_or_else(|| value_error("expected a shaped aval"))?;
        let swizzle_elems = Self::swizzle_elems(self.swizzle, comparison.dtype)?;
        if shape.last() != Some(&swizzle_elems) {
            return Err(value_error(format!(
                "Swizzle {} requires the trailing dimension to be of size {swizzle_elems}, but got shape: {shape:?}",
                self.swizzle
            )));
        }
        Ok(x.clone())
    }

    fn undo(&self, _x: &AbstractValueRef) -> Result<Box<dyn Transform>, CoreIrError> {
        Ok(Box::new(UnswizzleRef {
            swizzle: self.swizzle,
        }))
    }

    fn pretty_print(&self, _context: &crate::_src::core::JaxprPpContext) -> Doc {
        pp::text(format!("{{swizzle({})}}", self.swizzle), None, None, None)
    }
}

/// Source `UnswizzleRef`: the inverse of [`SwizzleTransform`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnswizzleRef {
    /// Swizzle width in bytes.
    pub swizzle: usize,
}

impl UnswizzleRef {
    /// Source `swizzle_elems`.
    pub fn swizzle_elems(&self, dtype: DType) -> Result<usize, CoreIrError> {
        SwizzleTransform::swizzle_elems(self.swizzle, dtype)
    }

    /// Source `commute_transpose`: the swizzled dimension must stay last.
    pub fn commute_transpose(
        &self,
        transpose: &TransposeTransform,
    ) -> Result<TransposeTransform, CoreIrError> {
        let perm = &transpose.permutation;
        if perm.last() != Some(&(perm.len() - 1)) {
            return Err(value_error("Can't transpose the swizzled dimension."));
        }
        Ok(transpose.clone())
    }

    /// Source `commute_reshape`.
    pub fn commute_reshape(
        &self,
        aval: &AbstractValueRef,
        transform: &crate::_src::state::types::ReshapeTransform,
    ) -> Result<crate::_src::state::types::ReshapeTransform, CoreIrError> {
        let comparison = aval
            .comparison()
            .ok_or_else(|| value_error("commute_reshape needs a shaped aval"))?;
        let swizzle_elems = self.swizzle_elems(comparison.dtype)?;
        let last = comparison
            .shape
            .last()
            .ok_or_else(|| value_error("Reshape requires a non-empty shape"))
            .and_then(|dim| {
                usize::try_from(dim.clone())
                    .map_err(|_| value_error("Shape dimensions must be non-negative"))
            })?;
        if last != swizzle_elems {
            return Err(value_error(format!(
                "Reshape shape {:?} is not divisible by swizzle elements {swizzle_elems}",
                comparison.shape
            )));
        }
        Ok(transform.clone())
    }
}

impl Transform for UnswizzleRef {
    fn transform_type(&self, x: &AbstractValueRef) -> Result<AbstractValueRef, CoreIrError> {
        Ok(x.clone())
    }

    fn undo(&self, _x: &AbstractValueRef) -> Result<Box<dyn Transform>, CoreIrError> {
        Ok(Box::new(SwizzleTransform {
            swizzle: self.swizzle,
        }))
    }

    fn pretty_print(&self, _context: &crate::_src::core::JaxprPpContext) -> Doc {
        pp::text(format!("{{unswizzle({})}}", self.swizzle), None, None, None)
    }

    fn swizzle_width(&self) -> Option<usize> {
        Some(self.swizzle)
    }
}

/// Source `CollapseLeadingBatchDimensionsTransform`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CollapseLeadingBatchDimensionsTransform;

impl Transform for CollapseLeadingBatchDimensionsTransform {
    fn transform_type(&self, x: &AbstractValueRef) -> Result<AbstractValueRef, CoreIrError> {
        let Some(shape) = shape_as_usizes(x)? else {
            return Err(CoreIrError::UnsupportedProvider {
                operation: "CollapseLeadingBatchDimensionsTransform (ref aval)",
            });
        };
        if shape.len() < 2 {
            return Err(value_error(format!("Unsupported ndim: {}", shape.len())));
        }
        let batch_size = shape[..shape.len() - 2]
            .iter()
            .try_fold(1usize, |size, &dim| {
                size.checked_mul(dim)
                    .ok_or_else(|| overflow_error("batch size exceeds usize"))
            })?;
        let collapsed = batch_size
            .checked_mul(shape[shape.len() - 1])
            .ok_or_else(|| overflow_error("collapsed batch size exceeds usize"))?;
        let new_shape = vec![
            num_bigint::BigInt::from(shape[shape.len() - 2]),
            num_bigint::BigInt::from(collapsed),
        ];
        reshape(x, new_shape)
    }

    fn undo(&self, x: &AbstractValueRef) -> Result<Box<dyn Transform>, CoreIrError> {
        let Some(shape) = shape_as_usizes(x)? else {
            return Err(CoreIrError::UnsupportedProvider {
                operation: "CollapseLeadingBatchDimensionsTransform.undo (ref aval)",
            });
        };
        Ok(Box::new(ExpandLeadingBatchDimensionsTransform {
            batch_shape: shape[..shape.len().saturating_sub(2)].to_vec(),
        }))
    }

    fn pretty_print(&self, _context: &crate::_src::core::JaxprPpContext) -> Doc {
        pp::text("{collapse_leading_batch}", None, None, None)
    }
}

/// Source `ExpandLeadingBatchDimensionsTransform`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpandLeadingBatchDimensionsTransform {
    /// The leading batch shape to restore.
    pub batch_shape: Vec<usize>,
}

impl Transform for ExpandLeadingBatchDimensionsTransform {
    fn transform_type(&self, x: &AbstractValueRef) -> Result<AbstractValueRef, CoreIrError> {
        let Some(shape) = shape_as_usizes(x)? else {
            return Err(CoreIrError::UnsupportedProvider {
                operation: "ExpandLeadingBatchDimensionsTransform (ref aval)",
            });
        };
        if shape.len() != 2 {
            return Err(value_error(format!("Unsupported shape: {shape:?}")));
        }
        let batch_size = self.batch_shape.iter().try_fold(1usize, |size, &dim| {
            size.checked_mul(dim)
                .ok_or_else(|| overflow_error("batch size exceeds usize"))
        })?;
        if batch_size == 0 {
            return Err(zero_division_error("integer modulo by zero"));
        }
        if shape[1] % batch_size != 0 {
            return Err(value_error(format!(
                "Second dimension {} must be divisible by batch_size {batch_size}",
                shape[1]
            )));
        }
        let mut new_shape: Vec<num_bigint::BigInt> = self
            .batch_shape
            .iter()
            .map(|&dim| num_bigint::BigInt::from(dim))
            .collect();
        new_shape.push(num_bigint::BigInt::from(shape[0]));
        new_shape.push(num_bigint::BigInt::from(shape[1] / batch_size));
        reshape(x, new_shape)
    }

    fn undo(&self, _x: &AbstractValueRef) -> Result<Box<dyn Transform>, CoreIrError> {
        Ok(Box::new(CollapseLeadingBatchDimensionsTransform))
    }

    fn pretty_print(&self, _context: &crate::_src::core::JaxprPpContext) -> Doc {
        pp::text("{expand_leading_batch}", None, None, None)
    }
}

/// Source `IdentityTransform`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IdentityTransform;

impl Transform for IdentityTransform {
    fn transform_type(&self, x: &AbstractValueRef) -> Result<AbstractValueRef, CoreIrError> {
        Ok(x.clone())
    }

    fn undo(&self, _x: &AbstractValueRef) -> Result<Box<dyn Transform>, CoreIrError> {
        Ok(Box::new(IdentityTransform))
    }

    fn pretty_print(&self, _context: &crate::_src::core::JaxprPpContext) -> Doc {
        pp::text("{identity}", None, None, None)
    }
}

/// Source `BarrierType` metadata (its extended dtype is not representable).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BarrierType {
    /// Number of arrivals.
    pub num_arrivals: usize,
    /// Whether the barrier orders TensorCore operations.
    pub orders_tensor_core: bool,
}

impl BarrierType {
    /// Source dtype name.
    pub const fn name(&self) -> &'static str {
        "barrier"
    }
}

/// Source `ClusterBarrierType` metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClusterBarrierType {
    /// Collective axes (axis name or tuple of names per entry).
    pub collective_axes: Vec<Vec<String>>,
    /// Number of arrivals.
    pub num_arrivals: usize,
    /// Whether the barrier orders TensorCore operations.
    pub orders_tensor_core: bool,
    /// Whether the leader tracks the barrier.
    pub leader_tracked: bool,
}

impl ClusterBarrierType {
    /// Source dtype name.
    pub const fn name(&self) -> &'static str {
        "cluster_barrier"
    }
}

/// Source `Barrier`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Barrier {
    /// Number of arrivals.
    pub num_arrivals: usize,
    /// Shape of the barrier array.
    pub num_barriers: Vec<usize>,
    /// Whether the barrier orders TensorCore operations.
    pub orders_tensor_core: bool,
}

impl Default for Barrier {
    fn default() -> Self {
        Self {
            num_arrivals: 1,
            num_barriers: Vec::new(),
            orders_tensor_core: false,
        }
    }
}

impl Barrier {
    /// Source `__post_init__`.
    pub fn new(
        num_arrivals: usize,
        num_barriers: Vec<usize>,
        orders_tensor_core: bool,
    ) -> Result<Self, CoreIrError> {
        if num_arrivals < 1 {
            return Err(value_error(format!(
                "Num arrivals must be at least 1, but got {num_arrivals}"
            )));
        }
        Ok(Self {
            num_arrivals,
            num_barriers,
            orders_tensor_core,
        })
    }

    /// Source `get_array_aval`.
    pub fn get_array_aval(&self) -> CoreIrError {
        value_error("Barriers are not arrays")
    }

    /// Source `get_ref_aval`: needs an extended barrier dtype.
    pub fn get_ref_aval(&self) -> CoreIrError {
        CoreIrError::UnsupportedProvider {
            operation: "mosaic_gpu.Barrier.get_ref_aval (extended barrier dtype)",
        }
    }
}

/// Source `ClusterBarrier`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClusterBarrier {
    /// Collective axes.
    pub collective_axes: Vec<Vec<String>>,
    /// Shape of the barrier array.
    pub num_barriers: Vec<usize>,
    /// Number of arrivals.
    pub num_arrivals: usize,
    /// Whether the barrier orders TensorCore operations.
    pub orders_tensor_core: bool,
    /// Whether the leader tracks the barrier.
    pub leader_tracked: bool,
}

impl ClusterBarrier {
    /// Source `__post_init__`.
    pub fn new(
        collective_axes: Vec<Vec<String>>,
        num_barriers: Vec<usize>,
        num_arrivals: usize,
        orders_tensor_core: bool,
        leader_tracked: bool,
    ) -> Result<Self, CoreIrError> {
        if num_arrivals < 1 {
            return Err(value_error(format!(
                "Num arrivals must be at least 1, but got {num_arrivals}"
            )));
        }
        Ok(Self {
            collective_axes,
            num_barriers,
            num_arrivals,
            orders_tensor_core,
            leader_tracked,
        })
    }

    /// Source `get_array_aval`.
    pub fn get_array_aval(&self) -> CoreIrError {
        value_error("Cluster barriers are not arrays")
    }

    /// Source `get_ref_aval`: needs an extended barrier dtype.
    pub fn get_ref_aval(&self) -> CoreIrError {
        CoreIrError::UnsupportedProvider {
            operation: "mosaic_gpu.ClusterBarrier.get_ref_aval (extended barrier dtype)",
        }
    }
}

/// Source GPU `BlockSpec.to_block_mapping` validation.
pub fn validate_gpu_block_spec(
    has_collective_axes: bool,
    transforms: usize,
) -> Result<(), CoreIrError> {
    if has_collective_axes {
        return Err(value_error(
            "collective_axes is not supported in pallas_call. Use plgpu.kernel with plgpu.emit_pipeline_warp_specialized instead.",
        ));
    }
    if transforms != 0 {
        return Err(assertion_error("assert not self.transforms"));
    }
    Ok(())
}

/// Source `Im2ColTransform`: a windowed view of a channels-last GMEM ref.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Im2ColTransform {
    /// Window size along each spatial dimension.
    pub window_shape: Vec<usize>,
    /// `(lo, hi)` padding along each spatial dimension.
    pub padding: Vec<(isize, isize)>,
}

impl Im2ColTransform {
    /// Source `__post_init__` validation.
    pub fn new(
        window_shape: Vec<usize>,
        padding: Vec<(isize, isize)>,
    ) -> Result<Self, CoreIrError> {
        let num_spatial = window_shape.len();
        if !matches!(num_spatial, 1 | 2 | 3) {
            return Err(value_error(format!(
                "im2col_ref requires 1, 2, or 3 spatial dimensions, got {num_spatial} ({window_shape:?})"
            )));
        }
        if padding.len() != num_spatial {
            return Err(value_error(format!(
                "Expected {num_spatial} (pad_lo, pad_hi) pairs in padding, got {}",
                padding.len()
            )));
        }
        let max_window_size = 1usize << (16 / num_spatial);
        let max_bound = (max_window_size / 2) as isize;
        for (index, (&k, &(pad_lo, pad_hi))) in window_shape.iter().zip(&padding).enumerate() {
            if k < 1 || k > max_window_size {
                return Err(value_error(format!(
                    "window_shape[{index}] must be in [1, {max_window_size}] with {num_spatial} spatial dims, got {k}"
                )));
            }
            if pad_lo < 0 || pad_hi < 0 {
                return Err(value_error(format!(
                    "padding[{index}] must be non-negative, got ({pad_lo}, {pad_hi})"
                )));
            }
            if pad_lo > max_bound {
                return Err(value_error(format!(
                    "padding[{index}][0] must be at most {max_bound} with {num_spatial} spatial dims, got {pad_lo}"
                )));
            }
            let min_pad_hi = 0isize.max(k as isize - 1 - max_bound);
            let max_pad_hi = k as isize - 2 + max_bound;
            if pad_hi < min_pad_hi || pad_hi > max_pad_hi {
                return Err(value_error(format!(
                    "padding[{index}][1] must be in [{min_pad_hi}, {max_pad_hi}] with window_shape[{index}]={k} and {num_spatial} spatial dims, got {pad_hi}"
                )));
            }
        }
        Ok(Self {
            window_shape,
            padding,
        })
    }

    /// Source `window_start_bounds`.
    pub fn window_start_bounds(&self) -> Vec<(isize, isize)> {
        self.window_shape
            .iter()
            .zip(&self.padding)
            .map(|(&k, &(pad_lo, pad_hi))| (-pad_lo, pad_hi - k as isize + 1))
            .collect()
    }

    /// Source `spatial_out_shape`.
    pub fn spatial_out_shape(&self, gmem_shape: &[usize]) -> Result<Vec<isize>, CoreIrError> {
        if gmem_shape.len() < 2 || gmem_shape.len() - 2 != self.window_shape.len() {
            return Err(value_error(format!(
                "Expected a rank-{} (N, *spatial, C) shape, got {:?}",
                self.window_shape.len() + 2,
                gmem_shape
            )));
        }
        let bounds = self.window_start_bounds();
        gmem_shape[1..gmem_shape.len() - 1]
            .iter()
            .zip(&bounds)
            .map(|(&size, &(lo, hi))| {
                let size = isize::try_from(size)
                    .map_err(|_| overflow_error("spatial dimension exceeds isize"))?;
                size.checked_add(hi)
                    .and_then(|size| size.checked_sub(lo))
                    .ok_or_else(|| overflow_error("spatial output dimension exceeds isize"))
            })
            .collect()
    }
}

impl Transform for Im2ColTransform {
    fn transform_type(&self, x: &AbstractValueRef) -> Result<AbstractValueRef, CoreIrError> {
        let Some(shape) = shape_as_usizes(x)? else {
            return Err(CoreIrError::UnsupportedProvider {
                operation: "Im2ColTransform.transform_type on a ref aval",
            });
        };
        let expected_ndim = self.window_shape.len() + 2;
        if shape.len() != expected_ndim {
            return Err(value_error(format!(
                "im2col_ref with {} spatial dims requires a rank-{expected_ndim} (N, *spatial, C) reference, got shape {shape:?}",
                self.window_shape.len()
            )));
        }
        let spatial_out = self.spatial_out_shape(&shape)?;
        for (index, &out) in spatial_out.iter().enumerate() {
            if out < 1 {
                return Err(value_error(format!(
                    "im2col_ref spatial dim {index} has non-positive output size {out} for input size {}, window size {}, and padding {:?}",
                    shape[index + 1],
                    self.window_shape[index],
                    self.padding[index]
                )));
            }
        }
        let spatial_windows = spatial_out.iter().try_fold(1usize, |windows, &out| {
            windows
                .checked_mul(
                    usize::try_from(out)
                        .map_err(|_| overflow_error("number of windows exceeds usize"))?,
                )
                .ok_or_else(|| overflow_error("number of windows exceeds usize"))
        })?;
        let num_windows = shape[0]
            .checked_mul(spatial_windows)
            .ok_or_else(|| overflow_error("number of windows exceeds usize"))?;
        let mut new_shape: Vec<num_bigint::BigInt> = Vec::with_capacity(expected_ndim);
        new_shape.push(num_bigint::BigInt::from(num_windows));
        new_shape.extend(
            self.window_shape
                .iter()
                .map(|&k| num_bigint::BigInt::from(k)),
        );
        new_shape.push(num_bigint::BigInt::from(shape[shape.len() - 1]));
        reshape(x, new_shape)
    }

    fn pretty_print(&self, _context: &crate::_src::core::JaxprPpContext) -> Doc {
        pp::text(
            format!("{{im2col({:?})}}", self.window_shape),
            None,
            None,
            None,
        )
    }
}

/// Source `im2col_ref`: validate the ref has no transforms and eagerly check
/// its shape, then append the im2col transform.
pub fn im2col_ref(
    reference: &TransformedRef,
    aval: &AbstractValueRef,
    window_shape: Vec<usize>,
    padding: Option<Vec<(isize, isize)>>,
) -> Result<TransformedRef, CoreIrError> {
    if !reference.transforms().is_empty() {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "im2col_ref must be applied to an untransformed reference",
        )));
    }
    let padding = match padding {
        Some(padding) => padding,
        None => vec![(0, 0); window_shape.len()],
    };
    let transform = Im2ColTransform::new(window_shape, padding)?;
    transform.transform_type(aval)?;
    append_transform(reference, Arc::new(transform))
}

/// Source `ExtractAliasedRef`: bitcasts the underlying ref at an offset.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtractAliasedRef {
    /// The extracted dtype.
    pub dtype: DType,
    /// The extracted shape.
    pub shape: Vec<usize>,
    /// Byte or column offset into the backing ref.
    pub offset: usize,
    /// Index of the aliased group within the input RefUnion.
    pub alias_group_idx: usize,
}

impl ExtractAliasedRef {
    /// Source `from_ref` for a ref with `dtype`/`shape` metadata.
    pub fn from_ref(
        dtype: DType,
        shape: Vec<usize>,
        offset: usize,
        alias_group_idx: usize,
    ) -> Self {
        Self {
            dtype,
            shape,
            offset,
            alias_group_idx,
        }
    }
}

impl Transform for ExtractAliasedRef {
    fn transform_type(&self, x: &AbstractValueRef) -> Result<AbstractValueRef, CoreIrError> {
        let Some(comparison) = x.comparison() else {
            return Err(CoreIrError::UnsupportedProvider {
                operation: "ExtractAliasedRef.transform_type on a ref aval",
            });
        };
        Ok(AbstractValueRef::new(ShapedArray::new(
            self.shape
                .iter()
                .map(|&dim| num_bigint::BigInt::from(dim))
                .collect(),
            self.dtype,
            comparison.weak_type,
        )))
    }

    fn pretty_print(&self, _context: &crate::_src::core::JaxprPpContext) -> Doc {
        pp::text(
            format!("{{extract_aliased(offset={})}}", self.offset),
            None,
            None,
            None,
        )
    }
}

/// Source `_memory_effect`: GPU memory accesses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryEffect;

impl crate::_src::effects::Effect for MemoryEffect {}

/// Source `_memory_effect` effect value.
pub fn memory_effect() -> crate::_src::effects::EffectValue {
    static MEMORY_EFFECT: std::sync::LazyLock<crate::_src::effects::EffectValue> =
        std::sync::LazyLock::new(|| crate::_src::effects::EffectValue::new(MemoryEffect));
    MEMORY_EFFECT.clone()
}

/// Source `GPUMemoryRef` metadata (a GPU memory reference).
#[derive(Clone, Debug)]
pub struct GPUMemoryRef {
    /// The ref shape.
    pub shape: Vec<usize>,
    /// The ref dtype.
    pub dtype: DType,
    /// The ref memory space.
    pub memory_space: MemorySpace,
    /// The ref transforms.
    pub transforms: Vec<Arc<dyn Transform>>,
    /// TMEM layout columns (`None` outside TMEM).
    pub layout_cols: Option<usize>,
    /// Whether the TMEM ref is collective (`None` outside TMEM).
    pub collective: Option<bool>,
}

impl GPUMemoryRef {
    /// Source `__post_init__`: TMEM refs must carry a layout and a collective
    /// flag, and non-TMEM refs must not.
    pub fn new(
        shape: Vec<usize>,
        dtype: DType,
        memory_space: MemorySpace,
        transforms: Vec<Arc<dyn Transform>>,
        layout_cols: Option<usize>,
        collective: Option<bool>,
    ) -> Result<Self, CoreIrError> {
        let is_tmem = memory_space == MemorySpace::Tmem;
        if layout_cols.is_some() != is_tmem {
            return Err(assertion_error("(self.layout is not None) == is_tmem"));
        }
        if collective.is_some() != is_tmem {
            return Err(assertion_error("(self.collective is not None) == is_tmem"));
        }
        Ok(Self {
            shape,
            dtype,
            memory_space,
            transforms,
            layout_cols,
            collective,
        })
    }

    /// Source `get_ref_transforms`.
    pub fn get_ref_transforms(&self) -> Vec<Arc<dyn Transform>> {
        self.transforms.clone()
    }

    /// Source `get_ref_aval`: needs extended TMEM ref avals.
    pub fn get_ref_aval(&self) -> CoreIrError {
        CoreIrError::UnsupportedProvider {
            operation: "mosaic_gpu.GPUMemoryRef.get_ref_aval (ref avals)",
        }
    }
}

impl RefUnion {
    /// Source `AbstractRefUnion.layout`: TMEM-only default layout.
    pub fn layout(&self) -> Result<usize, CoreIrError> {
        if self.memory_space != MemorySpace::Tmem {
            return Err(value_error(
                "layout attribute is only defined for TMEM refs",
            ));
        }
        Err(CoreIrError::UnsupportedProvider {
            operation: "mosaic_gpu.RefUnion.layout (tmem_default_layout)",
        })
    }

    /// Source `AbstractRefUnion.collective`.
    pub fn collective(&self, leaf_collective: &[bool]) -> Result<bool, CoreIrError> {
        if self.memory_space != MemorySpace::Tmem {
            return Err(value_error(
                "collective attribute is only defined for TMEM refs",
            ));
        }
        let Some(&first) = leaf_collective.first() else {
            return Err(value_error("RefUnion requires at least one aliased ref"));
        };
        if leaf_collective.iter().any(|&flag| flag != first) {
            return Err(assertion_error(
                "assert all(ref.collective == first_ref.collective for ref in ref_leaves)",
            ));
        }
        Ok(first)
    }
}

/// One flattened aliased ref produced by [`flatten_ref_union`].
#[derive(Clone, Debug)]
pub struct FlattenedUnionRef {
    /// The leaf ref metadata.
    pub spec: GPURefSpec,
    /// The aliasing extract transform (offset and group index).
    pub extract: ExtractAliasedRef,
}

/// Source `flatten_ref_union` for the representable SMEM unions.
///
/// The source wraps each leaf in a `TransformedRef` over the union; this port
/// returns the per-leaf extract transforms, since the union's value handle is
/// not part of the metadata model.
pub fn flatten_ref_union(union: &RefUnion) -> Result<Vec<Vec<FlattenedUnionRef>>, CoreIrError> {
    match union.memory_space {
        MemorySpace::Smem => {
            let union_size = union
                .shape
                .first()
                .copied()
                .ok_or_else(|| value_error("SMEM RefUnion shape must contain its byte size"))?;
            let mut flattened = Vec::with_capacity(union.refs.len());
            let mut union_bytes = 0usize;
            for (group_idx, group) in union.refs.iter().enumerate() {
                let mut byte_offset = 0usize;
                let mut leaves = Vec::with_capacity(group.len());
                for reference in group {
                    let aligned = i64::try_from(byte_offset)
                        .map_err(|_| overflow_error("aligned reference offset exceeds i64"))?;
                    byte_offset = usize::try_from(align_to(aligned, SMEM_ALIGNMENT as i64)?)
                        .map_err(|_| overflow_error("aligned reference offset exceeds usize"))?;
                    leaves.push(FlattenedUnionRef {
                        spec: reference.clone(),
                        extract: ExtractAliasedRef::from_ref(
                            reference.dtype,
                            reference.shape.clone(),
                            byte_offset,
                            group_idx,
                        ),
                    });
                    byte_offset = byte_offset
                        .checked_add(leaf_bytes(reference.dtype, &reference.shape)?)
                        .ok_or_else(|| overflow_error("reference group size exceeds usize"))?;
                }
                union_bytes = union_bytes.max(byte_offset);
                flattened.push(leaves);
            }
            if union_bytes != union_size {
                return Err(assertion_error(format!(
                    "assert union_bytes == ref_union.shape[0], ({union_bytes}, {})",
                    union_size
                )));
            }
            Ok(flattened)
        }
        MemorySpace::Tmem => Err(CoreIrError::UnsupportedProvider {
            operation: "mosaic_gpu.flatten_ref_union TMEM (TMEM layout columns)",
        }),
        other => Err(not_implemented(format!(
            "Only SMEM and TMEM refs are supported. Got {}.",
            other.as_str()
        ))),
    }
}

/// Source `WGMMAAccumulatorRef`: a WGMMA accumulator reference description.
#[derive(Clone, Debug)]
pub struct WGMMAAccumulatorRef {
    /// The accumulator shape.
    pub shape: (usize, usize),
    /// The accumulator dtype.
    pub dtype: DType,
    /// The preinitialized value, when created via `init`.
    pub init: Option<crate::_src::core::CoreIrValue>,
}

impl WGMMAAccumulatorRef {
    /// The source's default accumulator dtype.
    pub const DEFAULT_DTYPE: DType = DType::Float32;

    /// Create an uninitialized accumulator reference.
    pub fn new(shape: (usize, usize), dtype: DType) -> Self {
        Self {
            shape,
            dtype,
            init: None,
        }
    }

    /// Source `init`: a preinitialized accumulator (run_state only).
    pub fn init(
        shape: (usize, usize),
        dtype: DType,
        value: crate::_src::core::CoreIrValue,
    ) -> Self {
        Self {
            shape,
            dtype,
            init: Some(value),
        }
    }

    /// Source `get_ref_aval`: preinitialized accumulators are rejected, and the
    /// accumulator ref aval needs the WGMMA abstract ref (a boundary).
    pub fn get_ref_aval(&self) -> CoreIrError {
        if self.init.is_some() {
            return value_error(
                "Preinitialized WGMMAAccumulatorRef only supported in pl.run_state.",
            );
        }
        CoreIrError::UnsupportedProvider {
            operation: "mosaic_gpu.WGMMAAccumulatorRef.get_ref_aval (WGMMA accumulator ref)",
        }
    }
}

/// Source `_extract_ref_and_transforms`: split a transformed ref into its
/// target and transforms; anything else yields the input with no transforms.
pub fn extract_ref_and_transforms(
    reference: Option<&TransformedRef>,
) -> (Option<TransformedRef>, Vec<Arc<dyn Transform>>) {
    match reference {
        Some(reference) => (Some(reference.clone()), reference.transforms().to_vec()),
        None => (None, Vec::new()),
    }
}
