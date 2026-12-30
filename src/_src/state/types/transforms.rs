use super::*;

/// Source `BitcastTransform`.
#[derive(Clone, Debug)]
pub struct BitcastTransform {
    pub dtype: DType,
}

impl Transform for BitcastTransform {
    /// Source `transform_type`; the source shape rewrite goes through
    /// `eval_bitcast_shape`/`lax.bitcast`, so the port reports the boundary.
    fn transform_type(&self, x: &AbstractValueRef) -> Result<AbstractValueRef, CoreIrError> {
        if let Some((inner, _)) = x.ref_parts() {
            let transformed = self.transform_type(&inner)?;
            return Ok(AbstractValueRef::new(inner_ref_with(x, transformed)?));
        }
        if let Some(comparison) = x.comparison() {
            explicit_sharding(&comparison)?;
            return Err(CoreIrError::UnsupportedProvider {
                operation: "eval_bitcast_shape",
            });
        }
        Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            format!(
                "Cannot bitcast {} to {}",
                x.source_repr().unwrap_or_default(),
                self.dtype
            ),
        )))
    }

    fn pretty_print(&self, _context: &JaxprPpContext) -> Doc {
        pp::text(format!("{{bitcast({})}}", self.dtype), None, None, None)
    }
}

fn inner_ref_with(
    x: &AbstractValueRef,
    inner: AbstractValueRef,
) -> Result<AbstractRef, CoreIrError> {
    let (_, memory_space) = x.ref_parts().ok_or_else(|| CoreIrError::NotImplemented {
        method: "inner_ref",
    })?;
    AbstractRef::new(inner, memory_space, x.ref_kind()).map_err(CoreIrError::Source)
}

/// Source `ReshapeTransform`.
#[derive(Clone, Debug)]
pub struct ReshapeTransform {
    pub shape: Vec<BigInt>,
}

impl ReshapeTransform {
    fn validate_shape(&self, input_shape: &[BigInt]) -> Result<(), SourceError> {
        if source_product(&self.shape) != source_product(input_shape) {
            return Err(source_value_error(format!(
                "cannot reshape ref of shape {} into shape {}",
                python_shape_tuple(input_shape),
                python_shape_tuple(&self.shape)
            )));
        }
        Ok(())
    }
}

impl Transform for ReshapeTransform {
    fn transform_type(&self, x: &AbstractValueRef) -> Result<AbstractValueRef, CoreIrError> {
        if let Some((inner, _)) = x.ref_parts() {
            let transformed = self.transform_type(&inner)?;
            return Ok(AbstractValueRef::new(inner_ref_with(x, transformed)?));
        }
        if let Some(comparison) = x.comparison() {
            self.validate_shape(&comparison.shape)
                .map_err(CoreIrError::Source)?;
            explicit_sharding(&comparison)?;
            let updated = ShapedArray::new_with(
                self.shape.clone(),
                comparison.dtype,
                comparison.weak_type,
                comparison.sharding,
                comparison.manual_axis_type,
                comparison.memory_space,
                comparison.layout,
            );
            return Ok(AbstractValueRef::new(updated));
        }
        Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            format!(
                "Cannot reshape {} to {}",
                x.source_repr().unwrap_or_default(),
                python_shape_tuple(&self.shape)
            ),
        )))
    }

    fn pretty_print(&self, _context: &JaxprPpContext) -> Doc {
        pp::text(
            format!("{{reshape({})}}", python_shape_list(&self.shape)),
            None,
            None,
            None,
        )
    }
}

/// Source `TransposeTransform`.
#[derive(Clone, Debug)]
pub struct TransposeTransform {
    pub permutation: Vec<usize>,
}

impl Transform for TransposeTransform {
    fn undo(&self, _x: &AbstractValueRef) -> Result<Box<dyn Transform>, CoreIrError> {
        Ok(Box::new(TransposeTransform {
            permutation: perm_inverse(&self.permutation),
        }))
    }

    fn transform_type(&self, x: &AbstractValueRef) -> Result<AbstractValueRef, CoreIrError> {
        if let Some((inner, _)) = x.ref_parts() {
            let transformed = self.transform_type(&inner)?;
            return Ok(AbstractValueRef::new(inner_ref_with(x, transformed)?));
        }
        if let Some(comparison) = x.comparison() {
            if self.permutation.len() != comparison.shape.len() {
                return Err(CoreIrError::Source(source_value_error(format!(
                    "Permutation {} does not match the rank of the type ({})",
                    python_shape_list(
                        &self
                            .permutation
                            .iter()
                            .map(|p| BigInt::from(*p))
                            .collect::<Vec<_>>()
                    ),
                    comparison.shape.len()
                ))));
            }
            explicit_sharding(&comparison)?;
            let new_shape: Vec<BigInt> = self
                .permutation
                .iter()
                .map(|position| comparison.shape[*position].clone())
                .collect();
            let updated = ShapedArray::new_with(
                new_shape,
                comparison.dtype,
                comparison.weak_type,
                comparison.sharding,
                comparison.manual_axis_type,
                comparison.memory_space,
                comparison.layout,
            );
            return Ok(AbstractValueRef::new(updated));
        }
        Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            format!(
                "Cannot transpose {} to {}",
                x.source_repr().unwrap_or_default(),
                python_shape_list(
                    &self
                        .permutation
                        .iter()
                        .map(|p| BigInt::from(*p))
                        .collect::<Vec<_>>()
                )
            ),
        )))
    }

    fn pretty_print(&self, _context: &JaxprPpContext) -> Doc {
        pp::text(
            format!(
                "{{transpose({})}}",
                python_shape_list(
                    &self
                        .permutation
                        .iter()
                        .map(|p| BigInt::from(*p))
                        .collect::<Vec<_>>()
                )
            ),
            None,
            None,
            None,
        )
    }
}

/// Source `MemorySpaceCastTransform`.
#[derive(Clone, Debug)]
pub struct MemorySpaceCastTransform {
    pub memory_space: MemorySpace,
}

impl Transform for MemorySpaceCastTransform {
    fn is_memory_space_cast(&self) -> bool {
        true
    }

    fn transform_type(&self, x: &AbstractValueRef) -> Result<AbstractValueRef, CoreIrError> {
        if let Some((inner, _)) = x.ref_parts() {
            let ref_aval = AbstractRef::new(inner, Some(self.memory_space), x.ref_kind())
                .map_err(CoreIrError::Source)?;
            return Ok(AbstractValueRef::new(ref_aval));
        }
        if x.comparison().is_some() {
            return Ok(x.clone());
        }
        Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            format!(
                "Cannot cast memory space of {} to {}",
                x.source_repr().unwrap_or_default(),
                self.memory_space
            ),
        )))
    }

    fn pretty_print(&self, _context: &JaxprPpContext) -> Doc {
        pp::text(
            format!("{{memory_space_cast({})}}", self.memory_space),
            None,
            None,
            None,
        )
    }
}

/// Source `SelectTransform`.
#[derive(Clone, Debug)]
pub struct SelectTransform {
    pub idx: CoreIrValue,
}

impl Transform for SelectTransform {
    fn transform_type(&self, _x: &AbstractValueRef) -> Result<AbstractValueRef, CoreIrError> {
        Err(CoreIrError::NotImplemented {
            method: "MultiRefTransform.transform_type",
        })
    }

    fn as_multi_ref(&self) -> Option<&dyn MultiRefTransform> {
        Some(self)
    }

    fn pretty_print(&self, _context: &JaxprPpContext) -> Doc {
        pp::text(
            format!("{{select({})}}", value_source_repr(&self.idx)),
            None,
            None,
            None,
        )
    }
}

impl MultiRefTransform for SelectTransform {
    fn transform_types(&self, xs: &[AbstractValueRef]) -> Result<AbstractValueRef, CoreIrError> {
        let mut types = Vec::with_capacity(xs.len());
        for x in xs {
            let aval = if x.ref_parts().is_some() {
                x.clone()
            } else if x.comparison().is_some() {
                return Err(CoreIrError::NotImplemented {
                    method: "SelectTransform.select",
                });
            } else {
                return Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::TypeError,
                    format!("Cannot select {}", x.source_repr().unwrap_or_default()),
                )));
            };
            types.push(aval);
        }
        let Some(first) = types.first() else {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "Cannot select from an empty sequence",
            )));
        };
        if types
            .iter()
            .skip(1)
            .any(|aval| !typematch_like(first, aval))
        {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "Cannot select from Refs of different types",
            )));
        }
        Ok(first.clone())
    }

    fn getattr(&self, name: &str, xs: &[AbstractValueRef]) -> Result<CoreIrValue, CoreIrError> {
        let _ = (name, xs);
        Err(CoreIrError::UnsupportedProvider {
            operation: "SelectTransform.getattr",
        })
    }
}

fn typematch_like(left: &AbstractValueRef, right: &AbstractValueRef) -> bool {
    crate::_src::core::typematch(left, right, false)
}

/// Helpers kept for callers that resolve a transform chain.
pub fn transform_type(
    transforms: &[&dyn Transform],
    ty: &AbstractValueRef,
) -> Result<AbstractValueRef, CoreIrError> {
    let mut current = ty.clone();
    for transform in transforms {
        current = transform_inner(*transform, &current)?;
    }
    Ok(current)
}

/// Source `RefIndexer`: the temporary object produced by `ref.at`.
pub struct RefIndexer {
    pub ref_or_view: TransformedRef,
}

/// The target of a transformed ref: one ref value or a sequence of them.
#[derive(Clone, Debug)]
pub enum RefTarget {
    Single(CoreIrValue),
    Multi(Vec<CoreIrValue>),
}

impl RefTarget {
    fn values(&self) -> Vec<CoreIrValue> {
        match self {
            Self::Single(value) => vec![Arc::clone(value)],
            Self::Multi(values) => values.clone(),
        }
    }

    fn repr(&self) -> String {
        match self {
            Self::Single(value) => value_source_repr(value),
            Self::Multi(values) => format!(
                "({})",
                values
                    .iter()
                    .map(value_source_repr)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        }
    }
}

/// Source `TransformedRef`.
#[derive(Clone)]
pub struct TransformedRef {
    target: RefTarget,
    transforms: Vec<Arc<dyn Transform>>,
}

impl fmt::Debug for TransformedRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.repr())
    }
}

impl TransformedRef {
    /// Source `__post_init__` validation.
    pub fn new(
        target: RefTarget,
        transforms: Vec<Arc<dyn Transform>>,
    ) -> Result<Self, SourceError> {
        let value = Self { target, transforms };
        if value.multiref() && value.transforms.len() != 1 {
            return Err(source_value_error(format!(
                "Multi-ref TransformedRef requires a single transform: {}",
                value.repr()
            )));
        }
        if value
            .transforms
            .iter()
            .any(|transform| transform.as_multi_ref().is_some())
            && (!value.multiref() || value.transforms.len() != 1)
        {
            return Err(source_value_error(format!(
                "Multi-ref TransformedRef requires a single multiref transform: {}",
                value.repr()
            )));
        }
        let num_casts = value
            .transforms
            .iter()
            .filter(|transform| transform.is_memory_space_cast())
            .count();
        if num_casts > 1 {
            return Err(source_value_error("Multiple memory_space_casts are not allowed."));
        }
        Ok(value)
    }

    pub fn target(&self) -> &RefTarget {
        &self.target
    }

    pub fn transforms(&self) -> &[Arc<dyn Transform>] {
        &self.transforms
    }

    /// Source `multiref`.
    pub fn multiref(&self) -> bool {
        matches!(self.target, RefTarget::Multi(_))
    }

    /// Source `is_dynamic_size`.
    pub fn is_dynamic_size(&self) -> bool {
        matches!(
            self.shape(),
            Ok(shape) if shape.iter().any(|dim| !dim.is_dim())
        )
    }

    /// Source `type`.
    pub fn aval(&self) -> Result<AbstractValueRef, CoreIrError> {
        match &self.target {
            RefTarget::Single(value) => {
                let mut aval = typeof_value(value).map_err(CoreIrError::Source)?;
                for transform in &self.transforms {
                    aval = transform.transform_type(&aval)?;
                }
                Ok(aval)
            }
            RefTarget::Multi(values) => {
                let mut avals = Vec::with_capacity(values.len());
                for value in values {
                    avals.push(typeof_value(value).map_err(CoreIrError::Source)?);
                }
                let Some(transform) = self.transforms.first() else {
                    return Err(CoreIrError::Source(source_value_error(
                        "Multi-ref TransformedRef requires a multiref transform",
                    )));
                };
                let Some(multi) = transform.as_multi_ref() else {
                    return Err(CoreIrError::Source(source_value_error(
                        "Multi-ref TransformedRef requires a multiref transform",
                    )));
                };
                multi.transform_types(&avals)
            }
        }
    }

    fn attribute_error(&self, name: &str) -> SourceError {
        SourceError::new(
            SourceErrorClass::AttributeError,
            format!("{} has no `{}`.", self.repr(), name),
        )
    }

    /// Source `shape`, with dynamic dimensions preserved.
    pub fn shape(&self) -> Result<Vec<DimValue>, SourceError> {
        let aval = self.aval().map_err(error_to_source)?;
        let shaped = match aval.ref_parts() {
            Some((inner, _)) => inner,
            None => aval,
        };
        if let Some(comparison) = shaped.comparison() {
            return Ok(comparison.shape.into_iter().map(DimValue::Static).collect());
        }
        if let Some(dims) = shaped.dynamic_shape() {
            return Ok(dims
                .into_iter()
                .map(|dim| {
                    if let Some(value) = (&*dim as &dyn Any).downcast_ref::<BigInt>() {
                        DimValue::Static(value.clone())
                    } else {
                        DimValue::Dynamic(dim)
                    }
                })
                .collect());
        }
        Err(self.attribute_error("shape"))
    }

    /// Static shape for callers that require concrete dimensions.
    pub fn shape_static(&self) -> Result<Vec<BigInt>, SourceError> {
        self.shape()?
            .into_iter()
            .map(|dim| match dim {
                DimValue::Static(value) => Ok(value),
                DimValue::Dynamic(_) => Err(SourceError::new(
                    SourceErrorClass::ValueError,
                    "Indexer shape is not static",
                )),
            })
            .collect()
    }

    /// Source `dtype`.
    pub fn dtype(&self) -> Result<DType, SourceError> {
        let aval = self.aval().map_err(error_to_source)?;
        let shaped = match aval.ref_parts() {
            Some((inner, _)) => inner,
            None => aval,
        };
        shaped
            .comparison()
            .map(|comparison| comparison.dtype)
            .ok_or_else(|| self.attribute_error("dtype"))
    }

    /// Source `memory_space`.
    pub fn memory_space(&self) -> Result<Option<MemorySpace>, SourceError> {
        let aval = self.aval().map_err(error_to_source)?;
        if let Some((_, space)) = aval.ref_parts() {
            return Ok(space);
        }
        aval.comparison()
            .map(|comparison| Some(comparison.memory_space))
            .ok_or_else(|| self.attribute_error("memory_space"))
    }

    /// Source `ndim`.
    pub fn ndim(&self) -> Result<usize, SourceError> {
        Ok(self.shape()?.len())
    }

    /// Source `size`; dynamic dimensions make the size unavailable.
    pub fn size(&self) -> Result<Option<BigInt>, SourceError> {
        self.shape()?
            .into_iter()
            .map(|dim| match dim {
                DimValue::Static(value) => Ok(Some(value)),
                DimValue::Dynamic(_) => Ok(None),
            })
            .try_fold(Some(BigInt::from(1)), |product, dim| {
                match (product, dim?) {
                    (None, _) | (_, None) => Ok(None),
                    (Some(product), Some(dim)) => Ok(Some(product * dim)),
                }
            })
    }

    /// Source `T`.
    pub fn transpose_default(&self) -> Result<Self, SourceError> {
        let ndim = self.ndim()?;
        self.transpose((0..ndim).rev().collect())
    }

    /// Source `at`.
    pub fn at(&self) -> RefIndexer {
        RefIndexer {
            ref_or_view: self.clone(),
        }
    }

    /// Source `bitcast`; the shape rewrite needs `eval_bitcast_shape`.
    pub fn bitcast(&self, _dtype: DType) -> Result<Self, SourceError> {
        if self.is_dynamic_size() {
            return Err(SourceError::new(
                SourceErrorClass::NotImplementedError,
                "Bitcast ref with dynamic size is not supported.",
            ));
        }
        Err(SourceError::new(
            SourceErrorClass::NotImplementedError,
            "ref bitcast needs eval_bitcast_shape",
        ))
    }

    /// Source `reshape`.
    pub fn reshape(&self, shape: &[BigInt]) -> Result<Self, SourceError> {
        if self.is_dynamic_size() {
            return Err(SourceError::new(
                SourceErrorClass::NotImplementedError,
                "Reshape ref with dynamic size is not supported.",
            ));
        }
        let input_shape = self.shape_static()?;
        let shape = canonicalize_reshape(&input_shape, shape)?;
        apply_transform(self, Arc::new(ReshapeTransform { shape }))
    }

    /// Source `transpose`.
    pub fn transpose(&self, permutation: Vec<usize>) -> Result<Self, SourceError> {
        apply_transform(self, Arc::new(TransposeTransform { permutation }))
    }

    /// Source `memory_space_cast`.
    pub fn memory_space_cast(&self, memory_space: MemorySpace) -> Result<Self, SourceError> {
        apply_transform(self, Arc::new(MemorySpaceCastTransform { memory_space }))
    }

    /// Source `get`; value access needs the ref primitives and traces.
    pub fn get(
        &self,
        _idx: Option<&[crate::_src::state::indexing::DimIndexerInput]>,
    ) -> Result<CoreIrValue, CoreIrError> {
        Err(CoreIrError::UnsupportedProvider {
            operation: "ref_get",
        })
    }

    /// Source `set`.
    pub fn set(
        &self,
        _idx: Option<&[crate::_src::state::indexing::DimIndexerInput]>,
        _value: CoreIrValue,
    ) -> Result<(), CoreIrError> {
        Err(CoreIrError::UnsupportedProvider {
            operation: "ref_set",
        })
    }

    /// Source `swap`.
    pub fn swap(
        &self,
        _idx: Option<&[crate::_src::state::indexing::DimIndexerInput]>,
        _value: CoreIrValue,
    ) -> Result<CoreIrValue, CoreIrError> {
        Err(CoreIrError::UnsupportedProvider {
            operation: "ref_swap",
        })
    }

    /// Source `repr`/`str` (dataclass style).
    pub fn repr(&self) -> String {
        format!(
            "TransformedRef(ref={}, transforms=({}))",
            self.target.repr(),
            self.transforms
                .iter()
                .map(|transform| format!("{transform:?}"))
                .collect::<Vec<_>>()
                .join(", ")
        )
    }
}

impl fmt::Display for TransformedRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.repr())
    }
}

fn error_to_source(error: CoreIrError) -> SourceError {
    match error {
        CoreIrError::Source(source) => source,
        other => SourceError::new(
            other.source_class().unwrap_or(SourceErrorClass::TypeError),
            other.to_string(),
        ),
    }
}

impl RefIndexer {
    /// Source `__getitem__`: apply an `NDIndexer` for `indices`.
    pub fn getitem(
        &self,
        indices: &[crate::_src::state::indexing::DimIndexerInput],
    ) -> Result<TransformedRef, SourceError> {
        let shape = self.ref_or_view.shape_static()?;
        let indexer = crate::_src::state::indexing::NDIndexer::from_indices_shape(indices, &shape)?;
        apply_transform(&self.ref_or_view, Arc::new(indexer))
    }
}

/// Source `apply_transform`.
pub fn apply_transform(
    ref_or_view: &TransformedRef,
    transform: Arc<dyn Transform>,
) -> Result<TransformedRef, SourceError> {
    if !ref_or_view.multiref() {
        let mut transforms = ref_or_view.transforms.clone();
        transforms.push(transform);
        return TransformedRef::new(ref_or_view.target.clone(), transforms);
    }
    let [single] = ref_or_view.transforms.as_slice() else {
        return Err(source_value_error(format!(
            "Multi-ref TransformedRef requires a single transform: {}",
            ref_or_view.repr()
        )));
    };
    // Single-ref views distribute over select.
    if single.as_multi_ref().is_none() {
        return Err(SourceError::new(
            SourceErrorClass::NotImplementedError,
            "apply_transform over multiref transforms",
        ));
    }
    let values = ref_or_view.target.values();
    let mut transformed = Vec::with_capacity(values.len());
    for value in values {
        let view = TransformedRef::new(RefTarget::Single(value), Vec::new())?;
        transformed.push(Arc::new(apply_transform(&view, Arc::clone(&transform))?));
    }
    let multi_target = RefTarget::Multi(
        transformed
            .iter()
            .map(|view| Arc::new((**view).clone()) as CoreIrValue)
            .collect(),
    );
    TransformedRef::new(multi_target, vec![single.clone()])
}

/// Source `disallow_transformed_ref_avals` registration.
pub fn register_transformed_ref_aval() {
    use std::sync::Once;
    static REGISTER: Once = Once::new();
    REGISTER.call_once(|| {
        crate::_src::core::register_pytype_aval_mapping::<TransformedRef>(
            "TransformedRef",
            Arc::new(|_value: &CoreIrValue| {
                Err(SourceError::new(
                    SourceErrorClass::RuntimeError,
                    "TransformedRefs cannot be abstractified.",
                ))
            }),
        );
    });
}

/// Source `Uninitialized`: sentinel for an uninitialized ref value.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Uninitialized;

/// Source `uninitialized`.
pub fn uninitialized() -> CoreIrValue {
    Arc::new(Uninitialized) as CoreIrValue
}

/// Source `TransformedRefAvalError`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TransformedRefAvalError {
    message: String,
}

impl TransformedRefAvalError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for TransformedRefAvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for TransformedRefAvalError {}

/// Source `_ref_type_aval_mappings`.
type RefAvalMapping =
    Arc<dyn Fn(&CoreIrValue) -> Result<(AbstractRef, CoreIrValue), SourceError> + Send + Sync>;

static REF_TYPE_AVAL_MAPPINGS: LazyLock<
    std::sync::Mutex<std::collections::HashMap<std::any::TypeId, RefAvalMapping>>,
> = LazyLock::new(|| std::sync::Mutex::new(std::collections::HashMap::new()));

/// Source `register_ref_type_aval_mapping`-style registry entry.
pub fn register_ref_type_aval_mapping<T: 'static>(mapping: RefAvalMapping) {
    REF_TYPE_AVAL_MAPPINGS
        .lock()
        .expect("ref type aval mapping lock poisoned")
        .insert(std::any::TypeId::of::<T>(), mapping);
}

/// Source `get_ref_aval_from_value`.
pub fn get_ref_aval_from_value(
    value: &CoreIrValue,
) -> Result<(AbstractRef, CoreIrValue), SourceError> {
    let type_id = (&**value as &dyn Any).type_id();
    let mapping = REF_TYPE_AVAL_MAPPINGS
        .lock()
        .expect("ref type aval mapping lock poisoned")
        .get(&type_id)
        .cloned();
    if let Some(mapping) = mapping {
        return mapping(value);
    }
    let aval = typeof_value(value)?;
    let ref_aval = AbstractRef::new(aval, None, None)?;
    Ok((ref_aval, Arc::clone(value)))
}

/// Source `AbstractLinVal`: a thin aval wrapper for linear values.
#[derive(Clone)]
pub struct AbstractLinVal {
    inner_aval: AbstractValueRef,
    memory_space: Option<MemorySpace>,
}

impl AbstractLinVal {
    pub fn new(inner_aval: AbstractValueRef, memory_space: Option<MemorySpace>) -> Self {
        Self {
            inner_aval,
            memory_space,
        }
    }

    pub fn inner_aval(&self) -> &AbstractValueRef {
        &self.inner_aval
    }

    pub fn memory_space(&self) -> Option<MemorySpace> {
        self.memory_space
    }

    /// Source `shape`: delegates to the inner aval.
    pub fn shape(&self) -> Result<Vec<BigInt>, SourceError> {
        self.inner_aval
            .comparison()
            .map(|comparison| comparison.shape)
            .ok_or_else(|| {
                SourceError::new(
                    SourceErrorClass::AttributeError,
                    format!("{} has no `shape`.", self.repr()),
                )
            })
    }

    /// Source `dtype`: delegates to the inner aval.
    pub fn dtype(&self) -> Result<DType, SourceError> {
        self.inner_aval
            .comparison()
            .map(|comparison| comparison.dtype)
            .ok_or_else(|| {
                SourceError::new(
                    SourceErrorClass::AttributeError,
                    format!("{} has no `dtype`.", self.repr()),
                )
            })
    }

    /// Source `ndim`.
    pub fn ndim(&self) -> Result<usize, SourceError> {
        Ok(self.shape()?.len())
    }

    /// Source dataclass `repr`.
    pub fn repr(&self) -> String {
        format!(
            "AbstractLinVal(inner_aval={}, memory_space={})",
            self.inner_aval
                .source_repr()
                .unwrap_or_else(|_| "<unavailable>".to_owned()),
            match self.memory_space {
                Some(space) => space.to_string(),
                None => "None".to_owned(),
            }
        )
    }
}

impl fmt::Debug for AbstractLinVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.repr())
    }
}

impl fmt::Display for AbstractLinVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.repr())
    }
}

impl PartialEq for AbstractLinVal {
    fn eq(&self, other: &Self) -> bool {
        self.memory_space == other.memory_space && self.inner_aval.ptr_eq(&other.inner_aval)
    }
}

impl Eq for AbstractLinVal {}

impl Hash for AbstractLinVal {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.inner_aval.allocation_id().hash(state);
        self.memory_space.hash(state);
    }
}

impl AbstractValue for AbstractLinVal {
    fn concrete_type_id(&self) -> Option<std::any::TypeId> {
        Some(std::any::TypeId::of::<AbstractLinVal>())
    }

    fn weak_type(&self) -> Option<bool> {
        self.inner_aval.weak_type()
    }

    fn str_short(
        &self,
        _short_dtypes: bool,
        _mesh_axis_types: bool,
    ) -> Result<String, SourceError> {
        Ok(self.repr())
    }

    fn source_repr(&self) -> Result<String, SourceError> {
        Ok(self.repr())
    }
}
