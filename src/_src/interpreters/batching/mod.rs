//! Vectorization (`vmap`) interpreter from `jax._src.interpreters.batching`.

use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::error::Error;
use std::fmt;
use std::sync::{Arc, LazyLock, RwLock};

use indexmap::IndexMap;

use crate::_src::ad_util::{self, SymbolicZero, Zero};
use crate::_src::core::{
    self, AbstractValueRef, CoreIrError, CoreIrValue, EvalOutput, Jaxpr, JaxprConstructionRuntime,
    JaxprEqn, JaxprEqnContext, JaxprError, JaxprEvalProvider, JaxprParams, JaxprTuple, Primitive,
    PrimitiveRef, SourceError, SourceErrorClass, TraceBase, TraceOwner, TraceRef, TraceTag,
};
use crate::_src::linear_util::{self, AuxOutThunk, WrappedCallable, WrappedFun, WrappedStore};
use crate::_src::source_info_util::{NameStack, SourceInfo};
use crate::_src::tree_util::{self, RustTreeAuxValue, RustTreeDef, RustTreeTuple};
use crate::_src::interpreters::partial_eval::{
    self, DynamicJaxprTrace, DynamicJaxprValue, DynamicPrimitiveEvalOutput, PartialEvalRuntime,
    PartialEvalValueProvider,
};

mod vmappable_registry;
pub use vmappable_registry::{
    FromEltContinuation, FromEltHandler, MakeIotaHandler, ToEltContinuation, ToEltHandler,
};

static FLATTEN_FUN_FOR_VMAP_ID: u8 = 0;

fn transform_id(tag: &'static u8) -> usize {
    std::ptr::from_ref(tag) as usize
}

/// Ensure the built-in batching rules are registered once.
pub fn ensure_batching_builtin_rules() {
    let _ = &*FANCY_PRIMITIVE_BATCHERS;
}

pub fn unpack_multi_values(val: &CoreIrValue) -> Result<Vec<CoreIrValue>, CoreIrError> {
    if let Some(tuple) = (&**val as &dyn Any).downcast_ref::<JaxprTuple>() {
        return Ok(tuple.items().to_vec());
    }
    Err(CoreIrError::Source(SourceError::new(
        SourceErrorClass::TypeError,
        "expected JaxprTuple for multiple_results primitive output",
    )))
}

fn pack_multi_values(multiple_results: bool, mut vals: Vec<CoreIrValue>) -> CoreIrValue {
    if multiple_results {
        Arc::new(JaxprTuple::new(vals))
    } else {
        vals.pop()
            .expect("single-result primitive must return 1 value")
    }
}

/// Marker indicating an unmapped value (`None` axis) in `batching`.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct NotMapped;

/// Batch dimension descriptor for a value inside `BatchTrace`.
#[derive(Clone)]
pub enum BatchDim {
    NotMapped,
    Axis(usize),
    Custom(CoreIrValue),
}

impl fmt::Debug for BatchDim {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotMapped => formatter.write_str("None"),
            Self::Axis(a) => write!(formatter, "{a}"),
            Self::Custom(v) => write!(
                formatter,
                "Custom(0x{:x})",
                Arc::as_ptr(v) as *const () as usize
            ),
        }
    }
}

impl PartialEq for BatchDim {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::NotMapped, Self::NotMapped) => true,
            (Self::Axis(a), Self::Axis(b)) => a == b,
            (Self::Custom(a), Self::Custom(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

impl BatchDim {
    pub fn as_axis(&self) -> Option<usize> {
        match self {
            Self::Axis(a) => Some(*a),
            Self::NotMapped | Self::Custom(_) => None,
        }
    }

    pub fn is_not_mapped(&self) -> bool {
        matches!(self, Self::NotMapped)
    }
}

/// Output-axis sentinel keeping unmapped values unmapped and moving mapped values to axis 0.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct ZeroIfMapped;

/// Output-axis sentinel summing along the batch dimension.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct Sum;

/// Output-axis sentinel inferring output batch axis from the traced output.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct Infer;

/// Source `out_axes` rendering used by the named-axis mismatch diagnostic.
///
/// Python formats the destination spec itself, so the reachable cases are
/// `None` and an integer axis; the marker objects keep their source class path
/// because object addresses are not stable.
fn out_axes_repr(dst: &OutAxisDest) -> String {
    match dst {
        OutAxisDest::NotMapped => "None".to_owned(),
        OutAxisDest::Axis(axis) => axis.to_string(),
        OutAxisDest::ZeroIfMapped => {
            "<jax._src.interpreters.batching.ZeroIfMapped object>".to_owned()
        }
        OutAxisDest::Sum => "<jax._src.interpreters.batching.Sum object>".to_owned(),
        OutAxisDest::Infer => "<jax._src.interpreters.batching.Infer object>".to_owned(),
    }
}

/// Destination batch-axis specification for `matchaxis` and `from_elt`.
#[derive(Clone, Debug, PartialEq)]
pub enum OutAxisDest {
    NotMapped,
    Axis(usize),
    ZeroIfMapped,
    Sum,
    Infer,
}

impl From<Option<usize>> for OutAxisDest {
    fn from(value: Option<usize>) -> Self {
        match value {
            None => Self::NotMapped,
            Some(a) => Self::Axis(a),
        }
    }
}

/// Error raised when a mapped output cannot be placed at a requested `out_axes` spec.
#[derive(Clone, Debug)]
pub struct SpecMatchError {
    pub leaf_idx: Option<usize>,
    pub src: BatchDim,
    pub dst: OutAxisDest,
}

impl SpecMatchError {
    pub fn new(leaf_idx: Option<usize>, src: BatchDim, dst: OutAxisDest) -> Self {
        Self { leaf_idx, src, dst }
    }
}

impl fmt::Display for SpecMatchError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "SpecMatchError(leaf_idx={:?}, src={:?}, dst={:?})",
            self.leaf_idx, self.src, self.dst
        )
    }
}

impl Error for SpecMatchError {}

/// Metadata describing the currently vectorizing `vmap` axis.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AxisData {
    pub name: Option<String>,
    pub size: usize,
    pub spmd_name: Option<Vec<String>>,
    pub explicit_mesh_axis: Option<Vec<String>>,
}

impl AxisData {
    pub fn new(
        name: Option<String>,
        size: usize,
        spmd_name: Option<Vec<String>>,
        explicit_mesh_axis: Option<Vec<String>>,
    ) -> Self {
        Self {
            name,
            size,
            spmd_name,
            explicit_mesh_axis,
        }
    }
}

/// Explicit host-tensor seam required by `BatchTrace`, axis alignment, and `batch_jaxpr`.
///
/// Convention for `multiple_results` primitives matches `AdProvider`: single result returns
/// one `CoreIrValue`, multiple results return `Arc<JaxprTuple>`.
pub trait BatchProvider: Send + Sync {
    fn typeof_val(&self, val: &CoreIrValue) -> Result<AbstractValueRef, CoreIrError>;
    fn aval_shape(&self, aval: &AbstractValueRef) -> Result<Vec<usize>, CoreIrError>;
    fn valid_jaxtype(&self, val: &CoreIrValue) -> bool;
    fn is_literalable(&self, val: &CoreIrValue) -> bool;

    /// Compare source batch-dimension values when Rust cannot use builtin
    /// `None`/integer equality.  Providers own Python-like equality and error
    /// propagation for custom values.
    fn batch_dim_equal(&self, _left: &BatchDim, _right: &BatchDim) -> Result<bool, CoreIrError> {
        Err(CoreIrError::UnsupportedProvider {
            operation: "batch dimension equality",
        })
    }

    /// Render one custom batch dimension without probing unrelated type data.
    fn batch_dim_repr(&self, _value: &CoreIrValue) -> Result<String, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::ProviderError,
            "batch dimension representation requires a provider",
        ))
    }

    fn shape(&self, val: &CoreIrValue) -> Result<Vec<usize>, CoreIrError> {
        self.aval_shape(&self.typeof_val(val)?)
    }

    fn mapped_aval(
        &self,
        size: usize,
        bdim: usize,
        aval: &AbstractValueRef,
    ) -> Result<AbstractValueRef, CoreIrError>;

    fn unmapped_aval(
        &self,
        size: usize,
        bdim: usize,
        aval: &AbstractValueRef,
        explicit_mesh_axis: Option<&[String]>,
    ) -> Result<AbstractValueRef, CoreIrError>;

    fn moveaxis(
        &self,
        parent: Option<&CoreIrValue>,
        x: CoreIrValue,
        src: usize,
        dst: usize,
    ) -> Result<CoreIrValue, CoreIrError>;

    fn broadcast(
        &self,
        parent: Option<&CoreIrValue>,
        x: CoreIrValue,
        size: usize,
        axis: usize,
        mesh_axis: Option<&[String]>,
    ) -> Result<CoreIrValue, CoreIrError>;

    fn sum_axis(
        &self,
        parent: Option<&CoreIrValue>,
        x: CoreIrValue,
        axis: usize,
    ) -> Result<CoreIrValue, CoreIrError>;

    fn expand_dims(
        &self,
        parent: Option<&CoreIrValue>,
        x: CoreIrValue,
        dims: &[usize],
    ) -> Result<CoreIrValue, CoreIrError>;

    fn eval_primitive(
        &self,
        prim: &PrimitiveRef,
        args: &[CoreIrValue],
        params: &JaxprParams,
    ) -> Result<CoreIrValue, CoreIrError>;

    /// Source `repr(x)` and `type(x)` for the invalid batched-output diagnostic.
    ///
    /// Only a host provider knows how to render a non-JAX value, so the default
    /// reports the missing seam instead of guessing from Rust's `Debug` output.
    fn invalid_output_repr(&self, _val: &CoreIrValue) -> Result<(String, String), SourceError> {
        Err(SourceError::new(
            SourceErrorClass::ProviderError,
            "batched output representation requires a provider",
        ))
    }

    fn custom_bind_with_parent(
        &self,
        _parent_trace: &CoreIrValue,
        _prim: &PrimitiveRef,
        _args: &[CoreIrValue],
        _params: &JaxprParams,
    ) -> Option<Result<CoreIrValue, CoreIrError>> {
        None
    }

    fn enable_checks(&self) -> bool {
        false
    }

    fn current_jaxpr_eqn_context(&self) -> Result<JaxprEqnContext, SourceError>;

    fn current_source_info(&self) -> SourceInfo {
        crate::_src::source_info_util::new_source_info()
    }

    fn current_name_stack(&self) -> NameStack {
        self.current_source_info().name_stack().clone()
    }
}

struct BatchPartialEvalBridge<'a>(&'a dyn BatchProvider);

impl PartialEvalValueProvider for BatchPartialEvalBridge<'_> {
    fn typeof_val(&self, val: &CoreIrValue) -> Result<AbstractValueRef, CoreIrError> {
        typeof_batch_core(self.0, val)
    }

    fn valid_jaxtype(&self, val: &CoreIrValue) -> bool {
        if (&**val as &dyn Any).downcast_ref::<BatchTracer>().is_some() {
            return true;
        }
        self.0.valid_jaxtype(val)
    }

    fn is_literalable(&self, val: &CoreIrValue) -> bool {
        self.0.is_literalable(val)
    }
}

impl JaxprConstructionRuntime for BatchPartialEvalBridge<'_> {
    fn enable_checks(&self) -> bool {
        self.0.enable_checks()
    }
}

impl PartialEvalRuntime for BatchPartialEvalBridge<'_> {
    fn current_jaxpr_eqn_context(&self) -> Result<JaxprEqnContext, SourceError> {
        self.0.current_jaxpr_eqn_context()
    }

    fn current_source_info(&self) -> SourceInfo {
        self.0.current_source_info()
    }

    fn current_name_stack(&self) -> NameStack {
        self.0.current_name_stack()
    }
}

pub fn typeof_batch_core(
    provider: &dyn BatchProvider,
    val: &CoreIrValue,
) -> Result<AbstractValueRef, CoreIrError> {
    if let Some(bt) = (&**val as &dyn Any).downcast_ref::<BatchTracer>() {
        return Ok(bt.aval.clone());
    }
    if let Some(dt) = (&**val as &dyn Any).downcast_ref::<partial_eval::DynamicJaxprTracer>() {
        return Ok(dt.aval());
    }
    if let Some(z) = (&**val as &dyn Any).downcast_ref::<Zero>() {
        return Ok(z.aval.clone());
    }
    if let Some(sz) = (&**val as &dyn Any).downcast_ref::<SymbolicZero>() {
        return Ok(sz.aval.clone());
    }
    provider.typeof_val(val)
}

pub fn shape_batch_core(
    provider: &dyn BatchProvider,
    val: &CoreIrValue,
) -> Result<Vec<usize>, CoreIrError> {
    let aval = typeof_batch_core(provider, val)?;
    provider.aval_shape(&aval)
}

/// Parent-trace dispatcher for `BatchTrace` rules (handles nested `BatchTrace`,
/// `DynamicJaxprTrace`, custom traces, or eager `eval_primitive`).
pub fn bind_batch_primitive_with_parent(
    parent_trace: Option<&CoreIrValue>,
    prim: &PrimitiveRef,
    args: &[CoreIrValue],
    params: &JaxprParams,
    provider: &dyn BatchProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let Some(parent) = parent_trace else {
        return provider.eval_primitive(prim, args, params);
    };
    if let Some(bt) = (&**parent as &dyn Any).downcast_ref::<TraceRef<BatchTrace>>() {
        let outs = batch_process_primitive(bt, prim, args, params, provider)?;
        return Ok(pack_multi_values(prim.multiple_results(), outs));
    }
    if let Some(dyn_trace) = (&**parent as &dyn Any).downcast_ref::<TraceRef<DynamicJaxprTrace>>() {
        let concrete = prim.as_primitive().ok_or_else(|| {
            CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "DynamicJaxprTrace requires concrete Primitive",
            ))
        })?;
        let inputs: Vec<DynamicJaxprValue> = args
            .iter()
            .cloned()
            .map(|x| {
                if let Some(t) =
                    (&*x as &dyn Any).downcast_ref::<partial_eval::DynamicJaxprTracer>()
                {
                    DynamicJaxprValue::Tracer(t.clone())
                } else {
                    DynamicJaxprValue::Known(x)
                }
            })
            .collect();
        let bridge = BatchPartialEvalBridge(provider);
        let out = partial_eval::dynamic_default_process_primitive(
            dyn_trace,
            &concrete,
            inputs,
            Arc::clone(params),
            None,
            &bridge,
            &bridge,
        )?;
        return match out {
            DynamicPrimitiveEvalOutput::Single(t) => Ok(Arc::new(t)),
            DynamicPrimitiveEvalOutput::Multiple(ts) => Ok(Arc::new(JaxprTuple::new(
                ts.into_iter().map(|t| Arc::new(t) as CoreIrValue).collect(),
            ))),
        };
    }
    if let Some(res) = provider.custom_bind_with_parent(parent, prim, args, params) {
        return res;
    }
    provider.eval_primitive(prim, args, params)
}

// ---------------------------------------------------------------------------
// Vmappable Typeclass Registry
// ---------------------------------------------------------------------------

/// Register a custom vmappable data type (`data_type`), matching `batching.register_vmappable`.
pub fn register_vmappable(
    data_type: TypeId,
    spec_type: TypeId,
    axis_size_type: TypeId,
    to_elt_handler: ToEltHandler,
    from_elt_handler: FromEltHandler,
    make_iota_handler: Option<MakeIotaHandler>,
) {
    vmappable_registry::register(
        data_type,
        spec_type,
        axis_size_type,
        to_elt_handler,
        from_elt_handler,
        make_iota_handler,
    );
}

/// Source `unregister_vmappable`: the source body is `pass`; registration is
/// intentionally permanent, so this is a documented no-op.
pub fn unregister_vmappable(data_type: TypeId) {
    vmappable_registry::unregister(data_type);
}

/// Source `make_iota`: use a registered axis-size handler, otherwise build the
/// source `lax.iota('int32', int(axis_size))`.
///
/// `lax` primitives are not ported, so an unmatched axis-size type reports the
/// missing provider instead of inventing an index array.
pub fn make_iota(
    axis_size: &CoreIrValue,
    provider: &dyn BatchProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let type_id = (&**axis_size as &dyn Any).type_id();
    let handler = vmappable_registry::make_iota_handler(type_id);
    if let Some(handler) = handler {
        return handler(provider, axis_size);
    }
    Err(CoreIrError::UnsupportedProvider {
        operation: "lax.iota",
    })
}

pub fn is_vmappable(x: &CoreIrValue) -> bool {
    vmappable_registry::is_vmappable(x)
}

/// Source `util.canonicalize_axis`, narrowed to a `usize` index.
pub fn canonicalize_axis_usize(axis: isize, ndim: usize) -> Result<usize, CoreIrError> {
    let canon = crate::_src::util::canonicalize_axis(&axis, &ndim).map_err(|error| {
        CoreIrError::Source(SourceError::new(
            error.source_class().unwrap_or(SourceErrorClass::ValueError),
            error.message().to_owned(),
        ))
    })?;
    usize::try_from(&canon).map_err(|_| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::OverflowError,
            "canonical axis does not fit in usize",
        ))
    })
}

pub fn to_elt(
    trace: &TraceRef<BatchTrace>,
    x: &CoreIrValue,
    spec: Option<isize>,
    provider: &dyn BatchProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let type_id = (&**x as &dyn Any).type_id();
    let handler = vmappable_registry::to_elt_handler(type_id);
    if let Some(h) = handler {
        let continuation: ToEltContinuation =
            Arc::new(|provider, trace, value, spec| to_elt(trace, value, spec, provider));
        // Handlers receive the raw map spec; only the plain-value path below
        // canonicalizes it against the value's rank.
        return h(&continuation, provider, trace, x, spec);
    }
    let Some(ax) = spec else {
        return Ok(Arc::clone(x));
    };
    let rank = shape_batch_core(provider, x)?.len();
    let canon = canonicalize_axis_usize(ax, rank)?;
    let tracer = BatchTracer::new(
        trace,
        Arc::clone(x),
        BatchDim::Axis(canon),
        Some(provider.current_source_info()),
        provider,
    )?;
    Ok(Arc::new(tracer))
}

pub fn from_elt(
    trace: &TraceRef<BatchTrace>,
    axis_size: usize,
    sum_match: bool,
    leaf_idx: usize,
    x: CoreIrValue,
    spec: &OutAxisDest,
    provider: &dyn BatchProvider,
) -> Result<(CoreIrValue, OutAxisDest), CoreIrError> {
    let type_id = (&*x as &dyn Any).type_id();
    let handler = vmappable_registry::from_elt_handler(type_id);
    if let Some(h) = handler {
        let continuation: FromEltContinuation = Arc::new(
            |provider, trace, axis_size, sum_match, leaf_idx, value, spec| {
                from_elt(trace, axis_size, sum_match, leaf_idx, value, spec, provider)
                    .map(|(value, _)| value)
            },
        );
        let out = h(
            &continuation,
            provider,
            trace,
            axis_size,
            sum_match,
            leaf_idx,
            x,
            spec,
        )?;
        return Ok((out, spec.clone()));
    }
    let owner = trace.owner();
    let (val, bdim) = owner.to_batch_info(&x);
    let bdim_inferred = match spec {
        OutAxisDest::Infer => match bdim {
            BatchDim::NotMapped => OutAxisDest::NotMapped,
            BatchDim::Axis(a) => OutAxisDest::Axis(a),
            BatchDim::Custom(_) => OutAxisDest::Infer,
        },
        other => other.clone(),
    };
    match matchaxis(
        owner.parent_trace.as_ref(),
        &owner.axis_data,
        &bdim,
        spec,
        val,
        sum_match,
        provider,
    ) {
        Ok(matched) => Ok((matched, bdim_inferred)),
        Err(CoreIrError::Source(source)) if source.class() == SourceErrorClass::SpecMatchError => {
            Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::SpecMatchError,
                SpecMatchError::new(Some(leaf_idx), bdim, spec.clone()).to_string(),
            )))
        }
        Err(err) => Err(err),
    }
}

fn flatten_fun_for_vmap_transform(
    prev: WrappedCallable,
    store: Option<WrappedStore>,
    static_args: &[RustTreeAuxValue],
    args_flat: &[CoreIrValue],
    _kwargs: &IndexMap<String, CoreIrValue>,
) -> Result<CoreIrValue, SourceError> {
    let in_tree = static_args
        .first()
        .and_then(|a| a.downcast_ref::<RustTreeDef>())
        .ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::ValueError,
                "missing in_tree in flatten_fun_for_vmap",
            )
        })?;
    let unflat = tree_util::tree_unflatten(in_tree, args_flat.to_vec())?;
    let pair = if let Some(t) = (&*unflat as &dyn Any).downcast_ref::<RustTreeTuple>() {
        t.0.clone()
    } else if let Some(t) = (&*unflat as &dyn Any).downcast_ref::<JaxprTuple>() {
        t.items().to_vec()
    } else {
        return Err(SourceError::new(
            SourceErrorClass::TypeError,
            "flatten_fun_for_vmap expected (args, kwargs) tuple",
        ));
    };
    if pair.len() != 2 {
        return Err(SourceError::new(
            SourceErrorClass::TypeError,
            "flatten_fun_for_vmap expected 2-element (args, kwargs) tuple",
        ));
    }
    let py_args = if let Some(t) = (&*pair[0] as &dyn Any).downcast_ref::<RustTreeTuple>() {
        t.0.clone()
    } else if let Some(t) = (&*pair[0] as &dyn Any).downcast_ref::<JaxprTuple>() {
        t.items().to_vec()
    } else {
        return Err(SourceError::new(
            SourceErrorClass::TypeError,
            "flatten_fun_for_vmap expected positional args tuple",
        ));
    };
    let py_kwargs = if let Some(d) = (&*pair[1] as &dyn Any).downcast_ref::<tree_util::RustTreeDict>()
    {
        d.0.iter()
            .map(|(k, v)| (k.clone(), Arc::clone(v)))
            .collect::<IndexMap<_, _>>()
    } else if let Some(d) = (&*pair[1] as &dyn Any).downcast_ref::<IndexMap<String, CoreIrValue>>()
    {
        d.clone()
    } else {
        return Err(SourceError::new(
            SourceErrorClass::TypeError,
            "flatten_fun_for_vmap expected kwargs dict",
        ));
    };
    let ans = prev(&py_args, &py_kwargs)?;
    let (leaves, out_tree) = tree_util::tree_flatten(&ans, Some(&is_vmappable))?;
    let store = store.ok_or_else(|| {
        SourceError::new(
            SourceErrorClass::RuntimeError,
            "missing auxiliary store in flatten_fun_for_vmap",
        )
    })?;
    store
        .store_val(Arc::new(out_tree))
        .map_err(|e| SourceError::new(SourceErrorClass::RuntimeError, e.to_string()))?;
    Ok(Arc::new(JaxprTuple::new(leaves)))
}

/// Flatten `WrappedFun` for `vmap`, treating registered vmappable types as RustTree leaves.
pub fn flatten_fun_for_vmap(fun: &WrappedFun, in_tree: RustTreeDef) -> (WrappedFun, AuxOutThunk) {
    linear_util::transformation_with_aux2(
        transform_id(&FLATTEN_FUN_FOR_VMAP_ID),
        "flatten_fun_for_vmap",
        Arc::new(flatten_fun_for_vmap_transform),
        fun,
        vec![RustTreeAuxValue::new(in_tree)],
        false,
        true,
    )
}

// ---------------------------------------------------------------------------
// BatchTracer & BatchTrace
// ---------------------------------------------------------------------------

/// Tracer carrying a batched value along with its `BatchDim` (`None` if unmapped).
#[derive(Clone)]
pub struct BatchTracer {
    trace: TraceRef<BatchTrace>,
    val: CoreIrValue,
    batch_dim: BatchDim,
    aval: AbstractValueRef,
    source_info: Option<SourceInfo>,
}

impl BatchTracer {
    pub fn new(
        trace: &TraceRef<BatchTrace>,
        val: CoreIrValue,
        batch_dim: BatchDim,
        source_info: Option<SourceInfo>,
        provider: &dyn BatchProvider,
    ) -> Result<Self, CoreIrError> {
        let raw_aval = typeof_batch_core(provider, &val)?;
        if provider.enable_checks()
            && let BatchDim::Axis(bd) = batch_dim
        {
            let rank = shape_batch_core(provider, &val)?.len();
            if bd >= rank {
                return Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::AssertionError,
                    format!("batch_dim {bd} out of bounds for rank {rank}"),
                )));
            }
        }
        let owner = trace.owner();
        let aval = match &batch_dim {
            BatchDim::NotMapped => raw_aval,
            BatchDim::Axis(bd) => provider.mapped_aval(owner.axis_data.size, *bd, &raw_aval)?,
            BatchDim::Custom(spec) => raw_aval.dec_rank(owner.axis_data.size, spec)?,
        };
        Ok(Self {
            trace: trace.clone(),
            val,
            batch_dim,
            aval,
            source_info,
        })
    }

    pub fn trace(&self) -> &TraceRef<BatchTrace> {
        &self.trace
    }

    pub fn val(&self) -> &CoreIrValue {
        &self.val
    }

    pub fn batch_dim(&self) -> &BatchDim {
        &self.batch_dim
    }

    pub fn aval(&self) -> &AbstractValueRef {
        &self.aval
    }

    pub fn full_lower(&self) -> CoreIrValue {
        if self.batch_dim.is_not_mapped() {
            Arc::clone(&self.val)
        } else {
            Arc::new(self.clone())
        }
    }

    pub fn short_repr(&self, provider: &dyn BatchProvider) -> Result<String, CoreIrError> {
        let a_str = self
            .aval
            .str_short(false, false)
            .map_err(CoreIrError::Source)?;
        let v_str = typeof_batch_core(provider, &self.val)?
            .str_short(false, false)
            .map_err(CoreIrError::Source)?;
        Ok(format!("VmapTracer(aval={a_str}, batched={v_str})"))
    }

    pub fn origin_msg(&self) -> String {
        let Some(ref si) = self.source_info else {
            return String::new();
        };
        // Source `source_info_util.summarize` needs the traceback provider this
        // port does not have yet; the name stack stands in for it.
        format!(
            "\nThis VmapTracer with object id {} was created on line:\n  {}",
            std::ptr::from_ref(self) as usize,
            si.name_stack()
        )
    }
}

/// Trace executing `vmap` batching over an `AxisData`.
pub struct BatchTrace {
    base: TraceBase<Self>,
    tag: TraceTag,
    parent_trace: Option<CoreIrValue>,
    axis_data: AxisData,
}

impl TraceOwner for BatchTrace {
    fn trace_base(&self) -> &TraceBase<Self> {
        &self.base
    }

    fn source_name(&self) -> &str {
        "BatchTrace"
    }

    fn source_type_repr(&self) -> String {
        "<class 'jax._src.interpreters.batching.BatchTrace'>".to_owned()
    }
}

impl BatchTrace {
    pub fn new(
        parent_trace: Option<CoreIrValue>,
        tag: TraceTag,
        axis_data: AxisData,
    ) -> TraceRef<Self> {
        TraceRef::new_cyclic(|weak| {
            let base = TraceBase::new(weak);
            base.set_requires_low(false);
            Self {
                base,
                tag,
                parent_trace,
                axis_data,
            }
        })
    }

    pub fn tag(&self) -> &TraceTag {
        &self.tag
    }

    pub fn parent_trace(&self) -> Option<&CoreIrValue> {
        self.parent_trace.as_ref()
    }

    pub fn axis_data(&self) -> &AxisData {
        &self.axis_data
    }

    pub fn to_batch_info(&self, val: &CoreIrValue) -> (CoreIrValue, BatchDim) {
        if let Some(bt) = (&**val as &dyn Any).downcast_ref::<BatchTracer>()
            && bt.trace.owner().tag.same_identity(&self.tag)
        {
            return (Arc::clone(&bt.val), bt.batch_dim.clone());
        }
        (Arc::clone(val), BatchDim::NotMapped)
    }

    /// Source `BatchTrace.stage_value`: values from this trace pass through,
    /// everything else is staged by the parent trace.
    pub fn stage_value(
        &self,
        val: CoreIrValue,
        provider: &dyn BatchProvider,
    ) -> Result<CoreIrValue, CoreIrError> {
        if let Some(bt) = (&*val as &dyn Any).downcast_ref::<BatchTracer>()
            && bt.trace.owner().tag.same_identity(&self.tag)
        {
            return Ok(val);
        }
        let Some(parent) = self.parent_trace.as_ref() else {
            return Ok(val);
        };
        if let Some(parent_batch) = (&**parent as &dyn Any).downcast_ref::<TraceRef<BatchTrace>>() {
            return parent_batch.owner().stage_value(val, provider);
        }
        if let Some(dyn_trace) =
            (&**parent as &dyn Any).downcast_ref::<TraceRef<DynamicJaxprTrace>>()
        {
            let bridge = BatchPartialEvalBridge(provider);
            let tracer = partial_eval::dynamic_to_jaxpr_tracer(
                dyn_trace,
                DynamicJaxprValue::Known(val),
                provider.current_source_info(),
                &bridge,
            )?;
            return Ok(Arc::new(tracer));
        }
        Ok(val)
    }
}

// ---------------------------------------------------------------------------
// Primitive Batcher Registries & Helpers
// ---------------------------------------------------------------------------

pub type FancyBatcherRule = Arc<
    dyn Fn(
            Option<&CoreIrValue>,
            &AxisData,
            &[CoreIrValue],
            &[BatchDim],
            &JaxprParams,
            &dyn BatchProvider,
        ) -> Result<(CoreIrValue, Vec<BatchDim>), CoreIrError>
        + Send
        + Sync,
>;

pub type PrimitiveBatcherRule = Arc<
    dyn Fn(
            Option<&CoreIrValue>,
            &[CoreIrValue],
            &[BatchDim],
            &JaxprParams,
            &dyn BatchProvider,
        ) -> Result<(CoreIrValue, Vec<BatchDim>), CoreIrError>
        + Send
        + Sync,
>;

static FANCY_PRIMITIVE_BATCHERS: LazyLock<RwLock<HashMap<usize, FancyBatcherRule>>> =
    LazyLock::new(|| RwLock::new(initial_fancy_batchers()));

pub fn register_fancy_batcher(prim: &Primitive, rule: FancyBatcherRule) {
    let old = {
        let mut map = FANCY_PRIMITIVE_BATCHERS
            .write()
            .expect("fancy_primitive_batchers lock poisoned");
        map.insert(prim.allocation_id(), rule)
    };
    drop(old);
}

fn initial_fancy_batchers() -> HashMap<usize, FancyBatcherRule> {
    let mut map = HashMap::new();
    let add_primitive = ad_util::add_jaxvals_p();
    map.insert(
        add_primitive.allocation_id(),
        Arc::new(add_batched) as FancyBatcherRule,
    );
    if let Some(ref_primitive) = core::ref_p().as_primitive() {
        map.insert(
            ref_primitive.allocation_id(),
            vectorized_batcher_rule(&ref_primitive),
        );
    }
    map
}

pub fn register_primitive_batcher(prim: &Primitive, rule: PrimitiveBatcherRule) {
    let prim_clone = prim.clone();
    register_fancy_batcher(
        prim,
        Arc::new(move |parent, _axis_data, vals, dims, params, provider| {
            if dims.iter().all(BatchDim::is_not_mapped) {
                let out = bind_batch_primitive_with_parent(
                    parent,
                    &PrimitiveRef::from(&prim_clone),
                    vals,
                    params,
                    provider,
                )?;
                let n = if prim_clone.multiple_results() {
                    unpack_multi_values(&out)?.len()
                } else {
                    1
                };
                return Ok((out, vec![BatchDim::NotMapped; n]));
            }
            rule(parent, vals, dims, params, provider)
        }),
    );
}

pub fn get_fancy_batcher(prim: &PrimitiveRef) -> Option<FancyBatcherRule> {
    FANCY_PRIMITIVE_BATCHERS
        .read()
        .expect("fancy_primitive_batchers lock poisoned")
        .get(&prim.allocation_id())
        .cloned()
}

pub fn batch_process_primitive(
    trace: &TraceRef<BatchTrace>,
    prim: &PrimitiveRef,
    tracers: &[CoreIrValue],
    params: &JaxprParams,
    provider: &dyn BatchProvider,
) -> Result<Vec<CoreIrValue>, CoreIrError> {
    ensure_batching_builtin_rules();
    let owner = trace.owner();
    let mut vals_in = Vec::with_capacity(tracers.len());
    let mut dims_in = Vec::with_capacity(tracers.len());
    for t in tracers {
        let (v, d) = owner.to_batch_info(t);
        vals_in.push(v);
        dims_in.push(d);
    }
    let unmapped_args = dims_in.iter().all(BatchDim::is_not_mapped);

    if let Some(rule) = get_fancy_batcher(prim) {
        let (val_out, dim_out) = rule(
            owner.parent_trace.as_ref(),
            &owner.axis_data,
            &vals_in,
            &dims_in,
            params,
            provider,
        )?;
        let src = provider.current_source_info();
        if prim.multiple_results() {
            let outs = unpack_multi_values(&val_out)?;
            let mut result = Vec::with_capacity(outs.len());
            for (v, d) in outs.into_iter().zip(dim_out) {
                if d.is_not_mapped() {
                    result.push(v);
                } else {
                    result.push(Arc::new(BatchTracer::new(
                        trace,
                        v,
                        d,
                        Some(src.clone()),
                        provider,
                    )?));
                }
            }
            return Ok(result);
        }
        let d = dim_out.into_iter().next().unwrap_or(BatchDim::NotMapped);
        return if d.is_not_mapped() {
            Ok(vec![val_out])
        } else {
            Ok(vec![Arc::new(BatchTracer::new(
                trace,
                val_out,
                d,
                Some(src),
                provider,
            )?)])
        };
    }

    if unmapped_args {
        let out = bind_batch_primitive_with_parent(
            owner.parent_trace.as_ref(),
            prim,
            &vals_in,
            params,
            provider,
        )?;
        return if prim.multiple_results() {
            unpack_multi_values(&out)
        } else {
            Ok(vec![out])
        };
    }

    let name = prim.name().unwrap_or_else(|_| "<primitive>".to_owned());
    Err(CoreIrError::Source(SourceError::new(
        SourceErrorClass::NotImplementedError,
        format!("Batching rule for '{name}' not implemented"),
    )))
}


mod rules;

use self::rules::vectorized_batcher_rule;
pub use self::rules::*;
