//! Vectorization (`vmap`) interpreter from `jax._src.interpreters.batching`.

use std::any::{Any, TypeId};
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fmt;
use std::sync::{Arc, LazyLock, RwLock};

use indexmap::IndexMap;

use super::super::ad_util::{self, SymbolicZero, Zero};
use super::super::core::{
    self, AbstractValueRef, CoreIrError, CoreIrValue, EvalOutput, Jaxpr, JaxprConstructionRuntime,
    JaxprEqn, JaxprEqnContext, JaxprError, JaxprEvalProvider, JaxprParams, JaxprTuple, Primitive,
    PrimitiveRef, SourceError, SourceErrorClass, TraceBase, TraceOwner, TraceRef, TraceTag,
};
use super::super::linear_util::{self, AuxOutThunk, WrappedCallable, WrappedFun, WrappedStore};
use super::super::source_info_util::{NameStack, SourceInfo};
use super::super::tree_util::{self, PyTreeAuxValue, PyTreeDef, PyTreeTuple};
use super::partial_eval::{
    self, DynamicJaxprTrace, DynamicJaxprValue, DynamicPrimitiveEvalOutput, PartialEvalRuntime,
    PartialEvalValueProvider,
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

pub type ToEltContinuation = Arc<
    dyn Fn(
            &dyn BatchProvider,
            &TraceRef<BatchTrace>,
            &CoreIrValue,
            Option<isize>,
        ) -> Result<CoreIrValue, CoreIrError>
        + Send
        + Sync,
>;

pub type ToEltHandler = Arc<
    dyn Fn(
            &ToEltContinuation,
            &dyn BatchProvider,
            &TraceRef<BatchTrace>,
            &CoreIrValue,
            Option<isize>,
        ) -> Result<CoreIrValue, CoreIrError>
        + Send
        + Sync,
>;

pub type FromEltContinuation = Arc<
    dyn Fn(
            &dyn BatchProvider,
            &TraceRef<BatchTrace>,
            usize,
            bool,
            usize,
            CoreIrValue,
            &OutAxisDest,
        ) -> Result<CoreIrValue, CoreIrError>
        + Send
        + Sync,
>;

pub type FromEltHandler = Arc<
    dyn Fn(
            &FromEltContinuation,
            &dyn BatchProvider,
            &TraceRef<BatchTrace>,
            usize,
            bool,
            usize,
            CoreIrValue,
            &OutAxisDest,
        ) -> Result<CoreIrValue, CoreIrError>
        + Send
        + Sync,
>;

/// Source `MakeIotaHandler`: receives the axis-size value, not a converted
/// integer, so custom axis-size types keep their identity.
pub type MakeIotaHandler =
    Arc<dyn Fn(&dyn BatchProvider, &CoreIrValue) -> Result<CoreIrValue, CoreIrError> + Send + Sync>;

struct VmappableEntry {
    // Keep the source tuple `(spec_type, axis_size_type)` alongside the
    // handlers.  Rust's TypeId registry has no dynamic class lookup, but the
    // identities still matter to callers that inspect or extend the entry.
    _spec_type: TypeId,
    _axis_size_type: TypeId,
}

static VMAPPABLES: LazyLock<RwLock<HashMap<TypeId, VmappableEntry>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));
static SPEC_TYPES: LazyLock<RwLock<HashSet<TypeId>>> = LazyLock::new(|| {
    let mut set = HashSet::new();
    // Source initialization adds the built-in `Sum` and `Infer` marker
    // classes before any vmappable registration occurs.
    set.insert(TypeId::of::<Sum>());
    set.insert(TypeId::of::<Infer>());
    RwLock::new(set)
});
static TO_ELT_HANDLERS: LazyLock<RwLock<HashMap<TypeId, ToEltHandler>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));
static FROM_ELT_HANDLERS: LazyLock<RwLock<HashMap<TypeId, FromEltHandler>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));
static MAKE_IOTA_HANDLERS: LazyLock<RwLock<HashMap<TypeId, MakeIotaHandler>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

/// Register a custom vmappable data type (`data_type`), matching `batching.register_vmappable`.
pub fn register_vmappable(
    data_type: TypeId,
    spec_type: TypeId,
    axis_size_type: TypeId,
    to_elt_handler: ToEltHandler,
    from_elt_handler: FromEltHandler,
    make_iota_handler: Option<MakeIotaHandler>,
) {
    {
        let mut map = VMAPPABLES.write().expect("vmappables lock poisoned");
        map.insert(
            data_type,
            VmappableEntry {
                _spec_type: spec_type,
                _axis_size_type: axis_size_type,
            },
        );
    }
    {
        let mut set = SPEC_TYPES.write().expect("spec_types lock poisoned");
        set.insert(spec_type);
    }
    let old_to_elt = {
        let mut map = TO_ELT_HANDLERS
            .write()
            .expect("to_elt_handlers lock poisoned");
        map.insert(data_type, to_elt_handler)
    };
    drop(old_to_elt);
    let old_from_elt = {
        let mut map = FROM_ELT_HANDLERS
            .write()
            .expect("from_elt_handlers lock poisoned");
        map.insert(data_type, from_elt_handler)
    };
    drop(old_from_elt);
    if let Some(iota) = make_iota_handler {
        let old_iota = {
            let mut map = MAKE_IOTA_HANDLERS
                .write()
                .expect("make_iota_handlers lock poisoned");
            map.insert(axis_size_type, iota)
        };
        drop(old_iota);
    }
}

/// Source `unregister_vmappable`: the source body is `pass`; registration is
/// intentionally permanent, so this is a documented no-op.
pub fn unregister_vmappable(_data_type: TypeId) {}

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
    let handler = MAKE_IOTA_HANDLERS
        .read()
        .expect("make_iota_handlers lock poisoned")
        .get(&type_id)
        .map(Arc::clone);
    if let Some(handler) = handler {
        return handler(provider, axis_size);
    }
    Err(CoreIrError::UnsupportedProvider {
        operation: "lax.iota",
    })
}

pub fn is_vmappable(x: &CoreIrValue) -> bool {
    let type_id = (&**x as &dyn Any).type_id();
    VMAPPABLES
        .read()
        .expect("vmappables lock poisoned")
        .contains_key(&type_id)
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
    let handler = TO_ELT_HANDLERS
        .read()
        .expect("to_elt_handlers lock poisoned")
        .get(&type_id)
        .map(Arc::clone);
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
    let handler = FROM_ELT_HANDLERS
        .read()
        .expect("from_elt_handlers lock poisoned")
        .get(&type_id)
        .map(Arc::clone);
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
    static_args: &[PyTreeAuxValue],
    args_flat: &[CoreIrValue],
    _kwargs: &IndexMap<String, CoreIrValue>,
) -> Result<CoreIrValue, SourceError> {
    let in_tree = static_args
        .first()
        .and_then(|a| a.downcast_ref::<PyTreeDef>())
        .ok_or_else(|| {
            SourceError::new(
                SourceErrorClass::ValueError,
                "missing in_tree in flatten_fun_for_vmap",
            )
        })?;
    let unflat = tree_util::tree_unflatten(in_tree, args_flat.to_vec())?;
    let pair = if let Some(t) = (&*unflat as &dyn Any).downcast_ref::<PyTreeTuple>() {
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
    let py_args = if let Some(t) = (&*pair[0] as &dyn Any).downcast_ref::<PyTreeTuple>() {
        t.0.clone()
    } else if let Some(t) = (&*pair[0] as &dyn Any).downcast_ref::<JaxprTuple>() {
        t.items().to_vec()
    } else {
        return Err(SourceError::new(
            SourceErrorClass::TypeError,
            "flatten_fun_for_vmap expected positional args tuple",
        ));
    };
    let py_kwargs = if let Some(d) = (&*pair[1] as &dyn Any).downcast_ref::<tree_util::PyTreeDict>()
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

/// Flatten `WrappedFun` for `vmap`, treating registered vmappable types as PyTree leaves.
pub fn flatten_fun_for_vmap(fun: &WrappedFun, in_tree: PyTreeDef) -> (WrappedFun, AuxOutThunk) {
    linear_util::transformation_with_aux2(
        transform_id(&FLATTEN_FUN_FOR_VMAP_ID),
        "flatten_fun_for_vmap",
        Arc::new(flatten_fun_for_vmap_transform),
        fun,
        vec![PyTreeAuxValue::new(in_tree)],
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

pub fn defvectorized(prim: &Primitive) {
    register_fancy_batcher(prim, vectorized_batcher_rule(prim));
}

fn vectorized_batcher_rule(prim: &Primitive) -> FancyBatcherRule {
    let prim_clone = prim.clone();
    Arc::new(
        move |parent, _axis_data, batched_args, batch_dims, params, provider| {
            vectorized_batcher(
                &prim_clone,
                parent,
                batched_args,
                batch_dims,
                params,
                provider,
            )
        },
    )
}

struct BatchDimsErrorArguments {
    dims: Arc<[BatchDim]>,
}

fn batch_dims_repr(
    batch_dims: &[BatchDim],
    provider: &dyn BatchProvider,
) -> Result<String, SourceError> {
    let mut repr = String::from("(");
    for (index, dim) in batch_dims.iter().enumerate() {
        if index > 0 {
            repr.push_str(", ");
        }
        match dim {
            BatchDim::NotMapped => repr.push_str("None"),
            BatchDim::Axis(axis) => repr.push_str(&axis.to_string()),
            BatchDim::Custom(value) => repr.push_str(&provider.batch_dim_repr(value)?),
        }
    }
    if batch_dims.len() == 1 {
        repr.push(',');
    }
    repr.push(')');
    Ok(repr)
}

fn batch_dims_builtin_repr(batch_dims: &[BatchDim]) -> String {
    let mut repr = String::from("(");
    for (index, dim) in batch_dims.iter().enumerate() {
        if index > 0 {
            repr.push_str(", ");
        }
        match dim {
            BatchDim::NotMapped => repr.push_str("None"),
            BatchDim::Axis(axis) => repr.push_str(&axis.to_string()),
            BatchDim::Custom(_) => unreachable!("custom dimensions need provider repr"),
        }
    }
    if batch_dims.len() == 1 {
        repr.push(',');
    }
    repr.push(')');
    repr
}

/// Render a vectorized batcher error through the provider's fallible source
/// representation seam.  `Display` keeps deferred errors non-fallible and
/// therefore returns the stored marker until this function is requested.
pub fn try_vectorized_batcher_error_message(
    error: &CoreIrError,
    provider: &dyn BatchProvider,
) -> Result<String, SourceError> {
    let CoreIrError::Source(source) = error else {
        return Ok(error.to_string());
    };
    source.try_message_with::<BatchDimsErrorArguments, _>(|arguments| {
        batch_dims_repr(&arguments.dims, provider)
    })
}

pub fn vectorized_batcher(
    prim: &Primitive,
    parent: Option<&CoreIrValue>,
    batched_args: &[CoreIrValue],
    batch_dims: &[BatchDim],
    params: &JaxprParams,
    provider: &dyn BatchProvider,
) -> Result<(CoreIrValue, Vec<BatchDim>), CoreIrError> {
    let prim_ref = PrimitiveRef::from(prim);
    if batch_dims.iter().all(BatchDim::is_not_mapped) {
        let o =
            bind_batch_primitive_with_parent(parent, &prim_ref, batched_args, params, provider)?;
        let n = if prim.multiple_results() {
            unpack_multi_values(&o)?.len()
        } else {
            1
        };
        return Ok((o, vec![BatchDim::NotMapped; n]));
    }
    let first = &batch_dims[0];
    let equal = batch_dims.iter().skip(1).try_fold(true, |equal, dim| {
        if !equal {
            return Ok(false);
        }
        match (first, dim) {
            (BatchDim::NotMapped, BatchDim::NotMapped) => Ok(true),
            (BatchDim::Axis(left), BatchDim::Axis(right)) => Ok(left == right),
            (BatchDim::NotMapped, BatchDim::Axis(_)) | (BatchDim::Axis(_), BatchDim::NotMapped) => {
                Ok(false)
            }
            _ => provider.batch_dim_equal(first, dim),
        }
    })?;
    if !equal {
        let source = if batch_dims
            .iter()
            .any(|dim| matches!(dim, BatchDim::Custom(_)))
        {
            SourceError::with_arguments(
                SourceErrorClass::AssertionError,
                "<deferred vectorized batch_dims>",
                BatchDimsErrorArguments {
                    dims: Arc::from(batch_dims.to_vec()),
                },
            )
        } else {
            SourceError::new(
                SourceErrorClass::AssertionError,
                batch_dims_builtin_repr(batch_dims),
            )
        };
        return Err(CoreIrError::Source(source));
    }
    let o = bind_batch_primitive_with_parent(parent, &prim_ref, batched_args, params, provider)?;
    let n = if prim.multiple_results() {
        unpack_multi_values(&o)?.len()
    } else {
        1
    };
    Ok((o, vec![first.clone(); n]))
}

pub fn defbroadcasting(prim: &Primitive) {
    let prim_clone = prim.clone();
    register_fancy_batcher(
        prim,
        Arc::new(move |parent, _axis_data, args, dims, params, provider| {
            broadcast_batcher(&prim_clone, parent, args, dims, params, provider)
        }),
    );
}

pub fn broadcast_batcher(
    prim: &Primitive,
    parent: Option<&CoreIrValue>,
    args: &[CoreIrValue],
    dims: &[BatchDim],
    params: &JaxprParams,
    provider: &dyn BatchProvider,
) -> Result<(CoreIrValue, Vec<BatchDim>), CoreIrError> {
    let prim_ref = PrimitiveRef::from(prim);
    if args.len() <= 1 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            "broadcast_batcher requires at least 2 arguments",
        )));
    }
    if dims.iter().all(BatchDim::is_not_mapped) {
        let o = bind_batch_primitive_with_parent(parent, &prim_ref, args, params, provider)?;
        let n = if prim.multiple_results() {
            unpack_multi_values(&o)?.len()
        } else {
            1
        };
        return Ok((o, vec![BatchDim::NotMapped; n]));
    }
    let mut ref_shape: Option<Vec<usize>> = None;
    let mut ref_dim: Option<usize> = None;
    for (x, d) in args.iter().zip(dims.iter()) {
        if let Some(ax) = d.as_axis() {
            ref_shape = Some(shape_batch_core(provider, x)?);
            ref_dim = Some(ax);
            break;
        }
    }
    let target_shape = ref_shape.ok_or_else(|| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            "missing integer batch axis in broadcast_batcher",
        ))
    })?;
    let target_dim = ref_dim.expect("ref_dim set");

    let mut all_agree = true;
    for (x, d) in args.iter().zip(dims.iter()) {
        let sh = shape_batch_core(provider, x)?;
        if !sh.is_empty() && (sh != target_shape || d.as_axis() != Some(target_dim)) {
            all_agree = false;
            break;
        }
    }
    if all_agree {
        let out = bind_batch_primitive_with_parent(parent, &prim_ref, args, params, provider)?;
        let n = if prim.multiple_results() {
            unpack_multi_values(&out)?.len()
        } else {
            1
        };
        return Ok((out, vec![BatchDim::Axis(target_dim); n]));
    }

    let mut front_args = Vec::with_capacity(args.len());
    let mut max_ndim = 0usize;
    for (x, d) in args.iter().zip(dims.iter()) {
        let sh = shape_batch_core(provider, x)?;
        let adjusted = if !sh.is_empty() {
            bdim_at_front(parent, Arc::clone(x), d, 1, None, provider)?
        } else {
            Arc::clone(x)
        };
        max_ndim = max_ndim.max(shape_batch_core(provider, &adjusted)?.len());
        front_args.push(adjusted);
    }

    let mut final_args = Vec::with_capacity(front_args.len());
    for (x, d) in front_args.into_iter().zip(dims.iter()) {
        let nd = shape_batch_core(provider, &x)?.len();
        if d.is_not_mapped() || nd == max_ndim {
            final_args.push(x);
        } else {
            let expand: Vec<usize> = (nd..max_ndim).collect();
            final_args.push(provider.expand_dims(parent, x, &expand)?);
        }
    }
    let out = bind_batch_primitive_with_parent(parent, &prim_ref, &final_args, params, provider)?;
    let n = if prim.multiple_results() {
        unpack_multi_values(&out)?.len()
    } else {
        1
    };
    Ok((out, vec![BatchDim::Axis(0); n]))
}

pub fn defreducer(prim: &Primitive) {
    let prim_clone = prim.clone();
    register_fancy_batcher(
        prim,
        Arc::new(
            move |parent, _axis_data, batched_args, batch_dims, params, provider| {
                reducer_batcher(
                    &prim_clone,
                    parent,
                    batched_args,
                    batch_dims,
                    params,
                    provider,
                )
            },
        ),
    );
}

pub fn reducer_batcher(
    prim: &Primitive,
    parent: Option<&CoreIrValue>,
    batched_args: &[CoreIrValue],
    batch_dims: &[BatchDim],
    params: &JaxprParams,
    provider: &dyn BatchProvider,
) -> Result<(CoreIrValue, Vec<BatchDim>), CoreIrError> {
    let prim_ref = PrimitiveRef::from(prim);
    if batch_dims.iter().all(BatchDim::is_not_mapped) {
        let o =
            bind_batch_primitive_with_parent(parent, &prim_ref, batched_args, params, provider)?;
        return Ok((o, vec![BatchDim::NotMapped]));
    }
    if batched_args.len() != 1 || batch_dims.len() != 1 {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            "reducer_batcher expects 1 operand",
        )));
    }
    let operand = &batched_args[0];
    let bdim = batch_dims[0].as_axis().ok_or_else(|| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            "reducer_batcher requires integer bdim",
        ))
    })?;
    let orig_axes = {
        let guard = params.read().expect("reducer params lock poisoned");
        guard
            .get("axes")
            .and_then(|v| (&**v as &dyn Any).downcast_ref::<Vec<usize>>())
            .cloned()
            .ok_or_else(|| {
                CoreIrError::Source(SourceError::new(
                    SourceErrorClass::KeyError,
                    "reducer_batcher requires Vec<usize> params[\"axes\"]",
                ))
            })?
    };
    let shifted_axes: Vec<usize> = orig_axes
        .into_iter()
        .map(|a| if a < bdim { a } else { a + 1 })
        .collect();
    let op_shape = shape_batch_core(provider, operand)?;
    let ndim = op_shape.len();
    let remaining: Vec<usize> = (0..ndim).filter(|a| !shifted_axes.contains(a)).collect();
    let bdim_out = remaining.iter().position(|&a| a == bdim).ok_or_else(|| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            "batch axis was reduced away in reducer_batcher",
        ))
    })?;

    let mut new_params_map = params.read().expect("reducer params lock poisoned").clone();
    new_params_map.insert("axes".to_owned(), Arc::new(shifted_axes) as CoreIrValue);
    if new_params_map.contains_key("input_shape") {
        new_params_map.insert("input_shape".to_owned(), Arc::new(op_shape));
    }
    let new_params = Arc::new(RwLock::new(new_params_map));
    let out = bind_batch_primitive_with_parent(
        parent,
        &prim_ref,
        std::slice::from_ref(operand),
        &new_params,
        provider,
    )?;
    Ok((out, vec![BatchDim::Axis(bdim_out)]))
}

pub fn expand_dims_batcher(
    prim: &Primitive,
    parent: Option<&CoreIrValue>,
    args: &[CoreIrValue],
    dims: &[BatchDim],
    params: &JaxprParams,
    provider: &dyn BatchProvider,
) -> Result<(CoreIrValue, Vec<BatchDim>), CoreIrError> {
    let mut size_opt = None;
    for (x, d) in args.iter().zip(dims.iter()) {
        if let Some(bd) = d.as_axis() {
            let sz = shape_batch_core(provider, x)?[bd];
            if let Some(prev) = size_opt
                && prev != sz
            {
                return Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::AssertionError,
                    format!("mismatched batch sizes {prev} vs {sz} in expand_dims_batcher"),
                )));
            }
            size_opt = Some(sz);
        }
    }
    let size = size_opt.ok_or_else(|| {
        CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            "expand_dims_batcher requires at least one mapped input",
        ))
    })?;
    let mut aligned = Vec::with_capacity(args.len());
    for (x, d) in args.iter().zip(dims.iter()) {
        aligned.push(bdim_at_front(
            parent,
            Arc::clone(x),
            d,
            size,
            None,
            provider,
        )?);
    }
    let out = bind_batch_primitive_with_parent(
        parent,
        &PrimitiveRef::from(prim),
        &aligned,
        params,
        provider,
    )?;
    let n = if prim.multiple_results() {
        unpack_multi_values(&out)?.len()
    } else {
        1
    };
    Ok((out, vec![BatchDim::Axis(0); n]))
}

/// Source `ad_util.add_jaxvals`: bind `add_jaxvals_p` so the owning trace
/// (eager impl or parent `DynamicJaxprTrace`) decides how the add happens.
fn add_jaxvals_with_parent(
    parent: Option<&CoreIrValue>,
    x: CoreIrValue,
    y: CoreIrValue,
    provider: &dyn BatchProvider,
) -> Result<CoreIrValue, CoreIrError> {
    bind_batch_primitive_with_parent(
        parent,
        &PrimitiveRef::from(ad_util::add_jaxvals_p()),
        &[x, y],
        &JaxprParams::default(),
        provider,
    )
}

pub fn add_batched(
    parent: Option<&CoreIrValue>,
    axis_data: &AxisData,
    batched_args: &[CoreIrValue],
    batch_dims: &[BatchDim],
    _params: &JaxprParams,
    provider: &dyn BatchProvider,
) -> Result<(CoreIrValue, Vec<BatchDim>), CoreIrError> {
    let x = Arc::clone(&batched_args[0]);
    let y = Arc::clone(&batched_args[1]);
    let bdx = &batch_dims[0];
    let bdy = &batch_dims[1];
    if bdx.is_not_mapped() && bdy.is_not_mapped() {
        return Ok((
            add_jaxvals_with_parent(parent, x, y, provider)?,
            vec![BatchDim::NotMapped],
        ));
    }
    let mesh_axis = axis_data.explicit_mesh_axis.as_deref();
    if bdx == bdy {
        return Ok((
            add_jaxvals_with_parent(parent, x, y, provider)?,
            vec![bdx.clone()],
        ));
    }
    match (bdx.as_axis(), bdy.as_axis()) {
        (None, Some(ay)) => {
            let sz = shape_batch_core(provider, &y)?[ay];
            let xb = provider.broadcast(parent, x, sz, ay, mesh_axis)?;
            Ok((
                add_jaxvals_with_parent(parent, xb, y, provider)?,
                vec![BatchDim::Axis(ay)],
            ))
        }
        (Some(ax), None) => {
            let sz = shape_batch_core(provider, &x)?[ax];
            let yb = provider.broadcast(parent, y, sz, ax, mesh_axis)?;
            Ok((
                add_jaxvals_with_parent(parent, x, yb, provider)?,
                vec![BatchDim::Axis(ax)],
            ))
        }
        (Some(ax), Some(ay)) => {
            let xm = provider.moveaxis(parent, x, ax, ay)?;
            Ok((
                add_jaxvals_with_parent(parent, xm, y, provider)?,
                vec![BatchDim::Axis(ay)],
            ))
        }
        _ => Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "add_batched does not support custom non-integer batch dims",
        ))),
    }
}

// ---------------------------------------------------------------------------
// Axis Manipulation Utilities & Jaxpr Batching
// ---------------------------------------------------------------------------

pub fn _merge_bdims(
    x: &BatchDim,
    y: &BatchDim,
    provider: &dyn BatchProvider,
) -> Result<BatchDim, CoreIrError> {
    let equal = match (x, y) {
        (BatchDim::Custom(_), _) | (_, BatchDim::Custom(_)) => provider.batch_dim_equal(x, y)?,
        (BatchDim::NotMapped, BatchDim::NotMapped) => true,
        (BatchDim::Axis(left), BatchDim::Axis(right)) => left == right,
        _ => false,
    };
    if equal || y.is_not_mapped() {
        Ok(x.clone())
    } else if x.is_not_mapped() {
        Ok(y.clone())
    } else {
        Ok(x.clone())
    }
}

/// Compatibility alias for callers using the pre-source-name Rust spelling.
pub fn merge_bdims(
    x: &BatchDim,
    y: &BatchDim,
    provider: &dyn BatchProvider,
) -> Result<BatchDim, CoreIrError> {
    _merge_bdims(x, y, provider)
}

pub fn matchaxis(
    parent: Option<&CoreIrValue>,
    axis_data: &AxisData,
    src: &BatchDim,
    dst: &OutAxisDest,
    x: CoreIrValue,
    sum_match: bool,
    provider: &dyn BatchProvider,
) -> Result<CoreIrValue, CoreIrError> {
    if let Err(error) = typeof_batch_core(provider, &x) {
        if !error
            .source_class()
            .is_some_and(SourceErrorClass::is_type_error)
        {
            return Err(error);
        }
        let (value_repr, type_repr) = provider
            .invalid_output_repr(&x)
            .map_err(CoreIrError::Source)?;
        let message = format!(
            "Output from batched function {value_repr} with type {type_repr} is not a valid JAX type"
        );
        return Err(CoreIrError::Source(match error {
            CoreIrError::Source(source) => {
                SourceError::with_cause(SourceErrorClass::TypeError, message, source)
            }
            _ => SourceError::new(SourceErrorClass::TypeError, message),
        }));
    }
    let same = match (src, dst) {
        (BatchDim::NotMapped, OutAxisDest::NotMapped) => true,
        (BatchDim::Axis(a), OutAxisDest::Axis(b)) => a == b,
        (_, OutAxisDest::Infer) => true,
        _ => false,
    };
    if same {
        return Ok(x);
    }
    match (src, dst) {
        (BatchDim::Axis(s), OutAxisDest::Axis(d)) => provider.moveaxis(parent, x, *s, *d),
        (BatchDim::NotMapped, OutAxisDest::Axis(d)) => {
            let ndim = shape_batch_core(provider, &x)?.len();
            let axis = canonicalize_axis_usize(*d as isize, ndim + 1)?;
            provider.broadcast(
                parent,
                x,
                axis_data.size,
                axis,
                axis_data.explicit_mesh_axis.as_deref(),
            )
        }
        (BatchDim::NotMapped, OutAxisDest::Sum) => Ok(x),
        (BatchDim::Axis(s), OutAxisDest::NotMapped) if sum_match => {
            provider.sum_axis(parent, x, *s)
        }
        (BatchDim::Axis(s), OutAxisDest::Sum) => provider.sum_axis(parent, x, *s),
        _ => {
            if let Some(ref name) = axis_data.name {
                Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::ValueError,
                    format!(
                        "vmap has mapped output (axis_name={name}) but out_axes is {}",
                        out_axes_repr(dst)
                    ),
                )))
            } else {
                Err(CoreIrError::Source(SourceError::new(
                    SourceErrorClass::SpecMatchError,
                    SpecMatchError::new(None, src.clone(), dst.clone()).to_string(),
                )))
            }
        }
    }
}

pub fn matchaxis_symzeros(
    parent: Option<&CoreIrValue>,
    axis_data: &AxisData,
    src: &BatchDim,
    dst: &OutAxisDest,
    x: CoreIrValue,
    sum_match: bool,
    provider: &dyn BatchProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let zero_aval = if let Some(z) = (&*x as &dyn Any).downcast_ref::<Zero>() {
        Some((true, z.aval.clone()))
    } else {
        (&*x as &dyn Any)
            .downcast_ref::<SymbolicZero>()
            .map(|sz| (false, sz.aval.clone()))
    };
    if let Some((is_internal_zero, aval)) = zero_aval {
        let same = match (src, dst) {
            (BatchDim::NotMapped, OutAxisDest::NotMapped) => true,
            (BatchDim::Axis(a), OutAxisDest::Axis(b)) => a == b,
            _ => false,
        };
        if same {
            return Ok(x);
        }
        let wrap = |new_aval: AbstractValueRef| -> CoreIrValue {
            if is_internal_zero {
                Arc::new(Zero::new(new_aval))
            } else {
                Arc::new(SymbolicZero::new(new_aval))
            }
        };
        match (src, dst) {
            (BatchDim::Axis(s), OutAxisDest::Axis(d)) => {
                let mapped = provider.mapped_aval(axis_data.size, *s, &aval)?;
                let unmapped = provider.unmapped_aval(
                    axis_data.size,
                    *d,
                    &mapped,
                    axis_data.explicit_mesh_axis.as_deref(),
                )?;
                Ok(wrap(unmapped))
            }
            (BatchDim::NotMapped, OutAxisDest::Axis(d)) => {
                let unmapped = provider.unmapped_aval(
                    axis_data.size,
                    *d,
                    &aval,
                    axis_data.explicit_mesh_axis.as_deref(),
                )?;
                Ok(wrap(unmapped))
            }
            (BatchDim::Axis(s), OutAxisDest::NotMapped) if sum_match => {
                let mapped = provider.mapped_aval(axis_data.size, *s, &aval)?;
                Ok(wrap(mapped))
            }
            _ => Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                format!(
                    "mismatched symbolic zero axis ({:?}, {src:?}, {dst:?})",
                    axis_data.name
                ),
            ))),
        }
    } else {
        matchaxis(parent, axis_data, src, dst, x, sum_match, provider)
    }
}

pub fn bdim_at_front(
    parent: Option<&CoreIrValue>,
    x: CoreIrValue,
    bdim: &BatchDim,
    size: usize,
    mesh_axis: Option<&[String]>,
    provider: &dyn BatchProvider,
) -> Result<CoreIrValue, CoreIrError> {
    match bdim {
        BatchDim::NotMapped => provider.broadcast(parent, x, size, 0, mesh_axis),
        BatchDim::Axis(ax) => provider.moveaxis(parent, x, *ax, 0),
        BatchDim::Custom(_) => Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::ValueError,
            "bdim_at_front expects integer or unmapped BatchDim",
        ))),
    }
}

struct BatchEvalBridge<'a> {
    provider: &'a dyn BatchProvider,
    parent_trace: Option<&'a CoreIrValue>,
}

impl JaxprEvalProvider for BatchEvalBridge<'_> {
    fn enable_checks(&self) -> bool {
        self.provider.enable_checks()
    }

    fn current_name_stack(&self) -> NameStack {
        self.provider.current_name_stack()
    }

    fn bind_primitive(
        &mut self,
        eqn: &JaxprEqn,
        args: &[CoreIrValue],
        bind_params: JaxprParams,
        _source_info: &SourceInfo,
    ) -> Result<EvalOutput, CoreIrError> {
        let prim = eqn.primitive();
        let out = bind_batch_primitive_with_parent(
            self.parent_trace,
            &prim,
            args,
            &bind_params,
            self.provider,
        )?;
        if prim.multiple_results() {
            Ok(EvalOutput::Multiple(unpack_multi_values(&out)?))
        } else {
            Ok(EvalOutput::Single(out))
        }
    }
}

/// Source `batch`: round-trip values through a `BatchTrace` using map specs.
///
/// `in_dims` entries are source `MapSpec` ints (`None` means unmapped);
/// `out_dim_dests` selects the output axis destination per flattened output.
/// Axis-environment name accounting remains a caller/provider concern, matching
/// the value-level seam used by [`batch_subtrace`].
#[allow(clippy::too_many_arguments)]
pub fn batch<F>(
    fun: F,
    parent_trace: Option<&CoreIrValue>,
    tag: TraceTag,
    axis_data: AxisData,
    in_dims: &[Option<isize>],
    in_vals: &[CoreIrValue],
    out_dim_dests: &[OutAxisDest],
    sum_match: bool,
    provider: &dyn BatchProvider,
) -> Result<(Vec<CoreIrValue>, Vec<OutAxisDest>), CoreIrError>
where
    F: FnOnce(&TraceRef<BatchTrace>, &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError>,
{
    if in_dims.len() != in_vals.len() {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            "batch in_dims length does not match in_vals",
        )));
    }
    let trace = BatchTrace::new(parent_trace.cloned(), tag, axis_data.clone());
    let mut in_tracers = Vec::with_capacity(in_vals.len());
    for (value, dim) in in_vals.iter().zip(in_dims.iter()) {
        in_tracers.push(to_elt(&trace, value, *dim, provider)?);
    }
    let outs = fun(&trace, &in_tracers)?;
    if out_dim_dests.len() != outs.len() {
        return Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::AssertionError,
            "batch out_dim_dests length does not match outputs",
        )));
    }
    let mut out_vals = Vec::with_capacity(outs.len());
    let mut out_dims = Vec::with_capacity(outs.len());
    for (leaf_idx, (value, dest)) in outs.into_iter().zip(out_dim_dests.iter()).enumerate() {
        let (value, dim) = from_elt(
            &trace,
            axis_data.size,
            sum_match,
            leaf_idx,
            value,
            dest,
            provider,
        )?;
        out_vals.push(value);
        out_dims.push(dim);
    }
    Ok((out_vals, out_dims))
}

/// Evaluate `fun` inside a fresh `BatchTrace` and extract `(out_vals, out_dims)`.
pub fn batch_subtrace<F>(
    fun: F,
    parent_trace: Option<&CoreIrValue>,
    tag: TraceTag,
    axis_data: AxisData,
    in_dims: &[BatchDim],
    in_vals: &[CoreIrValue],
    provider: &dyn BatchProvider,
) -> Result<(Vec<CoreIrValue>, Vec<BatchDim>), CoreIrError>
where
    F: FnOnce(&TraceRef<BatchTrace>, &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError>,
{
    let trace = BatchTrace::new(parent_trace.cloned(), tag, axis_data);
    let src = provider.current_source_info();
    let mut in_tracers = Vec::with_capacity(in_vals.len());
    for (x, dim) in in_vals.iter().zip(in_dims.iter()) {
        if dim.is_not_mapped() {
            in_tracers.push(Arc::clone(x));
        } else {
            in_tracers.push(Arc::new(BatchTracer::new(
                &trace,
                Arc::clone(x),
                dim.clone(),
                Some(src.clone()),
                provider,
            )?));
        }
    }
    let outs = fun(&trace, &in_tracers)?;
    let owner = trace.owner();
    let mut out_vals = Vec::with_capacity(outs.len());
    let mut out_dims = Vec::with_capacity(outs.len());
    for v in &outs {
        let (val, dim) = owner.to_batch_info(v);
        out_vals.push(val);
        out_dims.push(dim);
    }
    Ok((out_vals, out_dims))
}

/// Source `batch_subtrace_2`: like [`batch_subtrace`] but returns the output
/// batch dims instead of storing them in an auxiliary slot.
///
/// The port has no current-trace stack, so the parent trace is explicit.
pub fn batch_subtrace_2<F>(
    fun: F,
    parent_trace: Option<&CoreIrValue>,
    tag: TraceTag,
    axis_data: AxisData,
    in_dims: &[BatchDim],
    in_vals: &[CoreIrValue],
    provider: &dyn BatchProvider,
) -> Result<(Vec<CoreIrValue>, Vec<BatchDim>), CoreIrError>
where
    F: FnOnce(&TraceRef<BatchTrace>, &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError>,
{
    let trace = BatchTrace::new(parent_trace.cloned(), tag, axis_data);
    let src = provider.current_source_info();
    let mut in_tracers = Vec::with_capacity(in_vals.len());
    for (x, dim) in in_vals.iter().zip(in_dims.iter()) {
        if dim.is_not_mapped() {
            in_tracers.push(Arc::clone(x));
        } else {
            in_tracers.push(Arc::new(BatchTracer::new(
                &trace,
                Arc::clone(x),
                dim.clone(),
                Some(src.clone()),
                provider,
            )?));
        }
    }
    let outs = fun(&trace, &in_tracers)?;
    let owner = trace.owner();
    let mut out_vals = Vec::with_capacity(outs.len());
    let mut out_dims = Vec::with_capacity(outs.len());
    for value in &outs {
        let (val, dim) = owner.to_batch_info(value);
        out_vals.push(val);
        out_dims.push(dim);
    }
    Ok((out_vals, out_dims))
}

/// Batch a closed `Jaxpr` returning `(batched_jaxpr, out_batched)` with explicit axis destinations.
pub fn batch_jaxpr_axes(
    closed_jaxpr: &Jaxpr,
    axis_data: &AxisData,
    in_axes: &[BatchDim],
    out_axes_dest: &[OutAxisDest],
    provider: &dyn BatchProvider,
) -> Result<(Jaxpr, Vec<bool>), JaxprError> {
    ensure_batching_builtin_rules();
    let orig_in_avals = closed_jaxpr.in_avals();
    let mut avals_in = Vec::with_capacity(orig_in_avals.len());
    for (aval, b) in orig_in_avals.into_iter().zip(in_axes.iter()) {
        match b.as_axis() {
            None => avals_in.push(aval),
            Some(ax) => avals_in.push(
                provider
                    .unmapped_aval(
                        axis_data.size,
                        ax,
                        &aval,
                        axis_data.explicit_mesh_axis.as_deref(),
                    )
                    .map_err(JaxprError::Core)?,
            ),
        }
    }

    let bridge = BatchPartialEvalBridge(provider);
    let dbg = (*closed_jaxpr.debug_info()).clone();
    let dyn_trace = DynamicJaxprTrace::new(Some(dbg.clone()), None, false, false);
    let dyn_trace_val: CoreIrValue = Arc::new(dyn_trace.clone());
    let src = provider.current_source_info();

    let dyn_in_vals: Vec<CoreIrValue> = avals_in
        .iter()
        .map(|a| {
            Arc::new(partial_eval::dynamic_new_arg(
                &dyn_trace,
                a.clone(),
                src.clone(),
            )) as CoreIrValue
        })
        .collect();

    let consts = closed_jaxpr
        .consts()
        .read()
        .expect("Jaxpr consts lock poisoned")
        .clone();

    let (out_vals, out_axes) = batch_subtrace(
        |batch_trace, batch_in_tracers| {
            let batch_tv: CoreIrValue = Arc::new(batch_trace.clone());
            let mut eval_bridge = BatchEvalBridge {
                provider,
                parent_trace: Some(&batch_tv),
            };
            core::eval_jaxpr(
                closed_jaxpr,
                &consts,
                batch_in_tracers,
                true,
                &mut eval_bridge,
            )
            .map_err(|e| {
                CoreIrError::Source(SourceError::new(
                    SourceErrorClass::RuntimeError,
                    e.to_string(),
                ))
            })
        },
        Some(&dyn_trace_val),
        TraceTag::new(),
        axis_data.clone(),
        in_axes,
        &dyn_in_vals,
        provider,
    )
    .map_err(JaxprError::Core)?;

    let expanded_dests: Vec<OutAxisDest> = if out_axes_dest.len() == 1 && out_axes.len() != 1 {
        vec![out_axes_dest[0].clone(); out_axes.len()]
    } else {
        out_axes_dest.to_vec()
    };

    let mut matched_dests = Vec::with_capacity(out_axes.len());
    let mut matched_vals = Vec::with_capacity(out_axes.len());
    let mut out_batched = Vec::with_capacity(out_axes.len());
    for ((src_dim, dst_raw), out_val) in out_axes.iter().zip(expanded_dests).zip(out_vals) {
        let eff_dst = match dst_raw {
            OutAxisDest::ZeroIfMapped => {
                if src_dim.is_not_mapped() {
                    OutAxisDest::NotMapped
                } else {
                    OutAxisDest::Axis(0)
                }
            }
            other => other,
        };
        let is_batched = !matches!(eff_dst, OutAxisDest::NotMapped | OutAxisDest::Sum);
        let matched = matchaxis(
            Some(&dyn_trace_val),
            axis_data,
            src_dim,
            &eff_dst,
            out_val,
            false,
            provider,
        )
        .map_err(JaxprError::Core)?;
        matched_dests.push(eff_dst);
        matched_vals.push(matched);
        out_batched.push(is_batched);
    }

    let mut out_tracers = Vec::with_capacity(matched_vals.len());
    for val in matched_vals {
        out_tracers.push(
            partial_eval::dynamic_to_jaxpr_tracer(
                &dyn_trace,
                DynamicJaxprValue::Known(val),
                src.clone(),
                &bridge,
            )
            .map_err(JaxprError::Core)?,
        );
    }
    let (jaxpr_out, out_consts) = dyn_trace.owner().to_jaxpr(&out_tracers, dbg, &bridge)?;
    dyn_trace.owner().invalidate();
    let _ = matched_dests;
    Ok((jaxpr_out.with_consts(out_consts)?, out_batched))
}

/// Batch a closed `Jaxpr` mapping batched inputs to axis 0 and `instantiate` outputs to axis 0 or `ZeroIfMapped`.
pub fn batch_jaxpr(
    closed_jaxpr: &Jaxpr,
    axis_data: &AxisData,
    in_batched: &[bool],
    instantiate: &[bool],
    provider: &dyn BatchProvider,
) -> Result<(Jaxpr, Vec<bool>), JaxprError> {
    let in_axes: Vec<BatchDim> = in_batched
        .iter()
        .map(|&b| {
            if b {
                BatchDim::Axis(0)
            } else {
                BatchDim::NotMapped
            }
        })
        .collect();
    let out_dests: Vec<OutAxisDest> =
        if instantiate.len() == 1 && closed_jaxpr.out_avals().len() != 1 {
            let d = if instantiate[0] {
                OutAxisDest::Axis(0)
            } else {
                OutAxisDest::ZeroIfMapped
            };
            vec![d; closed_jaxpr.out_avals().len()]
        } else {
            instantiate
                .iter()
                .map(|&inst| {
                    if inst {
                        OutAxisDest::Axis(0)
                    } else {
                        OutAxisDest::ZeroIfMapped
                    }
                })
                .collect()
        };
    batch_jaxpr_axes(closed_jaxpr, axis_data, &in_axes, &out_dests, provider)
}

/// Batch a closed `Jaxpr` preserving whatever output batch axes emerge (`OutAxisDest::Infer`).
pub fn batch_jaxpr2(
    closed_jaxpr: &Jaxpr,
    axis_data: &AxisData,
    in_axes: &[BatchDim],
    provider: &dyn BatchProvider,
) -> Result<(Jaxpr, Vec<BatchDim>), JaxprError> {
    ensure_batching_builtin_rules();
    let orig_in_avals = closed_jaxpr.in_avals();
    let mut avals_in = Vec::with_capacity(orig_in_avals.len());
    for (aval, b) in orig_in_avals.into_iter().zip(in_axes.iter()) {
        match b.as_axis() {
            None => avals_in.push(aval),
            Some(ax) => avals_in.push(
                provider
                    .unmapped_aval(
                        axis_data.size,
                        ax,
                        &aval,
                        axis_data.explicit_mesh_axis.as_deref(),
                    )
                    .map_err(JaxprError::Core)?,
            ),
        }
    }

    let bridge = BatchPartialEvalBridge(provider);
    let dbg = (*closed_jaxpr.debug_info()).clone();
    let dyn_trace = DynamicJaxprTrace::new(Some(dbg.clone()), None, false, false);
    let dyn_trace_val: CoreIrValue = Arc::new(dyn_trace.clone());
    let src = provider.current_source_info();
    let dyn_in_vals: Vec<CoreIrValue> = avals_in
        .iter()
        .map(|a| {
            Arc::new(partial_eval::dynamic_new_arg(
                &dyn_trace,
                a.clone(),
                src.clone(),
            )) as CoreIrValue
        })
        .collect();
    let consts = closed_jaxpr
        .consts()
        .read()
        .expect("Jaxpr consts lock poisoned")
        .clone();

    let (out_vals, out_dims) = batch_subtrace(
        |batch_trace, batch_in_tracers| {
            let batch_tv: CoreIrValue = Arc::new(batch_trace.clone());
            let mut eval_bridge = BatchEvalBridge {
                provider,
                parent_trace: Some(&batch_tv),
            };
            core::eval_jaxpr(
                closed_jaxpr,
                &consts,
                batch_in_tracers,
                true,
                &mut eval_bridge,
            )
            .map_err(|e| {
                CoreIrError::Source(SourceError::new(
                    SourceErrorClass::RuntimeError,
                    e.to_string(),
                ))
            })
        },
        Some(&dyn_trace_val),
        TraceTag::new(),
        axis_data.clone(),
        in_axes,
        &dyn_in_vals,
        provider,
    )
    .map_err(JaxprError::Core)?;

    let mut out_tracers = Vec::with_capacity(out_vals.len());
    for val in out_vals {
        out_tracers.push(
            partial_eval::dynamic_to_jaxpr_tracer(
                &dyn_trace,
                DynamicJaxprValue::Known(val),
                src.clone(),
                &bridge,
            )
            .map_err(JaxprError::Core)?,
        );
    }
    let (jaxpr_out, out_consts) = dyn_trace.owner().to_jaxpr(&out_tracers, dbg, &bridge)?;
    dyn_trace.owner().invalidate();
    Ok((jaxpr_out.with_consts(out_consts)?, out_dims))
}

/// Source docs link appended to `shared_cotangent_error`.
pub const SHARED_OUTPUTS_DOCS: &str =
    "https://docs.jax.dev/en/latest/301/custom-derivatives.html#jax-301-vmap-shared-outputs";

/// Source docs link appended to `ref_accum_error`.
pub const REF_ACCUMS_DOCS: &str =
    "https://docs.jax.dev/en/latest/301/custom-derivatives.html#jax-301-vmap-ref-accums";

pub fn shared_cotangent_error(name: &str) -> SourceError {
    SourceError::new(
        SourceErrorClass::ValueError,
        format!(
            "under vmap, the custom_vjp function {name} has a primal output that is \
             shared across the batch (unbatched) with a nonzero right cotangent, and \
             its bwd rule produced a batched left cotangent for an unbatched primal \
             input. Summing that left cotangent over the batch would count the \
             shared primal output's right cotangent once per example. To resolve \
             this, pass generic_batching=True to defvjp, which gives that whole \
             right cotangent to the first example before summing (right for a \
             correct bwd rule, but bwd's work on it then happens once per example), \
             or define the operation as a jax.experimental.hijax.HiPrim with an \
             explicit `batch` rule. See {SHARED_OUTPUTS_DOCS}"
        ),
    )
}

pub fn ref_accum_error(name: &str) -> SourceError {
    SourceError::new(
        SourceErrorClass::ValueError,
        format!(
            "under vmap, the custom_vjp function {name} has a bwd rule that takes \
             gradient accumulators, and the caller passed a gradient ref for one of \
             its inputs (with a VJP's with_refs method), but vmap can't hand the \
             rule that ref, only accumulators for values, so the gradient can't be \
             accumulated in place. To accumulate it in place under vmap, define the \
             operation as a jax.experimental.hijax.HiPrim with an explicit `batch` \
             rule: the batched primitive's `vjp_bwd` gets the caller's refs. \
             Otherwise, apply vmap after differentiation, or, for a rule that also \
             takes a ValAccum, pass jax.ad.GradValue() in place of the ref to get \
             the gradient as a value. See {REF_ACCUMS_DOCS}"
        ),
    )
}

#[cfg(test)]
mod vmappable_registration_tests {
    use super::*;
    use std::sync::Mutex;

    struct Data;
    struct OldSpec;
    struct NewSpec;
    struct OldAxis;
    struct NewAxis;

    #[derive(Debug, PartialEq, Eq)]
    struct Observation {
        phase: &'static str,
        metadata_is_new: bool,
        spec_is_new: bool,
        reentrant_lookup: bool,
        to_is_new: bool,
        from_is_new: bool,
    }

    struct DropState {
        data_type: TypeId,
        new_spec: TypeId,
        new_axis: TypeId,
        new_to: Mutex<Option<ToEltHandler>>,
        new_from: Mutex<Option<FromEltHandler>>,
        observations: Mutex<Vec<Observation>>,
    }

    struct DropProbe {
        state: Arc<DropState>,
        phase: &'static str,
    }

    impl Drop for DropProbe {
        fn drop(&mut self) {
            let metadata_is_new = VMAPPABLES
                .read()
                .expect("vmappables lock poisoned")
                .get(&self.state.data_type)
                .map(|entry| {
                    entry._spec_type == self.state.new_spec
                        && entry._axis_size_type == self.state.new_axis
                })
                .unwrap_or(false);
            let spec_is_new = SPEC_TYPES
                .read()
                .expect("spec_types lock poisoned")
                .contains(&self.state.new_spec);
            let value: CoreIrValue = Arc::new(Data);
            let reentrant_lookup = is_vmappable(&value);
            let current_to = TO_ELT_HANDLERS
                .read()
                .expect("to_elt_handlers lock poisoned")
                .get(&self.state.data_type)
                .map(Arc::clone);
            let current_from = FROM_ELT_HANDLERS
                .read()
                .expect("from_elt_handlers lock poisoned")
                .get(&self.state.data_type)
                .map(Arc::clone);
            let to_is_new = self
                .state
                .new_to
                .lock()
                .expect("new_to lock poisoned")
                .as_ref()
                .zip(current_to.as_ref())
                .is_some_and(|(expected, current)| Arc::ptr_eq(expected, current));
            let from_is_new = self
                .state
                .new_from
                .lock()
                .expect("new_from lock poisoned")
                .as_ref()
                .zip(current_from.as_ref())
                .is_some_and(|(expected, current)| Arc::ptr_eq(expected, current));
            self.state
                .observations
                .lock()
                .expect("observations lock poisoned")
                .push(Observation {
                    phase: self.phase,
                    metadata_is_new,
                    spec_is_new,
                    reentrant_lookup,
                    to_is_new,
                    from_is_new,
                });
        }
    }

    #[test]
    fn registration_replaces_source_tables_in_order() {
        assert!(
            SPEC_TYPES
                .read()
                .expect("spec_types lock poisoned")
                .contains(&TypeId::of::<Sum>())
        );
        assert!(
            SPEC_TYPES
                .read()
                .expect("spec_types lock poisoned")
                .contains(&TypeId::of::<Infer>())
        );
        let state = Arc::new(DropState {
            data_type: TypeId::of::<Data>(),
            new_spec: TypeId::of::<NewSpec>(),
            new_axis: TypeId::of::<NewAxis>(),
            new_to: Mutex::new(None),
            new_from: Mutex::new(None),
            observations: Mutex::new(Vec::new()),
        });
        register_vmappable(
            TypeId::of::<Data>(),
            TypeId::of::<OldSpec>(),
            TypeId::of::<OldAxis>(),
            Arc::new(|_, _, _, value, _| Ok(Arc::clone(value))),
            Arc::new(|_, _, _, _, _, _, value, _| Ok(value)),
            None,
        );

        let old_to: ToEltHandler = {
            let probe = DropProbe {
                state: Arc::clone(&state),
                phase: "to",
            };
            Arc::new(move |_, _, _, value, _| {
                let _ = &probe;
                Ok(Arc::clone(value))
            })
        };
        let old_from: FromEltHandler = {
            let probe = DropProbe {
                state: Arc::clone(&state),
                phase: "from",
            };
            Arc::new(move |_, _, _, _, _, _, value, _| {
                let _ = &probe;
                Ok(value)
            })
        };
        register_vmappable(
            TypeId::of::<Data>(),
            TypeId::of::<OldSpec>(),
            TypeId::of::<OldAxis>(),
            old_to,
            old_from,
            None,
        );

        let new_to: ToEltHandler = Arc::new(|_, _, _, value, _| Ok(Arc::clone(value)));
        let new_from: FromEltHandler = Arc::new(|_, _, _, _, _, _, value, _| Ok(value));
        *state.new_to.lock().expect("new_to lock poisoned") = Some(Arc::clone(&new_to));
        *state.new_from.lock().expect("new_from lock poisoned") = Some(Arc::clone(&new_from));
        register_vmappable(
            TypeId::of::<Data>(),
            TypeId::of::<NewSpec>(),
            TypeId::of::<NewAxis>(),
            new_to,
            new_from,
            None,
        );

        assert_eq!(
            *state
                .observations
                .lock()
                .expect("observations lock poisoned"),
            vec![
                Observation {
                    phase: "to",
                    metadata_is_new: true,
                    spec_is_new: true,
                    reentrant_lookup: true,
                    to_is_new: true,
                    from_is_new: false,
                },
                Observation {
                    phase: "from",
                    metadata_is_new: true,
                    spec_is_new: true,
                    reentrant_lookup: true,
                    to_is_new: true,
                    from_is_new: true,
                },
            ]
        );

        VMAPPABLES
            .write()
            .expect("vmappables lock poisoned")
            .remove(&TypeId::of::<Data>());
        TO_ELT_HANDLERS
            .write()
            .expect("to_elt_handlers lock poisoned")
            .remove(&TypeId::of::<Data>());
        FROM_ELT_HANDLERS
            .write()
            .expect("from_elt_handlers lock poisoned")
            .remove(&TypeId::of::<Data>());
    }
}
