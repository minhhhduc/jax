use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Once, RwLock};

use indexmap::IndexMap;
use jax::_src::ad_util::{self, SymbolicZero, Zero};
use jax::_src::core::{
    AbstractValue, AbstractValueRef, Atom, CoreIrError, CoreIrValue, EvalOutput, Jaxpr,
    JaxprConstructionRuntime, JaxprEqn, JaxprEqnContext, JaxprEqnContextProvider,
    JaxprEvalProvider, JaxprParams, JaxprTuple, Primitive, PrimitiveCallback, PrimitiveRef,
    SourceError, SourceErrorClass, TraceTag, Var, eval_jaxpr, new_jaxpr_eqn,
};
use jax::_src::effects::Effects;
use jax::_src::interpreters::batching::{
    AxisData, BatchDim, BatchProvider, BatchTrace, BatchTracer, FancyBatcherRule, OutAxisDest,
    SpecMatchError, batch, batch_jaxpr, batch_jaxpr2, batch_process_primitive, batch_subtrace,
    batch_subtrace_2, bdim_at_front, bind_batch_primitive_with_parent, defbroadcasting, defreducer,
    defvectorized, ensure_batching_builtin_rules, expand_dims_batcher, get_fancy_batcher,
    is_vmappable, make_iota, matchaxis, matchaxis_symzeros, merge_bdims, ref_accum_error,
    register_fancy_batcher, register_vmappable, shared_cotangent_error, to_elt,
    try_vectorized_batcher_error_message, unregister_vmappable, vectorized_batcher,
};
use jax::_src::interpreters::partial_eval::{DynamicJaxprTrace, DynamicJaxprTracer};
use jax::_src::linear_util::{DebugInfo, ResultPaths, WrappedCallable, wrap_init};
use jax::_src::source_info_util::{NameStack, SourceInfo, new_source_info};
use jax::_src::tree_util::{RustTreeDict, RustTreeTuple, tree_flatten};

#[derive(Clone, Debug, PartialEq)]
struct TensorAval {
    shape: Vec<usize>,
}

impl AbstractValue for TensorAval {
    fn concrete_type_id(&self) -> Option<TypeId> {
        Some(TypeId::of::<TensorAval>())
    }

    fn source_repr(&self) -> Result<String, SourceError> {
        let dims: Vec<String> = self.shape.iter().map(ToString::to_string).collect();
        Ok(format!("f64[{}]", dims.join(",")))
    }
}

fn aval_shape(aval: &AbstractValueRef) -> Vec<usize> {
    let repr = aval.str_short(false, false).unwrap();
    let inner = repr
        .strip_prefix("f64[")
        .and_then(|s| s.strip_suffix(']'))
        .expect("TensorAval repr");
    if inner.is_empty() {
        Vec::new()
    } else {
        inner.split(',').map(|s| s.parse().unwrap()).collect()
    }
}

#[derive(Clone, Debug, PartialEq)]
struct TensorVal {
    shape: Vec<usize>,
    data: Vec<f64>,
}

#[derive(Clone, Copy)]
enum CustomDimBehavior {
    Equal(bool),
    Error,
    NonReflexive,
}

struct CustomDim {
    label: &'static str,
    calls: Arc<AtomicUsize>,
    repr_calls: Arc<AtomicUsize>,
    behavior: CustomDimBehavior,
}

impl CustomDim {
    fn new(
        label: &'static str,
        behavior: CustomDimBehavior,
    ) -> (Self, Arc<AtomicUsize>, Arc<AtomicUsize>) {
        let calls = Arc::new(AtomicUsize::new(0));
        let repr_calls = Arc::new(AtomicUsize::new(0));
        (
            Self {
                label,
                calls: Arc::clone(&calls),
                repr_calls: Arc::clone(&repr_calls),
                behavior,
            },
            calls,
            repr_calls,
        )
    }
}

impl TensorVal {
    fn new(shape: Vec<usize>, data: Vec<f64>) -> Self {
        let prod: usize = shape.iter().product::<usize>().max(1);
        assert_eq!(data.len(), prod);
        Self { shape, data }
    }

    fn arc(shape: Vec<usize>, data: Vec<f64>) -> CoreIrValue {
        Arc::new(Self::new(shape, data))
    }
}

fn tensor_ref(v: &CoreIrValue) -> &TensorVal {
    (&**v as &dyn Any)
        .downcast_ref::<TensorVal>()
        .expect("expected TensorVal")
}

fn strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1] * shape[i + 1];
    }
    s
}

fn broadcast_shape(a: &[usize], b: &[usize]) -> Vec<usize> {
    let nd = a.len().max(b.len());
    let mut out = Vec::with_capacity(nd);
    for k in 0..nd {
        let da = if k + a.len() >= nd {
            a[k + a.len() - nd]
        } else {
            1
        };
        let db = if k + b.len() >= nd {
            b[k + b.len() - nd]
        } else {
            1
        };
        assert!(
            da == db || da == 1 || db == 1,
            "incompatible shapes {a:?} vs {b:?}"
        );
        out.push(da.max(db));
    }
    out
}

fn binop_broadcast(a: &TensorVal, b: &TensorVal, f: fn(f64, f64) -> f64) -> TensorVal {
    let out_shape = broadcast_shape(&a.shape, &b.shape);
    let out_len: usize = out_shape.iter().product::<usize>().max(1);
    let nd = out_shape.len();
    let sa = strides(&a.shape);
    let sb = strides(&b.shape);
    let so = strides(&out_shape);
    let mut out = Vec::with_capacity(out_len);
    for flat in 0..out_len {
        let mut ia = 0;
        let mut ib = 0;
        let mut rem = flat;
        for (d, &stride_d) in so.iter().enumerate().take(nd) {
            let coord = rem.checked_div(stride_d).unwrap_or(0);
            rem = rem.checked_rem(stride_d).unwrap_or(0);
            if d + a.shape.len() >= nd {
                let ad = d + a.shape.len() - nd;
                let ca = if a.shape[ad] == 1 { 0 } else { coord };
                ia += ca * sa[ad];
            }
            if d + b.shape.len() >= nd {
                let bd = d + b.shape.len() - nd;
                let cb = if b.shape[bd] == 1 { 0 } else { coord };
                ib += cb * sb[bd];
            }
        }
        out.push(f(a.data[ia], b.data[ib]));
    }
    TensorVal::new(out_shape, out)
}

fn moveaxis_tensor(t: &TensorVal, src: usize, dst: usize) -> TensorVal {
    let nd = t.shape.len();
    let mut order: Vec<usize> = (0..nd).filter(|&a| a != src).collect();
    order.insert(dst, src);
    let new_shape: Vec<usize> = order.iter().map(|&i| t.shape[i]).collect();
    let so = strides(&t.shape);
    let sn = strides(&new_shape);
    let total = t.data.len();
    let mut out = vec![0.0; total];
    for (new_flat, slot) in out.iter_mut().enumerate() {
        let mut rem = new_flat;
        let mut old_flat = 0;
        for (new_ax, &old_ax) in order.iter().enumerate() {
            let c = rem / sn[new_ax];
            rem %= sn[new_ax];
            old_flat += c * so[old_ax];
        }
        *slot = t.data[old_flat];
    }
    TensorVal::new(new_shape, out)
}

fn broadcast_tensor(t: &TensorVal, size: usize, axis: usize) -> TensorVal {
    let mut new_shape = t.shape.clone();
    new_shape.insert(axis, size);
    let out_len: usize = new_shape.iter().product::<usize>().max(1);
    let si = strides(&t.shape);
    let so = strides(&new_shape);
    let mut out = Vec::with_capacity(out_len);
    for flat in 0..out_len {
        let mut rem = flat;
        let mut in_flat = 0;
        let mut in_ax = 0;
        for (out_ax, &stride_o) in so.iter().enumerate() {
            let c = rem.checked_div(stride_o).unwrap_or(0);
            rem = rem.checked_rem(stride_o).unwrap_or(0);
            if out_ax != axis {
                in_flat += c * si[in_ax];
                in_ax += 1;
            }
        }
        out.push(t.data[in_flat]);
    }
    TensorVal::new(new_shape, out)
}

fn sum_axis_tensor(t: &TensorVal, axis: usize) -> TensorVal {
    let mut new_shape = t.shape.clone();
    let reduced_len = new_shape.remove(axis);
    let so = strides(&t.shape);
    let out_len: usize = new_shape.iter().product::<usize>().max(1);
    let sn = strides(&new_shape);
    let mut out = vec![0.0; out_len];
    for (flat_out, slot) in out.iter_mut().enumerate() {
        let mut rem = flat_out;
        let mut base = 0;
        let mut out_ax = 0;
        for (in_ax, &stride_in) in so.iter().enumerate() {
            if in_ax == axis {
                continue;
            }
            let c = rem / sn[out_ax];
            rem %= sn[out_ax];
            base += c * stride_in;
            out_ax += 1;
        }
        let mut acc = 0.0;
        for k in 0..reduced_len {
            acc += t.data[base + k * so[axis]];
        }
        *slot = acc;
    }
    TensorVal::new(new_shape, out)
}

fn expand_dims_tensor(t: &TensorVal, dims: &[usize]) -> TensorVal {
    let new_ndim = t.shape.len() + dims.len();
    let mut new_shape = Vec::with_capacity(new_ndim);
    let mut src_i = 0;
    for d in 0..new_ndim {
        if dims.contains(&d) {
            new_shape.push(1);
        } else {
            new_shape.push(t.shape[src_i]);
            src_i += 1;
        }
    }
    TensorVal::new(new_shape, t.data.clone())
}

fn param_usize(params: &JaxprParams, key: &str) -> usize {
    let guard = params.read().expect("params lock poisoned");
    *guard
        .get(key)
        .and_then(|v| (&**v as &dyn Any).downcast_ref::<usize>())
        .unwrap_or_else(|| panic!("missing usize param {key}"))
}

fn param_dims(params: &JaxprParams, key: &str) -> Vec<usize> {
    let guard = params.read().expect("params lock poisoned");
    guard
        .get(key)
        .and_then(|v| (&**v as &dyn Any).downcast_ref::<Vec<usize>>())
        .cloned()
        .unwrap_or_else(|| panic!("missing Vec<usize> param {key}"))
}

fn aval_arg(args: &[CoreIrValue], idx: usize) -> AbstractValueRef {
    args[idx]
        .downcast_ref::<AbstractValueRef>()
        .unwrap()
        .clone()
}

// Host-array seaming primitives used by `TestBatchProvider` when a parent trace is
// supplied: the real provider binds lax-style primitives into that trace.
static TRACE_BROADCAST_P: LazyLock<Primitive> = LazyLock::new(|| {
    let prim = Primitive::new("t_broadcast");
    prim.def_impl(Arc::new(|args, params| {
        Ok(Arc::new(broadcast_tensor(
            tensor_ref(&args[0]),
            param_usize(params, "size"),
            param_usize(params, "axis"),
        )) as CoreIrValue)
    }));
    prim.def_abstract_eval(Arc::new(|args, params| {
        let mut shape = aval_shape(&aval_arg(args, 0));
        shape.insert(param_usize(params, "axis"), param_usize(params, "size"));
        Ok(Arc::new(AbstractValueRef::new(TensorAval { shape })) as CoreIrValue)
    }));
    defvectorized(&prim);
    prim
});

static TRACE_MOVEAXIS_P: LazyLock<Primitive> = LazyLock::new(|| {
    let prim = Primitive::new("t_moveaxis");
    prim.def_impl(Arc::new(|args, params| {
        Ok(Arc::new(moveaxis_tensor(
            tensor_ref(&args[0]),
            param_usize(params, "src"),
            param_usize(params, "dst"),
        )) as CoreIrValue)
    }));
    prim.def_abstract_eval(Arc::new(|args, params| {
        let shape = aval_shape(&aval_arg(args, 0));
        let src = param_usize(params, "src");
        let dst = param_usize(params, "dst");
        let mut order: Vec<usize> = (0..shape.len()).filter(|&a| a != src).collect();
        order.insert(dst, src);
        let moved: Vec<usize> = order.iter().map(|&i| shape[i]).collect();
        Ok(Arc::new(AbstractValueRef::new(TensorAval { shape: moved })) as CoreIrValue)
    }));
    defvectorized(&prim);
    prim
});

static TRACE_SUM_AXIS_P: LazyLock<Primitive> = LazyLock::new(|| {
    let prim = Primitive::new("t_sum_axis");
    prim.def_impl(Arc::new(|args, params| {
        Ok(Arc::new(sum_axis_tensor(
            tensor_ref(&args[0]),
            param_usize(params, "axis"),
        )) as CoreIrValue)
    }));
    prim.def_abstract_eval(Arc::new(|args, params| {
        let mut shape = aval_shape(&aval_arg(args, 0));
        shape.remove(param_usize(params, "axis"));
        Ok(Arc::new(AbstractValueRef::new(TensorAval { shape })) as CoreIrValue)
    }));
    defvectorized(&prim);
    prim
});

static TRACE_EXPAND_DIMS_P: LazyLock<Primitive> = LazyLock::new(|| {
    let prim = Primitive::new("t_expand_dims");
    prim.def_impl(Arc::new(|args, params| {
        Ok(Arc::new(expand_dims_tensor(
            tensor_ref(&args[0]),
            &param_dims(params, "dims"),
        )) as CoreIrValue)
    }));
    prim.def_abstract_eval(Arc::new(|args, params| {
        let shape = aval_shape(&aval_arg(args, 0));
        let dims = param_dims(params, "dims");
        let new_ndim = shape.len() + dims.len();
        let mut out = Vec::with_capacity(new_ndim);
        let mut src_i = 0;
        for d in 0..new_ndim {
            if dims.contains(&d) {
                out.push(1);
            } else {
                out.push(shape[src_i]);
                src_i += 1;
            }
        }
        Ok(Arc::new(AbstractValueRef::new(TensorAval { shape: out })) as CoreIrValue)
    }));
    defvectorized(&prim);
    prim
});

/// Host value with no plain JAX aval, mirroring vmappables such as `sparse.BCOO`.
#[derive(Clone, Debug)]
struct CustomVmappable(CoreIrValue);

struct MacroVmappable;

static REGISTER_CUSTOM_VMAPPABLE: Once = Once::new();

fn ensure_custom_vmappable() {
    REGISTER_CUSTOM_VMAPPABLE.call_once(|| {
        register_vmappable(
            TypeId::of::<CustomVmappable>(),
            TypeId::of::<CustomVmappable>(),
            TypeId::of::<usize>(),
            Arc::new(|cont, prov, trace, val, spec| {
                let inner = &(&**val as &dyn Any)
                    .downcast_ref::<CustomVmappable>()
                    .unwrap()
                    .0;
                cont(prov, trace, inner, spec)
            }),
            Arc::new(|cont, prov, trace, ax_sz, sum_match, idx, val, dest| {
                let elt = cont(prov, trace, ax_sz, sum_match, idx, val, dest)?;
                Ok(Arc::new(CustomVmappable(elt)))
            }),
            None,
        );
    });
}

struct EmptyCtxProvider;

impl JaxprEqnContextProvider for EmptyCtxProvider {
    fn current_xla_metadata(&self) -> Result<Option<Vec<(String, CoreIrValue)>>, SourceError> {
        Ok(None)
    }

    fn jaxpr_eqn_ctx_values(&self) -> Result<Vec<CoreIrValue>, SourceError> {
        Ok(Vec::new())
    }
}

struct TestBatchProvider {
    prims: HashMap<usize, Primitive>,
    fail_typeof_after: Option<(Arc<AtomicUsize>, usize)>,
}

impl TestBatchProvider {
    fn bind_traced(
        &self,
        parent: Option<&CoreIrValue>,
        prim: &Primitive,
        args: &[CoreIrValue],
        params: IndexMap<String, CoreIrValue>,
    ) -> Result<CoreIrValue, CoreIrError> {
        bind_batch_primitive_with_parent(
            parent,
            &PrimitiveRef::from(prim),
            args,
            &Arc::new(RwLock::new(params)),
            self,
        )
    }

    fn new(prims: Vec<Primitive>) -> Self {
        let mut map = HashMap::new();
        for p in prims {
            map.insert(p.allocation_id(), p);
        }
        Self {
            prims: map,
            fail_typeof_after: None,
        }
    }

    fn fail_typeof_after(mut self, call: usize) -> Self {
        self.fail_typeof_after = Some((Arc::new(AtomicUsize::new(0)), call));
        self
    }
}

impl BatchProvider for TestBatchProvider {
    fn typeof_val(&self, val: &CoreIrValue) -> Result<AbstractValueRef, CoreIrError> {
        if let Some((calls, fail_after)) = &self.fail_typeof_after
            && calls.fetch_add(1, Ordering::SeqCst) >= *fail_after
        {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::RuntimeError,
                "late shape provider failure",
            )));
        }
        let t = (&**val as &dyn Any)
            .downcast_ref::<TensorVal>()
            .ok_or_else(|| {
                CoreIrError::Source(SourceError::new(
                    SourceErrorClass::TypeError,
                    "expected TensorVal in TestBatchProvider",
                ))
            })?;
        Ok(AbstractValueRef::new(TensorAval {
            shape: t.shape.clone(),
        }))
    }

    fn aval_shape(&self, aval: &AbstractValueRef) -> Result<Vec<usize>, CoreIrError> {
        Ok(aval_shape(aval))
    }

    fn valid_jaxtype(&self, val: &CoreIrValue) -> bool {
        (&**val as &dyn Any).downcast_ref::<TensorVal>().is_some()
    }

    fn batch_dim_equal(&self, left: &BatchDim, right: &BatchDim) -> Result<bool, CoreIrError> {
        let BatchDim::Custom(left_value) = left else {
            return Ok(false);
        };
        let Some(left_dim) = (&**left_value as &dyn Any).downcast_ref::<CustomDim>() else {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "unknown custom batch dimension",
            )));
        };
        left_dim.calls.fetch_add(1, Ordering::SeqCst);
        match left_dim.behavior {
            CustomDimBehavior::Equal(result) => Ok(result),
            CustomDimBehavior::Error => Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "custom batch dimension equality failed",
            ))),
            CustomDimBehavior::NonReflexive => {
                Ok(!matches!(right, BatchDim::Custom(value) if Arc::ptr_eq(left_value, value)))
            }
        }
    }

    fn is_literalable(&self, _val: &CoreIrValue) -> bool {
        false
    }

    fn mapped_aval(
        &self,
        size: usize,
        bdim: usize,
        aval: &AbstractValueRef,
    ) -> Result<AbstractValueRef, CoreIrError> {
        let mut sh = aval_shape(aval);
        assert_eq!(sh[bdim], size);
        sh.remove(bdim);
        Ok(AbstractValueRef::new(TensorAval { shape: sh }))
    }

    fn unmapped_aval(
        &self,
        size: usize,
        bdim: usize,
        aval: &AbstractValueRef,
        _explicit_mesh_axis: Option<&[String]>,
    ) -> Result<AbstractValueRef, CoreIrError> {
        let mut sh = aval_shape(aval);
        sh.insert(bdim, size);
        Ok(AbstractValueRef::new(TensorAval { shape: sh }))
    }

    fn moveaxis(
        &self,
        parent: Option<&CoreIrValue>,
        x: CoreIrValue,
        src: usize,
        dst: usize,
    ) -> Result<CoreIrValue, CoreIrError> {
        if src == dst {
            return Ok(x);
        }
        if parent.is_some() {
            let mut params = IndexMap::new();
            params.insert("src".to_owned(), Arc::new(src) as CoreIrValue);
            params.insert("dst".to_owned(), Arc::new(dst) as CoreIrValue);
            return self.bind_traced(parent, &TRACE_MOVEAXIS_P, &[x], params);
        }
        Ok(Arc::new(moveaxis_tensor(tensor_ref(&x), src, dst)) as CoreIrValue)
    }

    fn broadcast(
        &self,
        parent: Option<&CoreIrValue>,
        x: CoreIrValue,
        size: usize,
        axis: usize,
        _mesh_axis: Option<&[String]>,
    ) -> Result<CoreIrValue, CoreIrError> {
        if parent.is_some() {
            let mut params = IndexMap::new();
            params.insert("size".to_owned(), Arc::new(size) as CoreIrValue);
            params.insert("axis".to_owned(), Arc::new(axis) as CoreIrValue);
            return self.bind_traced(parent, &TRACE_BROADCAST_P, &[x], params);
        }
        Ok(Arc::new(broadcast_tensor(tensor_ref(&x), size, axis)) as CoreIrValue)
    }

    fn sum_axis(
        &self,
        parent: Option<&CoreIrValue>,
        x: CoreIrValue,
        axis: usize,
    ) -> Result<CoreIrValue, CoreIrError> {
        if parent.is_some() {
            let mut params = IndexMap::new();
            params.insert("axis".to_owned(), Arc::new(axis) as CoreIrValue);
            return self.bind_traced(parent, &TRACE_SUM_AXIS_P, &[x], params);
        }
        Ok(Arc::new(sum_axis_tensor(tensor_ref(&x), axis)) as CoreIrValue)
    }

    fn expand_dims(
        &self,
        parent: Option<&CoreIrValue>,
        x: CoreIrValue,
        dims: &[usize],
    ) -> Result<CoreIrValue, CoreIrError> {
        if parent.is_some() {
            let mut params = IndexMap::new();
            params.insert("dims".to_owned(), Arc::new(dims.to_vec()) as CoreIrValue);
            return self.bind_traced(parent, &TRACE_EXPAND_DIMS_P, &[x], params);
        }
        Ok(Arc::new(expand_dims_tensor(tensor_ref(&x), dims)) as CoreIrValue)
    }

    fn eval_primitive(
        &self,
        prim: &PrimitiveRef,
        args: &[CoreIrValue],
        params: &JaxprParams,
    ) -> Result<CoreIrValue, CoreIrError> {
        if prim.same_identity(jax::_src::core::ref_p()) {
            return Ok(Arc::clone(&args[0]));
        }
        if prim.name().as_deref().ok() == Some("remat") {
            let jaxpr = params
                .read()
                .unwrap()
                .get("jaxpr")
                .unwrap()
                .downcast_ref::<Jaxpr>()
                .unwrap()
                .clone();
            let consts = jaxpr.consts().read().unwrap().clone();
            let mut bridge = EvalBridge(self);
            let outs =
                eval_jaxpr(&jaxpr, &consts, args, false, &mut bridge).map_err(
                    |error| match error {
                        jax::_src::core::JaxprError::Core(error) => error,
                        other => CoreIrError::Source(SourceError::new(
                            SourceErrorClass::AssertionError,
                            other.to_string(),
                        )),
                    },
                )?;
            return Ok(Arc::new(JaxprTuple::new(outs)) as CoreIrValue);
        }
        if let Some(p) = prim.as_primitive() {
            return p.call_impl(args, params);
        }
        if let Some(p) = self.prims.get(&prim.allocation_id()) {
            return p.call_impl(args, params);
        }
        Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            "unknown primitive in TestBatchProvider",
        )))
    }

    fn batch_dim_repr(&self, val: &CoreIrValue) -> Result<String, SourceError> {
        let dim = (&**val as &dyn Any)
            .downcast_ref::<CustomDim>()
            .expect("expected CustomDim in batch_dim_repr");
        dim.repr_calls.fetch_add(1, Ordering::SeqCst);
        if dim.label == "repr_error" {
            return Err(SourceError::new(
                SourceErrorClass::TypeError,
                "custom batch dimension repr failed",
            ));
        }
        Ok(dim.label.to_string())
    }

    fn invalid_output_repr(&self, val: &CoreIrValue) -> Result<(String, String), SourceError> {
        if (&**val as &dyn Any).downcast_ref::<CustomDim>().is_some() {
            panic!("batch dimension rendering must not use invalid_output_repr");
        }
        Ok((
            if let Some(t) = (&**val as &dyn Any).downcast_ref::<TensorVal>() {
                format!("TensorVal(shape={:?})", t.shape)
            } else {
                "<batched output>".to_owned()
            },
            "<class 'object'>".to_owned(),
        ))
    }

    fn current_jaxpr_eqn_context(&self) -> Result<JaxprEqnContext, SourceError> {
        JaxprEqnContext::new(&EmptyCtxProvider)
    }

    fn current_source_info(&self) -> SourceInfo {
        new_source_info()
    }

    fn current_name_stack(&self) -> NameStack {
        NameStack::new()
    }
}

impl JaxprConstructionRuntime for EmptyCtxProvider {
    fn enable_checks(&self) -> bool {
        true
    }
}

struct EvalBridge<'a>(&'a TestBatchProvider);

impl JaxprEvalProvider for EvalBridge<'_> {
    fn bind_primitive(
        &mut self,
        eqn: &JaxprEqn,
        args: &[CoreIrValue],
        bind_params: JaxprParams,
        _source_info: &SourceInfo,
    ) -> Result<EvalOutput, CoreIrError> {
        let out = self
            .0
            .eval_primitive(&eqn.primitive(), args, &bind_params)?;
        Ok(EvalOutput::Single(out))
    }
}

static REGISTER_TENSOR_ADDER: Once = Once::new();

/// `add_any` needs a host adder for the concrete value type, exactly like the
/// source `register_jaxval_adders` provider.
fn ensure_tensor_adder() {
    REGISTER_TENSOR_ADDER.call_once(|| {
        ad_util::register_raw_jaxval_adder(
            TypeId::of::<TensorVal>(),
            Arc::new(|x, y| {
                let a = tensor_ref(x);
                let b = tensor_ref(y);
                assert_eq!(a.shape, b.shape);
                let data: Vec<f64> = a.data.iter().zip(&b.data).map(|(u, v)| u + v).collect();
                Ok(TensorVal::arc(a.shape.clone(), data))
            }),
        );
    });
}

fn setup_batch_prims() -> (
    Primitive,
    Primitive,
    Primitive,
    Primitive,
    TestBatchProvider,
) {
    ensure_tensor_adder();
    let neg_p = Primitive::new("batch_neg");
    let neg_impl: PrimitiveCallback = Arc::new(|args, _| {
        let t = tensor_ref(&args[0]);
        Ok(TensorVal::arc(
            t.shape.clone(),
            t.data.iter().map(|x| -x).collect(),
        ))
    });
    let neg_abs: PrimitiveCallback = Arc::new(|args, _| Ok(Arc::clone(&args[0])));
    neg_p.def_impl(neg_impl);
    neg_p.def_abstract_eval(neg_abs);
    defvectorized(&neg_p);

    let add_p = Primitive::new("batch_add");
    let add_impl: PrimitiveCallback = Arc::new(|args, _| {
        Ok(Arc::new(binop_broadcast(
            tensor_ref(&args[0]),
            tensor_ref(&args[1]),
            |a, b| a + b,
        )))
    });
    let add_abs: PrimitiveCallback = Arc::new(|args, _| {
        let a = aval_shape(args[0].downcast_ref::<AbstractValueRef>().unwrap());
        let b = aval_shape(args[1].downcast_ref::<AbstractValueRef>().unwrap());
        Ok(Arc::new(AbstractValueRef::new(TensorAval {
            shape: broadcast_shape(&a, &b),
        })) as CoreIrValue)
    });
    add_p.def_impl(add_impl);
    add_p.def_abstract_eval(add_abs);
    defbroadcasting(&add_p);

    let mul_p = Primitive::new("batch_mul");
    let mul_impl: PrimitiveCallback = Arc::new(|args, _| {
        Ok(Arc::new(binop_broadcast(
            tensor_ref(&args[0]),
            tensor_ref(&args[1]),
            |a, b| a * b,
        )))
    });
    let mul_abs: PrimitiveCallback = Arc::new(|args, _| {
        let a = aval_shape(args[0].downcast_ref::<AbstractValueRef>().unwrap());
        let b = aval_shape(args[1].downcast_ref::<AbstractValueRef>().unwrap());
        Ok(Arc::new(AbstractValueRef::new(TensorAval {
            shape: broadcast_shape(&a, &b),
        })) as CoreIrValue)
    });
    mul_p.def_impl(mul_impl);
    mul_p.def_abstract_eval(mul_abs);
    defbroadcasting(&mul_p);

    let reduce_sum_p = Primitive::new("reduce_sum");
    let red_impl: PrimitiveCallback = Arc::new(|args, params| {
        let map = params.read().unwrap();
        let axes = map
            .get("axes")
            .unwrap()
            .downcast_ref::<Vec<usize>>()
            .unwrap();
        let mut cur = Arc::clone(&args[0]);
        let mut sorted = axes.clone();
        sorted.sort_unstable();
        let prov = TestBatchProvider::new(Vec::new());
        for (i, ax) in sorted.into_iter().enumerate() {
            cur = prov.sum_axis(None, cur, ax - i)?;
        }
        Ok(cur)
    });
    let red_abs: PrimitiveCallback = Arc::new(|args, params| {
        let map = params.read().unwrap();
        let axes = map
            .get("axes")
            .unwrap()
            .downcast_ref::<Vec<usize>>()
            .unwrap();
        let a = aval_shape(args[0].downcast_ref::<AbstractValueRef>().unwrap());
        let new_shape: Vec<usize> = a
            .iter()
            .enumerate()
            .filter_map(|(i, &d)| (!axes.contains(&i)).then_some(d))
            .collect();
        Ok(Arc::new(AbstractValueRef::new(TensorAval { shape: new_shape })) as CoreIrValue)
    });
    reduce_sum_p.def_impl(red_impl);
    reduce_sum_p.def_abstract_eval(red_abs);
    defreducer(&reduce_sum_p);

    let prov = TestBatchProvider::new(vec![
        neg_p.clone(),
        add_p.clone(),
        mul_p.clone(),
        reduce_sum_p.clone(),
    ]);
    (neg_p, add_p, mul_p, reduce_sum_p, prov)
}

#[test]
fn vectorized_forms_preserve_identity_error_order_and_macro_evaluation() {
    let expected_value = TensorVal::arc(vec![2], vec![1.0, 2.0]);
    let mut param_values = IndexMap::new();
    param_values.insert("marker".to_owned(), Arc::new(7_usize) as CoreIrValue);
    let params = Arc::new(RwLock::new(param_values));
    let bind_count = Arc::new(AtomicUsize::new(0));
    let prim = Primitive::new("vectorized_forms");
    {
        let expected_value = Arc::clone(&expected_value);
        let bind_count = Arc::clone(&bind_count);
        prim.def_impl(Arc::new(move |args, actual_params| {
            assert!(Arc::ptr_eq(&args[0], &expected_value));
            assert_eq!(param_usize(actual_params, "marker"), 7);
            bind_count.fetch_add(1, Ordering::SeqCst);
            Ok(Arc::clone(&args[0]))
        }));
    }
    let provider = TestBatchProvider::new(Vec::new());

    let mismatch = vectorized_batcher(
        &prim,
        None,
        std::slice::from_ref(&expected_value),
        &[BatchDim::Axis(0), BatchDim::Axis(1)],
        &params,
        &provider,
    )
    .unwrap_err();
    assert_eq!(
        mismatch.source_class(),
        Some(SourceErrorClass::AssertionError)
    );
    assert_eq!(mismatch.to_string(), "(0, 1)");
    assert_eq!(bind_count.load(Ordering::SeqCst), 0);

    let mut defvectorized_calls = 0;
    jax::macros::_src::interpreters::batching::defvectorized!({
        defvectorized_calls += 1;
        &prim
    });
    assert_eq!(defvectorized_calls, 1);

    let mut macro_calls = [0_usize; 6];
    let (out, dims) = jax::macros::_src::interpreters::batching::vectorized_batcher!(
        {
            macro_calls[0] += 1;
            &prim
        },
        {
            macro_calls[1] += 1;
            Option::<&CoreIrValue>::None
        },
        {
            macro_calls[2] += 1;
            std::slice::from_ref(&expected_value)
        },
        {
            macro_calls[3] += 1;
            &[BatchDim::Axis(0)]
        },
        {
            macro_calls[4] += 1;
            &params
        },
        {
            macro_calls[5] += 1;
            &provider
        },
    )
    .unwrap();
    assert!(Arc::ptr_eq(&out, &expected_value));
    assert_eq!(dims, vec![BatchDim::Axis(0)]);
    assert_eq!(macro_calls, [1; 6]);
    assert_eq!(bind_count.load(Ordering::SeqCst), 1);
}

#[test]
fn fresh_registry_has_defaults_before_ensure_and_preserves_override() {
    if std::env::var_os("JAX_BATCHING_FRESH_REGISTRY").is_some() {
        let default = get_fancy_batcher(jax::_src::core::ref_p())
            .expect("ref_p default must be visible on first lookup");
        let custom: FancyBatcherRule = Arc::new(|_, _, _, _, _, _| {
            Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::RuntimeError,
                "custom ref_p batcher",
            )))
        });
        register_fancy_batcher(
            jax::_src::core::ref_p().as_primitive().as_ref().unwrap(),
            Arc::clone(&custom),
        );
        ensure_batching_builtin_rules();
        let overridden = get_fancy_batcher(jax::_src::core::ref_p()).unwrap();
        assert!(!Arc::ptr_eq(&default, &overridden));
        assert!(Arc::ptr_eq(&custom, &overridden));
        let error = overridden(
            None,
            &AxisData::new(None, 1, None, None),
            &[],
            &[],
            &JaxprParams::default(),
            &TestBatchProvider::new(Vec::new()),
        )
        .unwrap_err();
        assert_eq!(error.to_string(), "custom ref_p batcher");
        return;
    }
    let status = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "fresh_registry_has_defaults_before_ensure_and_preserves_override",
            "--nocapture",
        ])
        .env("JAX_BATCHING_FRESH_REGISTRY", "1")
        .status()
        .unwrap();
    assert!(status.success());
}

#[test]
fn ensure_batching_builtins_registers_actual_ref_primitive() {
    ensure_batching_builtin_rules();
    let rule = get_fancy_batcher(jax::_src::core::ref_p()).unwrap();
    let input = TensorVal::arc(vec![1], vec![1.0]);
    let provider = TestBatchProvider::new(Vec::new());
    let (output, dims) = rule(
        None,
        &AxisData::new(None, 1, None, None),
        std::slice::from_ref(&input),
        &[BatchDim::NotMapped],
        &JaxprParams::default(),
        &provider,
    )
    .unwrap();
    assert!(Arc::ptr_eq(&output, &input));
    assert_eq!(dims, vec![BatchDim::NotMapped]);
}

#[test]
fn vectorized_custom_dims_use_provider_equality_left_to_right() {
    let expected_value = TensorVal::arc(vec![1], vec![1.0]);
    let params = Arc::new(RwLock::new(IndexMap::new()));
    let bind_count = Arc::new(AtomicUsize::new(0));
    let prim = Primitive::new("vectorized_custom_dims");
    {
        let bind_count = Arc::clone(&bind_count);
        prim.def_impl(Arc::new(move |args, _| {
            bind_count.fetch_add(1, Ordering::SeqCst);
            Ok(Arc::clone(&args[0]))
        }));
    }
    let provider = TestBatchProvider::new(Vec::new());
    let (left, left_calls, left_repr_calls) =
        CustomDim::new("left", CustomDimBehavior::Equal(false));
    let (right, right_calls, right_repr_calls) =
        CustomDim::new("right", CustomDimBehavior::Equal(true));
    let err = vectorized_batcher(
        &prim,
        None,
        std::slice::from_ref(&expected_value),
        &[
            BatchDim::Custom(Arc::new(left)),
            BatchDim::Custom(Arc::new(right)),
        ],
        &params,
        &provider,
    )
    .unwrap_err();
    assert_eq!(err.source_class(), Some(SourceErrorClass::AssertionError));
    assert_eq!(err.to_string(), "<deferred vectorized batch_dims>");
    assert_eq!(left_calls.load(Ordering::SeqCst), 1);
    assert_eq!(right_calls.load(Ordering::SeqCst), 0);
    assert_eq!(left_repr_calls.load(Ordering::SeqCst), 0);
    assert_eq!(right_repr_calls.load(Ordering::SeqCst), 0);
    assert_eq!(bind_count.load(Ordering::SeqCst), 0);
    assert_eq!(
        try_vectorized_batcher_error_message(&err, &provider).unwrap(),
        "(left, right)"
    );
    assert_eq!(left_repr_calls.load(Ordering::SeqCst), 1);
    assert_eq!(right_repr_calls.load(Ordering::SeqCst), 1);
}

#[test]
fn merge_bdims_uses_provider_equality_and_preserves_left_identity() {
    let provider = TestBatchProvider::new(Vec::new());
    let (left, left_calls, _) = CustomDim::new("merge-left", CustomDimBehavior::Equal(true));
    let (right, right_calls, _) = CustomDim::new("merge-right", CustomDimBehavior::Equal(false));
    let left = Arc::new(left) as CoreIrValue;
    let right = Arc::new(right) as CoreIrValue;
    let merged = merge_bdims(
        &BatchDim::Custom(Arc::clone(&left)),
        &BatchDim::Custom(Arc::clone(&right)),
        &provider,
    )
    .unwrap();
    let BatchDim::Custom(merged) = merged else {
        panic!("custom dimensions must remain custom");
    };
    assert!(Arc::ptr_eq(&merged, &left));
    assert_eq!(left_calls.load(Ordering::SeqCst), 1);
    assert_eq!(right_calls.load(Ordering::SeqCst), 0);

    let (error_dim, error_calls, _) = CustomDim::new("merge-error", CustomDimBehavior::Error);
    let err = merge_bdims(
        &BatchDim::Custom(Arc::new(error_dim)),
        &BatchDim::NotMapped,
        &provider,
    )
    .unwrap_err();
    assert_eq!(error_calls.load(Ordering::SeqCst), 1);
    assert_eq!(err.source_class(), Some(SourceErrorClass::TypeError));

    let custom_right = BatchDim::Custom(Arc::clone(&right));
    let merged = merge_bdims(&BatchDim::NotMapped, &custom_right, &provider).unwrap();
    let BatchDim::Custom(merged) = merged else {
        panic!("unmapped left must return custom right");
    };
    assert!(Arc::ptr_eq(&merged, &right));

    let mut calls = [0_usize; 3];
    let merged = jax::macros::_src::interpreters::batching::_merge_bdims!(
        {
            calls[0] += 1;
            &BatchDim::NotMapped
        },
        {
            calls[1] += 1;
            &BatchDim::Axis(3)
        },
        {
            calls[2] += 1;
            &provider
        },
    )
    .unwrap();
    assert_eq!(merged, BatchDim::Axis(3));
    assert_eq!(calls, [1; 3]);
}

#[test]
fn vectorized_custom_dim_equality_errors_and_singletons_are_ordered() {
    let expected_value = TensorVal::arc(vec![1], vec![1.0]);
    let params = Arc::new(RwLock::new(IndexMap::new()));
    let bind_count = Arc::new(AtomicUsize::new(0));
    let prim = Primitive::new("vectorized_custom_dim_errors");
    {
        let bind_count = Arc::clone(&bind_count);
        prim.def_impl(Arc::new(move |args, _| {
            bind_count.fetch_add(1, Ordering::SeqCst);
            Ok(Arc::clone(&args[0]))
        }));
    }
    let provider = TestBatchProvider::new(Vec::new());
    let (left, left_calls, left_repr_calls) = CustomDim::new("error", CustomDimBehavior::Error);
    let (right, right_calls, right_repr_calls) =
        CustomDim::new("right", CustomDimBehavior::Equal(true));
    let err = vectorized_batcher(
        &prim,
        None,
        std::slice::from_ref(&expected_value),
        &[
            BatchDim::Custom(Arc::new(left)),
            BatchDim::Custom(Arc::new(right)),
        ],
        &params,
        &provider,
    )
    .unwrap_err();
    assert_eq!(err.source_class(), Some(SourceErrorClass::TypeError));
    assert_eq!(err.to_string(), "custom batch dimension equality failed");
    assert_eq!(left_calls.load(Ordering::SeqCst), 1);
    assert_eq!(right_calls.load(Ordering::SeqCst), 0);
    assert_eq!(left_repr_calls.load(Ordering::SeqCst), 0);
    assert_eq!(right_repr_calls.load(Ordering::SeqCst), 0);
    assert_eq!(bind_count.load(Ordering::SeqCst), 0);

    let (nonreflexive, calls, _) = CustomDim::new("nonreflexive", CustomDimBehavior::NonReflexive);
    let (other, other_calls, _) = CustomDim::new("other", CustomDimBehavior::Equal(true));
    let (out, dims) = vectorized_batcher(
        &prim,
        None,
        std::slice::from_ref(&expected_value),
        &[
            BatchDim::Custom(Arc::new(nonreflexive)),
            BatchDim::Custom(Arc::new(other)),
        ],
        &params,
        &provider,
    )
    .unwrap();
    assert!(Arc::ptr_eq(&out, &expected_value));
    assert_eq!(dims.len(), 1);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(other_calls.load(Ordering::SeqCst), 0);

    let (singleton, singleton_calls, _) = CustomDim::new("singleton", CustomDimBehavior::Error);
    let (out, dims) = vectorized_batcher(
        &prim,
        None,
        std::slice::from_ref(&expected_value),
        &[BatchDim::Custom(Arc::new(singleton))],
        &params,
        &provider,
    )
    .unwrap();
    assert!(Arc::ptr_eq(&out, &expected_value));
    assert_eq!(dims.len(), 1);
    assert_eq!(singleton_calls.load(Ordering::SeqCst), 0);
}

#[test]
fn vectorized_custom_dim_repr_is_deferred_and_fallible() {
    let expected_value = TensorVal::arc(vec![1], vec![1.0]);
    let params = Arc::new(RwLock::new(IndexMap::new()));
    let provider = TestBatchProvider::new(Vec::new());
    let prim = Primitive::new("vectorized_custom_dim_repr");
    let (left, left_calls, left_repr_calls) =
        CustomDim::new("repr_error", CustomDimBehavior::Equal(false));
    let (right, right_calls, right_repr_calls) =
        CustomDim::new("right", CustomDimBehavior::Equal(true));
    let err = vectorized_batcher(
        &prim,
        None,
        std::slice::from_ref(&expected_value),
        &[
            BatchDim::Custom(Arc::new(left)),
            BatchDim::Custom(Arc::new(right)),
        ],
        &params,
        &provider,
    )
    .unwrap_err();
    assert_eq!(err.source_class(), Some(SourceErrorClass::AssertionError));
    assert_eq!(err.to_string(), "<deferred vectorized batch_dims>");
    assert_eq!(left_calls.load(Ordering::SeqCst), 1);
    assert_eq!(right_calls.load(Ordering::SeqCst), 0);
    assert_eq!(left_repr_calls.load(Ordering::SeqCst), 0);
    assert_eq!(right_repr_calls.load(Ordering::SeqCst), 0);
    let render_error = try_vectorized_batcher_error_message(&err, &provider).unwrap_err();
    assert_eq!(render_error.class(), SourceErrorClass::TypeError);
    assert_eq!(render_error.message(), "custom batch dimension repr failed");
    assert_eq!(left_repr_calls.load(Ordering::SeqCst), 1);
    assert_eq!(right_repr_calls.load(Ordering::SeqCst), 0);
}

#[test]
fn expand_dims_batcher_matches_source_unpacking_and_macro() {
    let prim = Primitive::new("expand_dims_batcher_test");
    prim.def_impl(Arc::new(|args, _| Ok(Arc::clone(&args[0]))));
    let params = JaxprParams::default();
    let x = TensorVal::arc(vec![2], vec![1.0, 2.0]);
    let y = TensorVal::arc(vec![3], vec![3.0, 4.0, 5.0]);
    let provider = TestBatchProvider::new(Vec::new());

    let empty = expand_dims_batcher(
        &prim,
        None,
        std::slice::from_ref(&x),
        &[BatchDim::NotMapped],
        &params,
        &provider,
    )
    .unwrap_err();
    assert_eq!(empty.source_class(), Some(SourceErrorClass::ValueError));
    assert_eq!(
        empty.to_string(),
        "not enough values to unpack (expected 1, got 0)"
    );

    let multiple = expand_dims_batcher(
        &prim,
        None,
        &[Arc::clone(&x), Arc::clone(&y)],
        &[BatchDim::Axis(0), BatchDim::Axis(0)],
        &params,
        &provider,
    )
    .unwrap_err();
    assert_eq!(multiple.source_class(), Some(SourceErrorClass::ValueError));
    assert_eq!(
        multiple.to_string(),
        "too many values to unpack (expected 1)"
    );

    // The source set comprehension consumes every mapped argument before its
    // one-element unpack, so this provider error wins over the size mismatch.
    let late = TestBatchProvider::new(Vec::new()).fail_typeof_after(1);
    let late_error = expand_dims_batcher(
        &prim,
        None,
        &[Arc::clone(&x), Arc::clone(&y)],
        &[BatchDim::Axis(0), BatchDim::Axis(0)],
        &params,
        &late,
    )
    .unwrap_err();
    assert_eq!(
        late_error.source_class(),
        Some(SourceErrorClass::RuntimeError)
    );
    assert_eq!(late_error.to_string(), "late shape provider failure");

    let invalid_axis = expand_dims_batcher(
        &prim,
        None,
        std::slice::from_ref(&x),
        &[BatchDim::Axis(2)],
        &params,
        &provider,
    )
    .unwrap_err();
    assert_eq!(
        invalid_axis.source_class(),
        Some(SourceErrorClass::IndexError)
    );
    assert_eq!(invalid_axis.to_string(), "tuple index out of range");

    let overflow_axis = expand_dims_batcher(
        &prim,
        None,
        std::slice::from_ref(&x),
        &[BatchDim::Axis(usize::MAX)],
        &params,
        &provider,
    )
    .unwrap_err();
    assert_eq!(
        overflow_axis.source_class(),
        Some(SourceErrorClass::IndexError)
    );
    assert_eq!(
        overflow_axis.to_string(),
        "cannot fit 'int' into an index-sized integer"
    );

    let (direct, direct_dims) = expand_dims_batcher(
        &prim,
        None,
        std::slice::from_ref(&x),
        &[BatchDim::Axis(0)],
        &params,
        &provider,
    )
    .unwrap();
    let (macro_out, macro_dims) = jax::macros::_src::interpreters::batching::expand_dims_batcher!(
        &prim,
        None,
        std::slice::from_ref(&x),
        &[BatchDim::Axis(0)],
        &params,
        &provider,
    )
    .unwrap();
    assert!(Arc::ptr_eq(&direct, &x));
    assert!(Arc::ptr_eq(&macro_out, &direct));
    assert_eq!(direct_dims, vec![BatchDim::Axis(0)]);
    assert_eq!(macro_dims, direct_dims);
}

#[test]
fn vectorized_broadcasting_and_reducer_batchers_work() {
    let (neg_p, add_p, mul_p, reduce_sum_p, prov) = setup_batch_prims();
    let axis_data = AxisData::new(Some("batch".to_owned()), 2, None, None);

    // x: shape [2, 3], bdim = 0 (2 examples of len 3)
    // y: shape [3, 2], bdim = 1 (2 examples of len 3, transposed!)
    // c: shape [], bdim = NotMapped (scalar 10.0)
    let x = TensorVal::arc(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let y = TensorVal::arc(vec![3, 2], vec![10.0, 100.0, 20.0, 200.0, 30.0, 300.0]);
    let c = TensorVal::arc(vec![], vec![1.0]);

    let (outs, out_dims) = batch_subtrace(
        |trace, args| {
            let neg_x = batch_process_primitive(
                trace,
                &PrimitiveRef::from(&neg_p),
                std::slice::from_ref(&args[0]),
                &JaxprParams::default(),
                &prov,
            )?
            .pop()
            .unwrap();
            let mul_xy = batch_process_primitive(
                trace,
                &PrimitiveRef::from(&mul_p),
                &[neg_x, Arc::clone(&args[1])],
                &JaxprParams::default(),
                &prov,
            )?
            .pop()
            .unwrap();
            let plus_c = batch_process_primitive(
                trace,
                &PrimitiveRef::from(&add_p),
                &[mul_xy, Arc::clone(&args[2])],
                &JaxprParams::default(),
                &prov,
            )?
            .pop()
            .unwrap();
            let mut r_params = IndexMap::new();
            r_params.insert("axes".to_owned(), Arc::new(vec![0_usize]) as CoreIrValue);
            let sum = batch_process_primitive(
                trace,
                &PrimitiveRef::from(&reduce_sum_p),
                &[plus_c],
                &Arc::new(RwLock::new(r_params)),
                &prov,
            )?;
            Ok(sum)
        },
        None,
        TraceTag::new(),
        axis_data,
        &[BatchDim::Axis(0), BatchDim::Axis(1), BatchDim::NotMapped],
        &[x, y, c],
        &prov,
    )
    .unwrap();

    assert_eq!(out_dims, vec![BatchDim::Axis(0)]);
    let res = tensor_ref(&outs[0]);
    // Ex 0: sum([-(1*10)+1, -(2*20)+1, -(3*30)+1]) = -9 - 39 - 89 = -137
    // Ex 1: sum([-(4*100)+1, -(5*200)+1, -(6*300)+1]) = -399 - 999 - 1799 = -3197
    assert_eq!(res.shape, vec![2]);
    assert_eq!(res.data, vec![-137.0, -3197.0]);
}

#[test]
fn add_batched_and_axis_utilities_work() {
    let (_neg_p, _add_p, _mul_p, _reduce_sum_p, prov) = setup_batch_prims();
    let axis_data = AxisData::new(Some("i".to_owned()), 2, None, None);

    // Test add_jaxvals_p across (Axis(1), NotMapped) -> broadcasts y at axis 1 and adds.
    let x = TensorVal::arc(vec![3, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let y = TensorVal::arc(vec![3], vec![10.0, 20.0, 30.0]);
    let (outs, dims) = batch_subtrace(
        |trace, args| {
            batch_process_primitive(
                trace,
                &PrimitiveRef::from(ad_util::add_jaxvals_p()),
                args,
                &JaxprParams::default(),
                &prov,
            )
        },
        None,
        TraceTag::new(),
        axis_data.clone(),
        &[BatchDim::Axis(1), BatchDim::NotMapped],
        &[x.clone(), y],
        &prov,
    )
    .unwrap();
    assert_eq!(dims, vec![BatchDim::Axis(1)]);
    assert_eq!(
        tensor_ref(&outs[0]).data,
        vec![11.0, 12.0, 23.0, 24.0, 35.0, 36.0]
    );

    // matchaxis: NotMapped -> Axis(1) broadcasts, Axis(1) -> Axis(0) moves, Axis(0) -> NotMapped with sum_match sums
    let v = TensorVal::arc(vec![3], vec![1.0, 2.0, 3.0]);
    let b = matchaxis(
        None,
        &axis_data,
        &BatchDim::NotMapped,
        &OutAxisDest::Axis(1),
        v,
        false,
        &prov,
    )
    .unwrap();
    assert_eq!(tensor_ref(&b).shape, vec![3, 2]);
    assert_eq!(tensor_ref(&b).data, vec![1.0, 1.0, 2.0, 2.0, 3.0, 3.0]);

    let moved = matchaxis(
        None,
        &axis_data,
        &BatchDim::Axis(1),
        &OutAxisDest::Axis(0),
        b,
        false,
        &prov,
    )
    .unwrap();
    assert_eq!(tensor_ref(&moved).shape, vec![2, 3]);
    assert_eq!(tensor_ref(&moved).data, vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);

    let summed = matchaxis(
        None,
        &axis_data,
        &BatchDim::Axis(0),
        &OutAxisDest::NotMapped,
        Arc::clone(&moved),
        true,
        &prov,
    )
    .unwrap();
    assert_eq!(tensor_ref(&summed).shape, vec![3]);
    assert_eq!(tensor_ref(&summed).data, vec![2.0, 4.0, 6.0]);

    // Named axis error when sum_match=false and mapped output requested as unmapped
    let err = matchaxis(
        None,
        &axis_data,
        &BatchDim::Axis(0),
        &OutAxisDest::NotMapped,
        moved.clone(),
        false,
        &prov,
    )
    .unwrap_err();
    assert!(err.to_string().contains("axis_name=i"));

    // Unnamed axis triggers SpecMatchError text
    let anon_axis = AxisData::new(None, 2, None, None);
    let err2 = matchaxis(
        None,
        &anon_axis,
        &BatchDim::Axis(0),
        &OutAxisDest::NotMapped,
        x.clone(),
        false,
        &prov,
    )
    .unwrap_err();
    assert!(err2.to_string().contains("SpecMatchError"));

    // bdim_at_front + merge_bdims + matchaxis_symzeros
    // Provider-aware merge preserves source equality ordering.
    let front = bdim_at_front(None, x, &BatchDim::Axis(1), 2, None, &prov).unwrap();
    assert_eq!(tensor_ref(&front).shape, vec![2, 3]);
    assert_eq!(
        merge_bdims(&BatchDim::NotMapped, &BatchDim::Axis(2), &prov).unwrap(),
        BatchDim::Axis(2)
    );
    let z = Arc::new(Zero::new(AbstractValueRef::new(TensorAval {
        shape: vec![2, 3],
    }))) as CoreIrValue;
    let z_moved = matchaxis_symzeros(
        None,
        &axis_data,
        &BatchDim::Axis(0),
        &OutAxisDest::Axis(1),
        z,
        false,
        &prov,
    )
    .unwrap();
    let z_unwrapped = (&*z_moved as &dyn Any).downcast_ref::<Zero>().unwrap();
    assert_eq!(aval_shape(&z_unwrapped.aval), vec![3, 2]);
    let sz = Arc::new(SymbolicZero::new(AbstractValueRef::new(TensorAval {
        shape: vec![3],
    }))) as CoreIrValue;
    let sz_b = matchaxis_symzeros(
        None,
        &axis_data,
        &BatchDim::NotMapped,
        &OutAxisDest::Axis(1),
        sz,
        false,
        &prov,
    )
    .unwrap();
    assert_eq!(
        aval_shape(
            &(&*sz_b as &dyn Any)
                .downcast_ref::<SymbolicZero>()
                .unwrap()
                .aval
        ),
        vec![3, 2]
    );

    let sm = SpecMatchError::new(Some(0), BatchDim::Axis(0), OutAxisDest::NotMapped);
    assert!(sm.to_string().contains("leaf_idx=Some(0)"));
}

#[test]
fn vmappable_registry_and_batch_jaxpr_work() {
    let (_neg_p, _add_p, mul_p, reduce_sum_p, prov) = setup_batch_prims();

    ensure_custom_vmappable();

    let cv = Arc::new(CustomVmappable(TensorVal::arc(vec![2], vec![3.0, 4.0]))) as CoreIrValue;
    assert!(is_vmappable(&cv));

    // flatten_fun_for_vmap treats CustomVmappable as a leaf
    let wf_cb: WrappedCallable = Arc::new(|args, _| Ok(Arc::clone(&args[0])));
    let wf = wrap_init(
        "id",
        wf_cb,
        None,
        DebugInfo::new("vmap", "id", None, ResultPaths::Unknown),
    );
    let in_val = Arc::new(RustTreeTuple(vec![
        Arc::new(RustTreeTuple(vec![cv.clone()])),
        Arc::new(RustTreeDict::default()),
    ])) as CoreIrValue;
    let (flat_in, in_tree) = tree_flatten(&in_val, Some(&is_vmappable)).unwrap();
    let (wf_vmap, out_tree_thunk) =
        jax::macros::_src::interpreters::batching::flatten_fun_for_vmap!(&wf, in_tree);
    let flat_out = wf_vmap.call_wrapped(&flat_in, &IndexMap::new()).unwrap();
    let leaves = flat_out.downcast_ref::<JaxprTuple>().unwrap().items();
    assert_eq!(leaves.len(), 1);
    assert!(is_vmappable(&leaves[0]));
    assert!(out_tree_thunk().is_ok());

    // Build closed Jaxpr: f(x: [3], y: [3]) = reduce_sum(mul(x, y), axes=[0])
    let v_aval = AbstractValueRef::new(TensorAval { shape: vec![3] });
    let x = Var::new(v_aval.clone());
    let y = Var::new(v_aval);
    let prod = Var::new(AbstractValueRef::new(TensorAval { shape: vec![3] }));
    let sum_v = Var::new(AbstractValueRef::new(TensorAval { shape: vec![] }));
    let mut red_params = IndexMap::new();
    red_params.insert("axes".to_owned(), Arc::new(vec![0_usize]) as CoreIrValue);
    let ctx = JaxprEqnContext::new(&EmptyCtxProvider).unwrap();
    let closed_jx = Jaxpr::new_normal(
        &EmptyCtxProvider,
        Vec::new(),
        vec![x.clone(), y.clone()],
        vec![Atom::Var(sum_v.clone())],
        vec![
            new_jaxpr_eqn(
                vec![Atom::Var(x), Atom::Var(y)],
                vec![prod.clone()],
                PrimitiveRef::from(&mul_p),
                JaxprParams::default(),
                Effects::new(),
                Some(new_source_info()),
                ctx.clone(),
            ),
            new_jaxpr_eqn(
                vec![Atom::Var(prod)],
                vec![sum_v],
                PrimitiveRef::from(&reduce_sum_p),
                Arc::new(RwLock::new(red_params)),
                Effects::new(),
                Some(new_source_info()),
                ctx,
            ),
        ],
        Effects::new(),
        Some(DebugInfo::new(
            "vmap",
            "dot",
            Some(vec!["x".to_owned(), "y".to_owned()]),
            ResultPaths::known(["out"]),
        )),
        false,
        None,
    )
    .unwrap();

    let axis_data = AxisData::new(Some("b".to_owned()), 2, None, None);
    // x batched at axis 0 ([2, 3]), y unbatched ([3]) -> output batched ([2])
    let (batched_jx, out_batched) = jax::macros::_src::interpreters::batching::batch_jaxpr!(
        &closed_jx,
        &axis_data,
        &[true, false],
        &[true],
        &prov
    )
    .unwrap();
    assert_eq!(out_batched, vec![true]);

    let bx = TensorVal::arc(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let by = TensorVal::arc(vec![3], vec![10.0, 20.0, 30.0]);
    let eval_res = eval_jaxpr(
        &batched_jx,
        &batched_jx.consts().read().unwrap().clone(),
        &[bx.clone(), by.clone()],
        true,
        &mut EvalBridge(&prov),
    )
    .unwrap();
    assert_eq!(tensor_ref(&eval_res[0]).shape, vec![2]);
    // row 0: 1*10 + 2*20 + 3*30 = 140; row 1: 4*10 + 5*20 + 6*30 = 320
    assert_eq!(tensor_ref(&eval_res[0]).data, vec![140.0, 320.0]);

    // batch_jaxpr2 preserves inferred axis (say out axis 1 if we put axis 1 input)
    let (batched2_jx, out_dims2) = batch_jaxpr2(
        &closed_jx,
        &axis_data,
        &[BatchDim::Axis(1), BatchDim::NotMapped],
        &prov,
    )
    .unwrap();
    assert_eq!(out_dims2, vec![BatchDim::Axis(0)]);
    let bx_t = TensorVal::arc(vec![3, 2], vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    let eval_res2 = eval_jaxpr(
        &batched2_jx,
        &batched2_jx.consts().read().unwrap().clone(),
        &[bx_t, by],
        true,
        &mut EvalBridge(&prov),
    )
    .unwrap();
    assert_eq!(tensor_ref(&eval_res2[0]).data, vec![140.0, 320.0]);

    // Ensure macro batch_jaxpr_axes also compiles & runs
    let _ = jax::macros::_src::interpreters::batching::batch_jaxpr_axes!(
        &closed_jx,
        &axis_data,
        &[BatchDim::Axis(0), BatchDim::NotMapped],
        &[OutAxisDest::Axis(0)],
        &prov
    )
    .unwrap();
}

#[test]
fn to_elt_dispatches_registered_handlers_with_the_raw_spec() {
    ensure_custom_vmappable();
    let prov = TestBatchProvider::new(Vec::new());
    let trace = BatchTrace::new(
        None,
        TraceTag::new(),
        AxisData::new(Some("i".to_owned()), 2, None, None),
    );
    let custom = Arc::new(CustomVmappable(TensorVal::arc(vec![2], vec![3.0, 4.0]))) as CoreIrValue;

    let unmapped = to_elt(&trace, &custom, None, &prov).unwrap();
    assert!((&*unmapped as &dyn Any).is::<TensorVal>());

    // The handler receives the raw axis; probing the custom value's own aval
    // (which has none) must not happen on this path.
    let mapped = to_elt(&trace, &custom, Some(0), &prov).unwrap();
    let bt = (&*mapped as &dyn Any)
        .downcast_ref::<BatchTracer>()
        .expect("handler result");
    assert_eq!(bt.batch_dim(), &BatchDim::Axis(0));
}

#[test]
fn matchaxis_uses_source_diagnostics() {
    let prov = TestBatchProvider::new(Vec::new());
    let axis_data = AxisData::new(Some("i".to_owned()), 2, None, None);
    let x = TensorVal::arc(vec![2], vec![1.0, 2.0]);

    let err = matchaxis(
        None,
        &axis_data,
        &BatchDim::Axis(0),
        &OutAxisDest::NotMapped,
        x,
        false,
        &prov,
    )
    .unwrap_err();
    assert_eq!(
        err.to_string(),
        "vmap has mapped output (axis_name=i) but out_axes is None"
    );

    let anon = AxisData::new(None, 2, None, None);
    let err = matchaxis(
        None,
        &anon,
        &BatchDim::Axis(0),
        &OutAxisDest::NotMapped,
        TensorVal::arc(vec![2], vec![1.0, 2.0]),
        false,
        &prov,
    )
    .unwrap_err();
    match err {
        CoreIrError::Source(source) => {
            assert_eq!(source.class(), SourceErrorClass::SpecMatchError);
            assert!(source.message().contains("leaf_idx=None"));
        }
        other => panic!("unexpected error {other:?}"),
    }
}

#[test]
fn matchaxis_wraps_non_jax_outputs_with_the_source_type_error() {
    let prov = TestBatchProvider::new(Vec::new());
    let axis_data = AxisData::new(Some("i".to_owned()), 2, None, None);
    let not_jax = Arc::new(7_u8) as CoreIrValue;
    let err = matchaxis(
        None,
        &axis_data,
        &BatchDim::NotMapped,
        &OutAxisDest::Axis(0),
        not_jax,
        false,
        &prov,
    )
    .unwrap_err();
    match err {
        CoreIrError::Source(source) => {
            assert_eq!(source.class(), SourceErrorClass::TypeError);
            assert_eq!(
                source.message(),
                "Output from batched function <batched output> with type <class 'object'> is not a \
                 valid JAX type"
            );
            assert!(source.cause().is_some());
        }
        other => panic!("unexpected error {other:?}"),
    }
}

#[test]
fn batch_trace_stage_value_delegates_to_its_parent() {
    let prov = TestBatchProvider::new(Vec::new());
    let dyn_trace = DynamicJaxprTrace::new(None, None, false, false);
    let dyn_val: CoreIrValue = Arc::new(dyn_trace);
    let trace = BatchTrace::new(
        Some(dyn_val),
        TraceTag::new(),
        AxisData::new(Some("i".to_owned()), 2, None, None),
    );

    let staged = trace
        .owner()
        .stage_value(TensorVal::arc(vec![3], vec![1.0, 2.0, 3.0]), &prov)
        .unwrap();
    assert!((&*staged as &dyn Any).is::<DynamicJaxprTracer>());

    // Values of this very trace pass through unchanged.
    let tracer = BatchTracer::new(
        &trace,
        TensorVal::arc(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        BatchDim::Axis(0),
        None,
        &prov,
    )
    .unwrap();
    let tracer_val: CoreIrValue = Arc::new(tracer);
    let passed = trace
        .owner()
        .stage_value(Arc::clone(&tracer_val), &prov)
        .unwrap();
    assert!(Arc::ptr_eq(&passed, &tracer_val));
}

#[test]
fn remediation_errors_include_the_source_references() {
    let shared = shared_cotangent_error("f").to_string();
    assert!(shared.contains("Summing that left cotangent over the batch would count the"));
    assert!(shared.contains("generic_batching=True"));
    assert!(shared.contains(
        "https://docs.jax.dev/en/latest/301/custom-derivatives.html#jax-301-vmap-shared-outputs"
    ));

    let refs = ref_accum_error("g").to_string();
    assert!(refs.contains("with_refs method"));
    assert!(refs.contains("jax.ad.GradValue()"));
    assert!(refs.contains(
        "https://docs.jax.dev/en/latest/301/custom-derivatives.html#jax-301-vmap-ref-accums"
    ));
}

#[test]
fn batch_jaxpr_stages_add_jaxvals_through_the_parent_trace() {
    let (_neg_p, _add_p, _mul_p, _reduce_sum_p, prov) = setup_batch_prims();
    let v_aval = AbstractValueRef::new(TensorAval { shape: vec![3] });
    let x = Var::new(v_aval.clone());
    let y = Var::new(v_aval.clone());
    let out = Var::new(v_aval);
    let ctx = JaxprEqnContext::new(&EmptyCtxProvider).unwrap();
    let closed_jx = Jaxpr::new_normal(
        &EmptyCtxProvider,
        Vec::new(),
        vec![x.clone(), y.clone()],
        vec![Atom::Var(out.clone())],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(x), Atom::Var(y)],
            vec![out],
            PrimitiveRef::from(ad_util::add_jaxvals_p()),
            JaxprParams::default(),
            Effects::new(),
            Some(new_source_info()),
            ctx,
        )],
        Effects::new(),
        Some(DebugInfo::new("vmap", "add", None, ResultPaths::Unknown)),
        false,
        None,
    )
    .unwrap();

    let axis_data = AxisData::new(Some("b".to_owned()), 2, None, None);
    let (batched_jx, out_batched) =
        batch_jaxpr(&closed_jx, &axis_data, &[true, false], &[true], &prov).unwrap();
    assert_eq!(out_batched, vec![true]);

    let bx = TensorVal::arc(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let by = TensorVal::arc(vec![3], vec![10.0, 20.0, 30.0]);
    let eval_res = eval_jaxpr(
        &batched_jx,
        &batched_jx.consts().read().unwrap().clone(),
        &[bx, by],
        true,
        &mut EvalBridge(&prov),
    )
    .unwrap();
    assert_eq!(tensor_ref(&eval_res[0]).shape, vec![2, 3]);
    assert_eq!(
        tensor_ref(&eval_res[0]).data,
        vec![11.0, 22.0, 33.0, 14.0, 25.0, 36.0]
    );
}

/// Axis-size host type used to exercise the `make_iota` handler registry.
#[derive(Clone, Debug)]
struct CustomAxisSize(usize);

static REGISTER_CUSTOM_AXIS_SIZE: Once = Once::new();

fn ensure_custom_axis_size(prov: &TestBatchProvider) {
    let _ = prov;
    REGISTER_CUSTOM_AXIS_SIZE.call_once(|| {
        register_vmappable(
            TypeId::of::<CustomAxisSize>(),
            TypeId::of::<CustomAxisSize>(),
            TypeId::of::<CustomAxisSize>(),
            Arc::new(|cont, prov, trace, val, spec| cont(prov, trace, val, spec)),
            Arc::new(|cont, prov, trace, ax_sz, sum_match, idx, val, dest| {
                let elt = cont(prov, trace, ax_sz, sum_match, idx, val, dest)?;
                Ok(elt)
            }),
            Some(Arc::new(|_prov, axis_size| {
                let size = (&**axis_size as &dyn Any)
                    .downcast_ref::<CustomAxisSize>()
                    .expect("axis size type");
                Ok(Arc::new(size.0 * 2) as CoreIrValue)
            })),
        );
    });
}

#[test]
fn make_iota_uses_registered_handlers_and_reports_the_missing_provider() {
    let prov = TestBatchProvider::new(Vec::new());
    ensure_custom_axis_size(&prov);
    let axis_size: CoreIrValue = Arc::new(CustomAxisSize(4));
    let iota = make_iota(&axis_size, &prov).unwrap();
    assert_eq!(*iota.downcast_ref::<usize>().unwrap(), 8);

    // `lax.iota` is unported: unmatched axis-size types report the provider.
    let unmatched: CoreIrValue = Arc::new("four".to_owned());
    match make_iota(&unmatched, &prov).unwrap_err() {
        CoreIrError::UnsupportedProvider { operation } => assert_eq!(operation, "lax.iota"),
        other => panic!("unexpected error {other:?}"),
    }
}

#[test]
fn unregister_vmappable_keeps_the_registration() {
    ensure_custom_vmappable();
    let custom = Arc::new(CustomVmappable(TensorVal::arc(vec![2], vec![1.0, 2.0]))) as CoreIrValue;
    assert!(is_vmappable(&custom));
    unregister_vmappable(TypeId::of::<CustomVmappable>());
    assert!(is_vmappable(&custom));
}

#[test]
fn vmappable_registration_macros_share_once_evaluation_and_lookup() {
    let mut calls = [0_usize; 6];
    jax::macros::_src::interpreters::batching::register_vmappable!(
        {
            calls[0] += 1;
            TypeId::of::<MacroVmappable>()
        },
        {
            calls[1] += 1;
            TypeId::of::<MacroVmappable>()
        },
        {
            calls[2] += 1;
            TypeId::of::<usize>()
        },
        {
            calls[3] += 1;
            Arc::new(|_cont, _prov, _trace, val, _spec| Ok(Arc::clone(val)))
        },
        {
            calls[4] += 1;
            Arc::new(|_cont, _prov, _trace, _axis_size, _sum_match, _idx, val, _dest| Ok(val))
        },
        {
            calls[5] += 1;
            None
        },
    );
    assert_eq!(calls, [1; 6]);
    let value = Arc::new(MacroVmappable) as CoreIrValue;
    assert!(jax::macros::_src::interpreters::batching::is_vmappable!(
        &value
    ));
    jax::macros::_src::interpreters::batching::unregister_vmappable!(TypeId::of::<MacroVmappable>());
    assert!(is_vmappable(&value));
}

#[test]
fn batch_subtrace_2_returns_output_batch_dims() {
    let prov = TestBatchProvider::new(Vec::new());
    let axis_data = AxisData::new(Some("i".to_owned()), 2, None, None);
    let x = TensorVal::arc(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let (outs, dims) = batch_subtrace_2(
        |_trace, args| Ok(vec![Arc::clone(&args[0])]),
        None,
        TraceTag::new(),
        axis_data,
        &[BatchDim::Axis(0)],
        &[x],
        &prov,
    )
    .unwrap();
    assert_eq!(dims, vec![BatchDim::Axis(0)]);
    // The returned values are the unwrapped batch values, not the mapped avals.
    assert_eq!(tensor_ref(&outs[0]).shape, vec![2, 3]);
}

#[test]
fn batch_round_trips_values_with_map_specs() {
    let (neg_p, _add_p, _mul_p, _reduce_sum_p, prov) = setup_batch_prims();
    let axis_data = AxisData::new(Some("batch".to_owned()), 3, None, None);
    let x = TensorVal::arc(vec![3], vec![1.0, -2.0, 3.5]);

    let (outs, out_dims) = batch(
        |trace, args| {
            let neg = batch_process_primitive(
                trace,
                &PrimitiveRef::from(&neg_p),
                std::slice::from_ref(&args[0]),
                &JaxprParams::default(),
                &prov,
            )?
            .pop()
            .unwrap();
            Ok(vec![neg])
        },
        None,
        TraceTag::new(),
        axis_data.clone(),
        &[Some(0)],
        &[x],
        &[OutAxisDest::Infer],
        false,
        &prov,
    )
    .unwrap();
    assert_eq!(outs.len(), 1);
    assert_eq!(out_dims, vec![OutAxisDest::Axis(0)]);
    assert_eq!(tensor_ref(&outs[0]).shape, vec![3]);
    assert_eq!(tensor_ref(&outs[0]).data, vec![-1.0, 2.0, -3.5]);

    // Unmapped input stays a constant inside the trace; an unmapped output
    // destination suppresses the batch axis entirely.
    let (outs, out_dims) = batch(
        |_trace, args| Ok(vec![Arc::clone(&args[0])]),
        None,
        TraceTag::new(),
        axis_data.clone(),
        &[None],
        &[TensorVal::arc(vec![], vec![2.0])],
        &[OutAxisDest::NotMapped],
        false,
        &prov,
    )
    .unwrap();
    assert_eq!(out_dims, vec![OutAxisDest::NotMapped]);
    assert_eq!(tensor_ref(&outs[0]).shape, Vec::<usize>::new());
    assert_eq!(tensor_ref(&outs[0]).data, vec![2.0]);

    // Axis destination mismatches propagate the source SpecMatchError.
    let err = batch(
        |trace, _args| {
            let neg = batch_process_primitive(
                trace,
                &PrimitiveRef::from(&neg_p),
                &[TensorVal::arc(vec![3], vec![0.0, 0.0, 0.0])],
                &JaxprParams::default(),
                &prov,
            )?
            .pop()
            .unwrap();
            Ok(vec![neg])
        },
        None,
        TraceTag::new(),
        axis_data,
        &[],
        &[],
        &[OutAxisDest::Axis(3)],
        false,
        &prov,
    )
    .unwrap_err();
    assert_eq!(err.source_class(), Some(SourceErrorClass::ValueError));
}

#[test]
fn remat_vmap_rule_batches_the_inner_jaxpr() {
    use jax::_src::ad_checkpoint::{install_remat_vmap_rule, remat_p};

    install_remat_vmap_rule();
    let (neg_p, _add_p, _mul_p, _reduce_sum_p, prov) = setup_batch_prims();
    let x = Var::new(AbstractValueRef::new(TensorAval { shape: vec![3] }));
    let y = Var::new(AbstractValueRef::new(TensorAval { shape: vec![3] }));
    let jaxpr = Jaxpr::new_normal(
        &EmptyCtxProvider,
        vec![],
        vec![x.clone()],
        vec![Atom::Var(y.clone())],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(x)],
            vec![y],
            PrimitiveRef::from(&neg_p),
            JaxprParams::default(),
            Effects::new(),
            Some(new_source_info()),
            JaxprEqnContext::new(&EmptyCtxProvider).unwrap(),
        )],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let mut params = IndexMap::new();
    params.insert("jaxpr".to_owned(), Arc::new(jaxpr) as CoreIrValue);
    params.insert("prevent_cse".to_owned(), Arc::new(true) as CoreIrValue);
    let params = Arc::new(RwLock::new(params));

    let axis_data = AxisData::new(Some("batch".to_owned()), 2, None, None);
    let input = TensorVal::arc(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let (outs, out_dims) = batch_subtrace(
        |trace, args| {
            let parent: CoreIrValue = Arc::new(trace.clone());
            let out = jax::_src::interpreters::batching::bind_batch_primitive_with_parent(
                Some(&parent),
                remat_p(),
                &[Arc::clone(&args[0])],
                &params,
                &prov,
            )?;
            jax::_src::interpreters::batching::unpack_multi_values(&out)
        },
        None,
        TraceTag::new(),
        axis_data,
        &[BatchDim::Axis(0)],
        &[input],
        &prov,
    )
    .unwrap();
    assert_eq!(out_dims, vec![BatchDim::Axis(0)]);
    let host = tensor_ref(&outs[0]);
    assert_eq!(host.shape, vec![2, 3]);
    assert_eq!(host.data, vec![-1.0, -2.0, -3.0, -4.0, -5.0, -6.0]);
}
