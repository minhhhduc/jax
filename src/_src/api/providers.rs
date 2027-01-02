use super::*;

use crate::_src::literals::{TypedComplex, TypedFloat, TypedInt, is_typed_scalar};

// ---------------------------------------------------------------------------
// Internal interpreter providers and standard lax AD/batching rules
// ---------------------------------------------------------------------------

/// `ShapedArray` wrapper supplying `to_ct_aval` for reverse-mode cotangents on
/// unsharded arrays without modifying `src/_src/core.rs`.
#[derive(Clone, Debug)]
pub(super) struct AdShapedAval(pub(super) ShapedArray);

impl AbstractValue for AdShapedAval {
    fn concrete_type_id(&self) -> Option<TypeId> {
        Some(TypeId::of::<AdShapedAval>())
    }

    fn concrete_type_name(&self) -> &'static str {
        AbstractValue::concrete_type_name(&self.0)
    }

    fn to_tangent_aval(&self) -> Result<AbstractValueRef, CoreIrError> {
        Ok(AbstractValueRef::new(AdShapedAval(self.0.tangent_aval())))
    }

    fn to_ct_aval(&self) -> Result<AbstractValueRef, CoreIrError> {
        Ok(AbstractValueRef::new(AdShapedAval(self.0.tangent_aval())))
    }

    fn comparison(&self) -> Option<AvalComparison> {
        AbstractValue::comparison(&self.0)
    }

    fn weak_type(&self) -> Option<bool> {
        AbstractValue::weak_type(&self.0)
    }

    fn source_repr(&self) -> Result<String, SourceError> {
        AbstractValue::source_repr(&self.0)
    }

    fn str_short(&self, short_dtypes: bool, mesh_axis_types: bool) -> Result<String, SourceError> {
        AbstractValue::str_short(&self.0, short_dtypes, mesh_axis_types)
    }
}

fn upgrade_aval_for_ct(aval: &AbstractValueRef) -> AbstractValueRef {
    if let Ok(shaped) = aval_to_shaped(aval) {
        AbstractValueRef::new(AdShapedAval(shaped))
    } else {
        aval.clone()
    }
}

pub(super) fn run_backward_pass(
    jaxpr: &Jaxpr,
    consts: &[CoreIrValue],
    primals_in: &[CoreIrValue],
    cts_in: &[CoreIrValue],
    provider: &dyn AdProvider,
) -> Result<(Vec<CoreIrValue>, IndexMap<String, CoreIrValue>), CoreIrError> {
    let active_trace = find_active_dynamic_trace(primals_in)
        .or_else(|| find_active_dynamic_trace(cts_in))
        .or_else(|| find_active_dynamic_trace(consts));
    let _trace_guard = push_active_dynamic_trace(active_trace);

    let mut wrapped_primals = Vec::with_capacity(primals_in.len());
    let mut is_accum = Vec::with_capacity(primals_in.len());
    for x in primals_in {
        if let Some(up) = (&**x as &dyn Any).downcast_ref::<UndefinedPrimal>() {
            let ct_aval = upgrade_aval_for_ct(&up.aval);
            let acc = ad::GradAccum::val(ct_aval, None, provider)?;
            wrapped_primals.push(Arc::new(acc) as CoreIrValue);
            is_accum.push(true);
        } else {
            wrapped_primals.push(Arc::clone(x));
            is_accum.push(false);
        }
    }
    let logs = ad::backward_pass3(jaxpr, false, consts, &wrapped_primals, cts_in, provider)
        .map_err(jaxpr_err_to_core)?;
    let mut cts_out = Vec::with_capacity(wrapped_primals.len());
    for (x, was_acc) in wrapped_primals.into_iter().zip(is_accum) {
        if was_acc {
            let acc = (&*x as &dyn Any)
                .downcast_ref::<ad::GradAccum>()
                .expect("was_acc guarantees GradAccum");
            cts_out.push(acc.freeze(provider)?);
        } else {
            let ct_aval = upgrade_aval_for_ct(&ad::typeof_core(provider, &x)?).to_ct_aval()?;
            cts_out.push(Arc::new(Zero::new(ct_aval)) as CoreIrValue);
        }
    }
    Ok((cts_out, logs))
}

pub(super) fn upgrade_jaxpr_vars_for_ct(jaxpr: &Jaxpr) {
    for v in jaxpr.constvars().read().expect("constvars lock").iter() {
        v.set_aval(upgrade_aval_for_ct(&v.aval()));
    }
    for v in jaxpr.invars().read().expect("invars lock").iter() {
        v.set_aval(upgrade_aval_for_ct(&v.aval()));
    }
    for eqn in jaxpr.eqns().read().expect("eqns lock").iter() {
        for v in eqn.outvars().read().expect("outvars lock").iter() {
            v.set_aval(upgrade_aval_for_ct(&v.aval()));
        }
        if eqn.primitive().name().as_deref().ok() == Some("remat") {
            if let Some(sub) = eqn
                .params()
                .read()
                .expect("params lock")
                .get("jaxpr")
                .and_then(|v| v.downcast_ref::<Jaxpr>().cloned())
            {
                upgrade_jaxpr_vars_for_ct(&sub);
            }
        }
    }
}

struct EmptyEqnContextProvider;

impl JaxprEqnContextProvider for EmptyEqnContextProvider {
    fn current_xla_metadata(&self) -> Result<Option<Vec<(String, CoreIrValue)>>, SourceError> {
        Ok(None)
    }

    fn jaxpr_eqn_ctx_values(&self) -> Result<Vec<CoreIrValue>, SourceError> {
        Ok(Vec::new())
    }
}

/// Value provider for dynamic tracing over [`DynamicJaxprTracer`] and concrete
/// array values.
pub(super) struct ApiPartialEvalValueProvider;

impl PartialEvalValueProvider for ApiPartialEvalValueProvider {
    fn typeof_val(&self, val: &CoreIrValue) -> Result<AbstractValueRef, CoreIrError> {
        if let Some(tracer) = val.downcast_ref::<DynamicJaxprTracer>() {
            return Ok(tracer.aval());
        }
        if let Some(array) = val.downcast_ref::<Array>() {
            return Ok(array.aval());
        }
        Ok(AbstractValueRef::new(shaped_array_of_value(val)?))
    }

    fn valid_jaxtype(&self, val: &CoreIrValue) -> bool {
        val.downcast_ref::<DynamicJaxprTracer>().is_some()
            || val.downcast_ref::<Array>().is_some()
            || shaped_array_of_value(val).is_ok()
    }

    fn is_literalable(&self, _val: &CoreIrValue) -> bool {
        false
    }
}

/// Ambient runtime used when staging primitives into a [`DynamicJaxprTrace`].
pub(super) struct ApiPartialEvalRuntime;

impl JaxprConstructionRuntime for ApiPartialEvalRuntime {
    fn enable_checks(&self) -> bool {
        false
    }
}

impl PartialEvalRuntime for ApiPartialEvalRuntime {
    fn current_jaxpr_eqn_context(&self) -> Result<JaxprEqnContext, SourceError> {
        JaxprEqnContext::new(&EmptyEqnContextProvider)
    }
}

fn find_dynamic_trace(
    args: &[CoreIrValue],
) -> Result<Option<TraceRef<DynamicJaxprTrace>>, CoreIrError> {
    let mut found: Option<TraceRef<DynamicJaxprTrace>> = None;
    for arg in args {
        let Some(tracer) = arg.downcast_ref::<DynamicJaxprTracer>() else {
            continue;
        };
        let trace = tracer.trace().clone();
        if !trace.is_valid() {
            return Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::ValueError,
                "Encountered a tracer from an invalidated DynamicJaxprTrace",
            )));
        }
        match &found {
            None => found = Some(trace),
            Some(existing) if existing.same_identity(&trace) => {}
            Some(existing) => {
                // Prefer the inner trace when one trace has the other as an ancestor.
                if trace.owner().parent_trace().is_some()
                    && existing.owner().parent_trace().is_none()
                {
                    found = Some(trace);
                }
            }
        }
    }
    if found.is_none() {
        found = partial_eval::current_active_dynamic_trace();
    }
    Ok(found)
}

/// Stage a primitive into the active [`DynamicJaxprTrace`] if any operand is
/// traced (or a dynamic trace is active). Returns `None` for concrete operands;
/// callers must route those through StableHLO/PJRT.
pub(crate) fn trace_primitive(
    primitive: &PrimitiveRef,
    args: &[CoreIrValue],
    params: JaxprParams,
) -> Result<Option<Vec<CoreIrValue>>, CoreIrError> {
    let Some(trace) = find_dynamic_trace(args)? else {
        return Ok(None);
    };
    let prim = primitive
        .as_primitive()
        .ok_or_else(|| type_error("dynamic tracing requires a concrete Primitive"))?;
    let inputs = args
        .iter()
        .map(|arg| {
            if let Some(tracer) = arg.downcast_ref::<DynamicJaxprTracer>() {
                partial_eval::DynamicJaxprValue::Tracer(tracer.clone())
            } else {
                partial_eval::DynamicJaxprValue::Known(Arc::clone(arg))
            }
        })
        .collect();
    let out = partial_eval::dynamic_default_process_primitive(
        &trace,
        &prim,
        inputs,
        params,
        None,
        &ApiPartialEvalValueProvider,
        &ApiPartialEvalRuntime,
    )?;
    Ok(Some(match out {
        partial_eval::DynamicPrimitiveEvalOutput::Single(tracer) => {
            vec![Arc::new(tracer) as CoreIrValue]
        }
        partial_eval::DynamicPrimitiveEvalOutput::Multiple(tracers) => tracers
            .into_iter()
            .map(|tracer| Arc::new(tracer) as CoreIrValue)
            .collect(),
    }))
}

pub(super) struct ApiJaxprEvalBridge;

impl JaxprEvalProvider for ApiJaxprEvalBridge {
    fn current_name_stack(&self) -> NameStack {
        NameStack::new()
    }

    fn bind_primitive(
        &mut self,
        eqn: &JaxprEqn,
        args: &[CoreIrValue],
        bind_params: JaxprParams,
        _source_info: &SourceInfo,
    ) -> Result<EvalOutput, CoreIrError> {
        let prim = eqn.primitive();
        if prim.name().as_deref().ok() == Some("add_any") {
            return Ok(EvalOutput::Single(
                crate::_src::numpy::lax_numpy::apply(
                    lax::add_p(),
                    args,
                    JaxprParams::default(),
                )?,
            ));
        }
        if prim.name().as_deref().ok() == Some("remat") {
            let sub = bind_params
                .read()
                .expect("remat params lock")
                .get("jaxpr")
                .and_then(|v| v.downcast_ref::<Jaxpr>().cloned())
                .ok_or_else(|| type_error("remat requires a jaxpr parameter"))?;
            let sub_consts = sub.consts().read().expect("sub jaxpr consts lock").clone();
            let _sub_guard = push_active_dynamic_trace(find_active_dynamic_trace(args));
            let outs = core::eval_jaxpr(&sub, &sub_consts, args, false, self)
                .map_err(jaxpr_err_to_core)?;
            return Ok(EvalOutput::Multiple(outs));
        }
        if let Some(staged) = try_stage_broadcast(&prim, args, &bind_params)? {
            return Ok(if prim.multiple_results() {
                EvalOutput::Multiple(staged)
            } else {
                EvalOutput::Single(
                    staged
                        .into_iter()
                        .next()
                        .ok_or_else(|| runtime_error("single-result primitive returned no output"))?,
                )
            });
        }
        let _clear_guard = push_active_dynamic_trace(None);
        if prim.multiple_results() {
            Ok(EvalOutput::Multiple(
                crate::_src::numpy::lax_numpy::apply_multi(&prim, args, bind_params)?,
            ))
        } else {
            Ok(EvalOutput::Single(
                crate::_src::numpy::lax_numpy::apply(&prim, args, bind_params)?,
            ))
        }
    }
}

thread_local! {
    static ACTIVE_BACKWARD_DYNAMIC_TRACE: RefCell<Option<TraceRef<DynamicJaxprTrace>>> =
        const { RefCell::new(None) };
}

pub(super) struct BackwardTraceGuard(Option<TraceRef<DynamicJaxprTrace>>);
impl Drop for BackwardTraceGuard {
    fn drop(&mut self) {
        let prev = self.0.take();
        ACTIVE_BACKWARD_DYNAMIC_TRACE.with(|slot| *slot.borrow_mut() = prev);
    }
}

pub(super) fn push_active_dynamic_trace(trace: Option<TraceRef<DynamicJaxprTrace>>) -> BackwardTraceGuard {
    let prev = ACTIVE_BACKWARD_DYNAMIC_TRACE.with(|slot| {
        let mut slot = slot.borrow_mut();
        let prev = slot.clone();
        *slot = trace;
        prev
    });
    BackwardTraceGuard(prev)
}

fn active_backward_dynamic_trace() -> Option<TraceRef<DynamicJaxprTrace>> {
    ACTIVE_BACKWARD_DYNAMIC_TRACE.with(|slot| slot.borrow().clone())
}

fn try_stage_broadcast(
    primitive: &PrimitiveRef,
    args: &[CoreIrValue],
    params: &JaxprParams,
) -> Result<Option<Vec<CoreIrValue>>, CoreIrError> {
    if primitive.name().as_deref().ok() != Some("broadcast_in_dim") || args.len() != 1 {
        return Ok(None);
    }
    if args[0].downcast_ref::<Array>().is_none() && !is_typed_scalar_value(&args[0]) {
        return Ok(None);
    }
    let Some(trace) = active_backward_dynamic_trace() else {
        return Ok(None);
    };
    let Some(prim) = primitive.as_primitive() else {
        return Ok(None);
    };
    let inputs = vec![partial_eval::DynamicJaxprValue::Known(Arc::clone(&args[0]))];
    let out = match partial_eval::dynamic_default_process_primitive(
        &trace,
        &prim,
        inputs,
        params.clone(),
        None,
        &ApiPartialEvalValueProvider,
        &ApiPartialEvalRuntime,
    )? {
        partial_eval::DynamicPrimitiveEvalOutput::Single(tracer) => {
            vec![Arc::new(tracer) as CoreIrValue]
        }
        partial_eval::DynamicPrimitiveEvalOutput::Multiple(tracers) => tracers
            .into_iter()
            .map(|t| Arc::new(t) as CoreIrValue)
            .collect(),
    };
    Ok(Some(out))
}

pub(super) struct ApiAdProvider;

impl AdUtilProvider for ApiAdProvider {
    fn typeof_val(&self, val: &CoreIrValue) -> Result<AbstractValueRef, CoreIrError> {
        let shaped = shaped_array_of_value(val)?;
        Ok(AbstractValueRef::new(AdShapedAval(shaped)))
    }

    fn valid_jaxtype(&self, val: &CoreIrValue) -> bool {
        ApiPartialEvalValueProvider.valid_jaxtype(val)
    }

    fn bind_add_jaxvals(
        &self,
        x: CoreIrValue,
        y: CoreIrValue,
    ) -> Result<CoreIrValue, CoreIrError> {
        crate::_src::numpy::lax_numpy::apply(
            lax::add_p(),
            &[x, y],
            JaxprParams::default(),
        )
    }
}

impl PartialEvalValueProvider for ApiAdProvider {
    fn typeof_val(&self, val: &CoreIrValue) -> Result<AbstractValueRef, CoreIrError> {
        let shaped = shaped_array_of_value(val)?;
        Ok(AbstractValueRef::new(AdShapedAval(shaped)))
    }

    fn valid_jaxtype(&self, val: &CoreIrValue) -> bool {
        ApiPartialEvalValueProvider.valid_jaxtype(val)
    }

    fn is_literalable(&self, _val: &CoreIrValue) -> bool {
        false
    }
}

impl JaxprConstructionRuntime for ApiAdProvider {
    fn enable_checks(&self) -> bool {
        false
    }
}

impl DceProvider for ApiAdProvider {}

impl PartialEvalRuntime for ApiAdProvider {
    fn current_jaxpr_eqn_context(&self) -> Result<JaxprEqnContext, SourceError> {
        JaxprEqnContext::new(&EmptyEqnContextProvider)
    }

    fn current_source_info(&self) -> SourceInfo {
        new_source_info()
    }

    fn current_name_stack(&self) -> NameStack {
        NameStack::new()
    }
}

impl AdProvider for ApiAdProvider {
    fn eval_primitive(
        &self,
        primitive: &PrimitiveRef,
        args: &[CoreIrValue],
        params: &JaxprParams,
    ) -> Result<CoreIrValue, CoreIrError> {
        if primitive.name().as_deref().ok() == Some("add_any") {
            return crate::_src::numpy::lax_numpy::apply(
                lax::add_p(),
                args,
                JaxprParams::default(),
            );
        }
        if primitive.name().as_deref().ok() == Some("remat") {
            let sub = params
                .read()
                .expect("remat params lock")
                .get("jaxpr")
                .and_then(|v| v.downcast_ref::<Jaxpr>().cloned())
                .ok_or_else(|| type_error("remat requires a jaxpr parameter"))?;
            let sub_consts = sub.consts().read().expect("sub jaxpr consts lock").clone();
            let _sub_guard = push_active_dynamic_trace(find_active_dynamic_trace(args));
            let mut bridge = ApiJaxprEvalBridge;
            let outs = core::eval_jaxpr(&sub, &sub_consts, args, false, &mut bridge)
                .map_err(jaxpr_err_to_core)?;
            return Ok(Arc::new(JaxprTuple::new(outs)) as CoreIrValue);
        }
        if let Some(mut staged) = try_stage_broadcast(primitive, args, params)? {
            return if primitive.multiple_results() {
                Ok(Arc::new(JaxprTuple::new(staged)) as CoreIrValue)
            } else {
                Ok(staged
                    .pop()
                    .ok_or_else(|| runtime_error("single-result primitive returned no output"))?)
            };
        }
        let _clear_guard = push_active_dynamic_trace(None);
        if primitive.multiple_results() {
            Ok(Arc::new(JaxprTuple::new(
                crate::_src::numpy::lax_numpy::apply_multi(primitive, args, params.clone())?,
            )) as CoreIrValue)
        } else {
            crate::_src::numpy::lax_numpy::apply(primitive, args, params.clone())
        }
    }

    fn is_float0(&self, aval: &AbstractValueRef) -> bool {
        aval.comparison()
            .is_some_and(|cmp| cmp.dtype == DType::Float0)
    }
}

pub(super) struct ApiBatchProvider;

impl BatchProvider for ApiBatchProvider {
    fn typeof_val(&self, val: &CoreIrValue) -> Result<AbstractValueRef, CoreIrError> {
        ApiPartialEvalValueProvider.typeof_val(val)
    }

    fn aval_shape(&self, aval: &AbstractValueRef) -> Result<Vec<usize>, CoreIrError> {
        shaped_usize_dims(&aval_to_shaped(aval)?)
    }

    fn valid_jaxtype(&self, val: &CoreIrValue) -> bool {
        ApiPartialEvalValueProvider.valid_jaxtype(val)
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
        let shaped = aval_to_shaped(aval)?;
        let mut dims = shaped_usize_dims(&shaped)?;
        if bdim >= dims.len() || dims[bdim] != size {
            return Err(value_error(format!(
                "mapped_aval expected axis {bdim} with size {size}, got shape {dims:?}"
            )));
        }
        dims.remove(bdim);
        Ok(AbstractValueRef::new(ShapedArray::new(
            dims.into_iter().map(BigInt::from).collect(),
            shaped.dtype(),
            shaped.weak_type(),
        )))
    }

    fn unmapped_aval(
        &self,
        size: usize,
        bdim: usize,
        aval: &AbstractValueRef,
        _explicit_mesh_axis: Option<&[String]>,
    ) -> Result<AbstractValueRef, CoreIrError> {
        let shaped = aval_to_shaped(aval)?;
        let mut dims = shaped_usize_dims(&shaped)?;
        if bdim > dims.len() {
            return Err(value_error(format!(
                "unmapped_aval axis {bdim} out of bounds for shape {dims:?}"
            )));
        }
        dims.insert(bdim, size);
        Ok(AbstractValueRef::new(ShapedArray::new(
            dims.into_iter().map(BigInt::from).collect(),
            shaped.dtype(),
            shaped.weak_type(),
        )))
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
        let shape = self.shape(&x)?;
        let rank = shape.len();
        let mut perm: Vec<usize> = (0..rank).filter(|&a| a != src).collect();
        perm.insert(dst, src);
        let params = make_params(vec![("permutation", usizes_param(&perm))]);
        batching::bind_batch_primitive_with_parent(parent, lax::transpose_p(), &[x], &params, self)
    }

    fn broadcast(
        &self,
        parent: Option<&CoreIrValue>,
        x: CoreIrValue,
        size: usize,
        axis: usize,
        _mesh_axis: Option<&[String]>,
    ) -> Result<CoreIrValue, CoreIrError> {
        let shape = self.shape(&x)?;
        let mut out_shape = shape.clone();
        out_shape.insert(axis, size);
        let bdims: Vec<usize> = (0..out_shape.len()).filter(|&d| d != axis).collect();
        let params = make_params(vec![
            ("shape", usizes_param(&out_shape)),
            ("broadcast_dimensions", usizes_param(&bdims)),
        ]);
        batching::bind_batch_primitive_with_parent(
            parent,
            lax::broadcast_in_dim_p(),
            &[x],
            &params,
            self,
        )
    }

    fn sum_axis(
        &self,
        parent: Option<&CoreIrValue>,
        x: CoreIrValue,
        axis: usize,
    ) -> Result<CoreIrValue, CoreIrError> {
        let params = make_params(vec![("axes", usizes_param(&[axis]))]);
        batching::bind_batch_primitive_with_parent(parent, lax::reduce_sum_p(), &[x], &params, self)
    }

    fn expand_dims(
        &self,
        parent: Option<&CoreIrValue>,
        x: CoreIrValue,
        dims: &[usize],
    ) -> Result<CoreIrValue, CoreIrError> {
        if dims.is_empty() {
            return Ok(x);
        }
        let shape = self.shape(&x)?;
        let out_rank = shape.len() + dims.len();
        let mut out_shape = Vec::with_capacity(out_rank);
        let mut bdims = Vec::with_capacity(shape.len());
        let mut src_idx = 0usize;
        for ax in 0..out_rank {
            if dims.contains(&ax) {
                out_shape.push(1);
            } else {
                out_shape.push(shape[src_idx]);
                bdims.push(ax);
                src_idx += 1;
            }
        }
        let params = make_params(vec![
            ("shape", usizes_param(&out_shape)),
            ("broadcast_dimensions", usizes_param(&bdims)),
        ]);
        batching::bind_batch_primitive_with_parent(
            parent,
            lax::broadcast_in_dim_p(),
            &[x],
            &params,
            self,
        )
    }

    fn eval_primitive(
        &self,
        prim: &PrimitiveRef,
        args: &[CoreIrValue],
        params: &JaxprParams,
    ) -> Result<CoreIrValue, CoreIrError> {
        ApiAdProvider.eval_primitive(prim, args, params)
    }

    fn current_jaxpr_eqn_context(&self) -> Result<JaxprEqnContext, SourceError> {
        JaxprEqnContext::new(&EmptyEqnContextProvider)
    }

    fn current_source_info(&self) -> SourceInfo {
        new_source_info()
    }

    fn current_name_stack(&self) -> NameStack {
        NameStack::new()
    }

    fn enable_checks(&self) -> bool {
        false
    }
}

pub(super) fn ensure_api_rules() {
    API_RULES_INIT.call_once(|| {
        ad::ensure_ad_builtin_rules();
        batching::ensure_batching_builtin_rules();
        ad_checkpoint::install_name_rules();
        ad_checkpoint::install_remat_rules();
        ad_checkpoint::install_remat_vmap_rule();

        let zeros_liker: ad_util::AvalLiker = Arc::new(|aval: &AbstractValueRef| {
            let shaped = aval_to_shaped(aval)?;
            let dims = shaped_usize_dims(&shaped)?;
            let dtype = if shaped.dtype() == DType::Float0 {
                DType::Float32
            } else {
                shaped.dtype()
            };
            crate::_src::numpy::array_creation::zeros(&dims, dtype)
        });
        ad_util::register_aval_zeros_liker(TypeId::of::<ShapedArray>(), Arc::clone(&zeros_liker));
        ad_util::register_aval_zeros_liker(TypeId::of::<AdShapedAval>(), Arc::clone(&zeros_liker));
        ad_util::register_aval_empty_liker(TypeId::of::<ShapedArray>(), Arc::clone(&zeros_liker));
        ad_util::register_aval_empty_liker(TypeId::of::<AdShapedAval>(), zeros_liker);

        let adder: ad_util::RawJaxvalAdder = Arc::new(|x: &CoreIrValue, y: &CoreIrValue| {
            crate::_src::numpy::lax_numpy::apply(
                lax::add_p(),
                &[Arc::clone(x), Arc::clone(y)],
                JaxprParams::default(),
            )
        });
        ad_util::register_raw_jaxval_adder(TypeId::of::<Array>(), Arc::clone(&adder));
        ad_util::register_raw_jaxval_adder(TypeId::of::<DynamicJaxprTracer>(), Arc::clone(&adder));
        ad_util::register_raw_jaxval_adder(TypeId::of::<TypedFloat>(), Arc::clone(&adder));
        ad_util::register_raw_jaxval_adder(TypeId::of::<TypedComplex>(), Arc::clone(&adder));
        ad_util::register_raw_jaxval_adder(TypeId::of::<TypedInt>(), Arc::clone(&adder));
        ad_util::register_raw_jaxval_adder(TypeId::of::<bool>(), adder);

        register_standard_ad_rules();
        register_standard_batching_rules();
    });
}

use super::ad_rules::register_standard_ad_rules;
use super::batch_rules::register_standard_batching_rules;
pub(super) fn validate_jit_options(options: &JitOptions, num_args: usize) -> Result<(), CoreIrError> {
    for &pos in &options.static_argnums {
        if pos >= num_args {
            return Err(value_error(format!(
                "static_argnums position {pos} out of range for {num_args} arguments"
            )));
        }
    }
    for &pos in &options.donate_argnums {
        if pos >= num_args {
            return Err(value_error(format!(
                "donate_argnums position {pos} out of range for {num_args} arguments"
            )));
        }
    }
    for &pos in &options.static_argnums {
        if options.donate_argnums.contains(&pos) {
            return Err(value_error(format!(
                "Argument position {pos} cannot be both static and donated"
            )));
        }
    }
    Ok(())
}

pub(super) fn inline_remat_jaxpr(
    jaxpr: &Jaxpr,
    consts: &[CoreIrValue],
    in_avals: &[ShapedArray],
) -> Result<(Jaxpr, Vec<CoreIrValue>), CoreIrError> {
    trace_to_jaxpr(
        |args| {
            let mut bridge = ApiJaxprEvalBridge;
            core::eval_jaxpr(jaxpr, consts, args, false, &mut bridge).map_err(jaxpr_err_to_core)
        },
        in_avals,
    )
}

pub(super) fn find_active_dynamic_trace(args: &[CoreIrValue]) -> Option<TraceRef<DynamicJaxprTrace>> {
    for arg in args {
        if let Some(tracer) = arg.downcast_ref::<DynamicJaxprTracer>() {
            return Some(tracer.trace().clone());
        }
    }
    None
}

pub(crate) fn is_traced_value(val: &CoreIrValue) -> bool {
    let any = &**val as &dyn Any;
    any.downcast_ref::<DynamicJaxprTracer>().is_some()
        || any.downcast_ref::<ad::JVPTracer>().is_some()
        || any.downcast_ref::<ad::LinearizeTracer>().is_some()
        || any.downcast_ref::<batching::BatchTracer>().is_some()
}

pub(super) fn shaped_array_of_value(val: &CoreIrValue) -> Result<ShapedArray, CoreIrError> {
    if let Some(tracer) = val.downcast_ref::<DynamicJaxprTracer>() {
        return aval_to_shaped(&tracer.aval());
    }
    if let Some(arr) = val.downcast_ref::<Array>() {
        return Ok(arr.shaped_array());
    }
    if let Some(v) = val.downcast_ref::<TypedInt>() {
        return Ok(v.aval());
    }
    if let Some(v) = val.downcast_ref::<TypedFloat>() {
        return Ok(v.aval());
    }
    if let Some(v) = val.downcast_ref::<TypedComplex>() {
        return Ok(v.aval());
    }
    if val.downcast_ref::<bool>().is_some() {
        return Ok(ShapedArray::new(Vec::new(), DType::Bool, true));
    }
    Err(type_error("expected an Array or traced CoreIrValue"))
}

pub(super) fn aval_to_shaped(aval: &AbstractValueRef) -> Result<ShapedArray, CoreIrError> {
    let cmp = aval
        .comparison()
        .ok_or_else(|| type_error("expected a shaped abstract value"))?;
    Ok(ShapedArray::new(cmp.shape, cmp.dtype, cmp.weak_type))
}

pub(super) fn shaped_usize_dims(shaped: &ShapedArray) -> Result<Vec<usize>, CoreIrError> {
    shaped
        .shape()
        .iter()
        .map(|d| {
            usize::try_from(d.clone())
                .map_err(|_| value_error("abstract dimension must be non-negative"))
        })
        .collect()
}

pub(super) fn undefined_or_val_aval(
    val: &CoreIrValue,
    provider: &dyn AdProvider,
) -> Result<AbstractValueRef, CoreIrError> {
    if let Some(up) = (&**val as &dyn Any).downcast_ref::<UndefinedPrimal>() {
        Ok(up.aval.clone())
    } else {
        ad::accum_typeof(val, provider)
    }
}

pub(super) fn is_typed_scalar_value(val: &CoreIrValue) -> bool {
    is_typed_scalar(val) || val.downcast_ref::<bool>().is_some()
}

pub(super) fn upload_typed_scalar_on_device(
    client: &PjrtClient,
    device: &PjrtDevice,
    val: &CoreIrValue,
) -> Option<Result<Array, CoreIrError>> {
    let any = &**val as &dyn Any;
    if let Some(&b) = any.downcast_ref::<bool>() {
        return Some(device_put(client, device, ndarray::arr0(b).into_dyn().view()));
    }
    if let Some(v) = any.downcast_ref::<TypedFloat>() {
        return Some(match v.dtype() {
            DType::Float32 => device_put(
                client,
                device,
                ndarray::arr0(v.value() as f32).into_dyn().view(),
            ),
            DType::Float64 => device_put(
                client,
                device,
                ndarray::arr0(v.value()).into_dyn().view(),
            ),
            other => Err(type_error(format!(
                "unsupported scalar literal dtype for PJRT transfer: {other}"
            ))),
        });
    }
    if let Some(v) = any.downcast_ref::<TypedComplex>() {
        let (re, im) = v.value();
        return Some(match v.dtype() {
            DType::Complex64 => device_put(
                client,
                device,
                ndarray::arr0(Complex32::new(re as f32, im as f32))
                    .into_dyn()
                    .view(),
            ),
            DType::Complex128 => device_put(
                client,
                device,
                ndarray::arr0(Complex64::new(re, im)).into_dyn().view(),
            ),
            other => Err(type_error(format!(
                "unsupported complex literal dtype for PJRT transfer: {other}"
            ))),
        });
    }
    if let Some(v) = any.downcast_ref::<TypedInt>() {
        let n = v.value();
        return Some(match v.dtype() {
            DType::Int8 => i8::try_from(n)
                .map_err(|_| value_error(format!("integer literal {n} overflows int8")))
                .and_then(|x| device_put(client, device, ndarray::arr0(x).into_dyn().view())),
            DType::Int16 => i16::try_from(n)
                .map_err(|_| value_error(format!("integer literal {n} overflows int16")))
                .and_then(|x| device_put(client, device, ndarray::arr0(x).into_dyn().view())),
            DType::Int32 => i32::try_from(n)
                .map_err(|_| value_error(format!("integer literal {n} overflows int32")))
                .and_then(|x| device_put(client, device, ndarray::arr0(x).into_dyn().view())),
            DType::Int64 => i64::try_from(n)
                .map_err(|_| value_error(format!("integer literal {n} overflows int64")))
                .and_then(|x| device_put(client, device, ndarray::arr0(x).into_dyn().view())),
            DType::Uint8 => u8::try_from(n)
                .map_err(|_| value_error(format!("integer literal {n} overflows uint8")))
                .and_then(|x| device_put(client, device, ndarray::arr0(x).into_dyn().view())),
            DType::Uint16 => u16::try_from(n)
                .map_err(|_| value_error(format!("integer literal {n} overflows uint16")))
                .and_then(|x| device_put(client, device, ndarray::arr0(x).into_dyn().view())),
            DType::Uint32 => u32::try_from(n)
                .map_err(|_| value_error(format!("integer literal {n} overflows uint32")))
                .and_then(|x| device_put(client, device, ndarray::arr0(x).into_dyn().view())),
            DType::Uint64 => u64::try_from(n)
                .map_err(|_| value_error(format!("integer literal {n} overflows uint64")))
                .and_then(|x| device_put(client, device, ndarray::arr0(x).into_dyn().view())),
            other => Err(type_error(format!(
                "unsupported integer literal dtype for PJRT transfer: {other}"
            ))),
        });
    }
    None
}

pub(super) fn core_value_to_device_array(
    client: &PjrtClient,
    device: &PjrtDevice,
    val: &CoreIrValue,
) -> Result<Array, CoreIrError> {
    if let Some(arr) = val.downcast_ref::<Array>() {
        return device_to_device(client, device, arr);
    }
    if let Some(result) = upload_typed_scalar_on_device(client, device, val) {
        return result;
    }
    Err(type_error("jit expects Array concrete operands"))
}

pub(super) fn maybe_conj(val: CoreIrValue, provider: &dyn AdProvider) -> Result<CoreIrValue, CoreIrError> {
    let aval = ad::typeof_core(provider, &val)?;
    if aval
        .comparison()
        .is_some_and(|cmp| cmp.dtype.kind() == DTypeKind::ComplexFloating)
    {
        provider.eval_primitive(lax::conj_p(), &[val], &JaxprParams::default())
    } else {
        Ok(val)
    }
}

pub(super) fn read_usize_param_or_zero(params: &JaxprParams, key: &str) -> Result<usize, CoreIrError> {
    let guard = params.read().expect("params lock poisoned");
    let Some(val) = guard.get(key) else {
        return Ok(0);
    };
    if let Some(n) = val.downcast_ref::<usize>() {
        return Ok(*n);
    }
    if let Some(n) = val.downcast_ref::<i64>() {
        return usize::try_from(*n).map_err(|_| value_error(format!("{key} must be non-negative")));
    }
    if let Some(n) = val.downcast_ref::<BigInt>() {
        return usize::try_from(n.clone())
            .map_err(|_| value_error(format!("{key} must be non-negative")));
    }
    Err(type_error(format!("parameter {key} must be an integer")))
}

fn floating_scalar_literal(dtype: DType, value: f64) -> Option<CoreIrValue> {
    Some(match dtype {
        DType::Float32 | DType::Float64 => Arc::new(TypedFloat::new(value, dtype)) as CoreIrValue,
        DType::Complex64 | DType::Complex128 => {
            Arc::new(TypedComplex::new(value, 0.0, dtype)) as CoreIrValue
        }
        _ => return None,
    })
}

fn upload_floating_scalar(
    client: &PjrtClient,
    device: &PjrtDevice,
    dtype: DType,
    value: f64,
) -> Option<Result<Array, CoreIrError>> {
    Some(match dtype {
        DType::Float32 => device_put(client, device, ndarray::arr0(value as f32).into_dyn().view()),
        DType::Float64 => device_put(client, device, ndarray::arr0(value).into_dyn().view()),
        DType::Complex64 => device_put(
            client,
            device,
            ndarray::arr0(Complex32::new(value as f32, 0.0))
                .into_dyn()
                .view(),
        ),
        DType::Complex128 => device_put(
            client,
            device,
            ndarray::arr0(Complex64::new(value, 0.0)).into_dyn().view(),
        ),
        _ => return None,
    })
}

pub(super) fn ones_scalar_of_dtype(dtype: DType) -> Result<CoreIrValue, CoreIrError> {
    let literal = floating_scalar_literal(dtype, 1.0)
        .ok_or_else(|| type_error(format!("unsupported scalar cotangent dtype: {dtype}")))?;
    if let Some(trace) = partial_eval::current_active_dynamic_trace()
        .or_else(active_backward_dynamic_trace)
    {
        let prim = lax::broadcast_in_dim_p()
            .as_primitive()
            .ok_or_else(|| type_error("dynamic tracing requires a concrete Primitive"))?;
        let params = make_params(vec![
            ("shape", usizes_param(&[])),
            ("broadcast_dimensions", usizes_param(&[])),
        ]);
        let out = partial_eval::dynamic_default_process_primitive(
            &trace,
            &prim,
            vec![partial_eval::DynamicJaxprValue::Known(literal)],
            params,
            None,
            &ApiPartialEvalValueProvider,
            &ApiPartialEvalRuntime,
        )?;
        return match out {
            partial_eval::DynamicPrimitiveEvalOutput::Single(tracer) => {
                Ok(Arc::new(tracer) as CoreIrValue)
            }
            partial_eval::DynamicPrimitiveEvalOutput::Multiple(mut tracers) => tracers
                .pop()
                .map(|tracer| Arc::new(tracer) as CoreIrValue)
                .ok_or_else(|| runtime_error("broadcast_in_dim returned no output")),
        };
    }
    let (client, device) = default_device_or_cpu()?;
    let array = upload_floating_scalar(&client, &device, dtype, 1.0)
        .expect("validated floating/complex dtype")?;
    Ok(Arc::new(array) as CoreIrValue)
}

pub(super) fn scalar_like_value(
    parent: Option<&CoreIrValue>,
    reference: &CoreIrValue,
    value: f64,
    provider: &dyn AdProvider,
) -> Result<CoreIrValue, CoreIrError> {
    let aval = ad::typeof_core(provider, reference)?;
    let shaped = aval_to_shaped(&aval)?;
    let shape = shaped_usize_dims(&shaped)?;
    let literal = floating_scalar_literal(shaped.dtype(), value).ok_or_else(|| {
        type_error(format!(
            "cannot construct floating scalar constant for dtype {}",
            shaped.dtype()
        ))
    })?;
    let is_tracing = parent.is_some()
        || is_traced_value(reference)
        || partial_eval::current_active_dynamic_trace().is_some()
        || active_backward_dynamic_trace().is_some();
    let scalar = if is_tracing {
        literal
    } else {
        let (client, device) = match reference.downcast_ref::<Array>() {
            Some(arr) => {
                let dev = arr
                    .buffer()
                    .device()
                    .map_err(|err| runtime_error(format!("PJRT buffer error: {err}")))?;
                (dev.client(), dev)
            }
            None => default_device_or_cpu()?,
        };
        let array = upload_floating_scalar(&client, &device, shaped.dtype(), value)
            .expect("validated floating/complex dtype")?;
        Arc::new(array) as CoreIrValue
    };
    if shape.is_empty() {
        return Ok(scalar);
    }
    let params = make_params(vec![
        ("shape", usizes_param(&shape)),
        ("broadcast_dimensions", usizes_param(&[])),
    ]);
    ad::bind_primitive_with_parent(
        parent,
        lax::broadcast_in_dim_p(),
        &[scalar],
        &params,
        provider,
    )
}

pub(super) fn usizes_param(values: &[usize]) -> CoreIrValue {
    Arc::new(RustTreeTuple(
        values
            .iter()
            .map(|&v| Arc::new(BigInt::from(v)) as RustTreeValue)
            .collect(),
    )) as CoreIrValue
}

pub(super) fn dot_dims_param(dims: &DotDimensionNumbers) -> CoreIrValue {
    let pair = |a: &[usize], b: &[usize]| {
        Arc::new(RustTreeTuple(vec![usizes_param(a), usizes_param(b)])) as CoreIrValue
    };
    Arc::new(RustTreeTuple(vec![
        pair(&dims.0.0, &dims.0.1),
        pair(&dims.1.0, &dims.1.1),
    ])) as CoreIrValue
}

pub(super) fn make_params(entries: Vec<(&str, CoreIrValue)>) -> JaxprParams {
    let map: IndexMap<String, CoreIrValue> = entries
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect();
    Arc::new(RwLock::new(map))
}

pub(super) fn read_usize_tuple_param(params: &JaxprParams, key: &str) -> Result<Vec<usize>, CoreIrError> {
    let ints = lax::param_ints(params, key)
        .map_err(CoreIrError::Source)?
        .ok_or_else(|| value_error(format!("missing integer tuple parameter '{key}'")))?;
    ints.into_iter()
        .map(|v| {
            usize::try_from(v)
                .map_err(|_| value_error(format!("negative integer in parameter '{key}'")))
        })
        .collect()
}

pub(super) fn jaxpr_err_to_core(err: JaxprError) -> CoreIrError {
    match err {
        JaxprError::Core(core_err) => core_err,
        JaxprError::Source(src_err) => CoreIrError::Source(src_err),
        other => CoreIrError::Source(SourceError::new(
            SourceErrorClass::RuntimeError,
            other.to_string(),
        )),
    }
}



