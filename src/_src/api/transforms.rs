//! Gradient, JVP/VJP, vmap, and remat transformations.
//!
//! R-26 submodule behind the `_src::api` facade.

use super::*;

/// Callable returned by [`grad`] and [`grad_with_options`].
#[derive(Clone)]
pub struct GradFn<F> {
    fun: F,
    options: GradOptions,
}

/// Transform `fun` into a function computing its reverse-mode gradient with
/// respect to argument `0` (upstream `jax.grad`).
pub fn grad<F: JaxCallable>(fun: F) -> GradFn<F> {
    grad_with_options(fun, GradOptions::default())
}

/// Transform `fun` into a reverse-mode gradient function with explicit
/// [`GradOptions`].
pub fn grad_with_options<F: JaxCallable>(fun: F, options: GradOptions) -> GradFn<F> {
    GradFn { fun, options }
}

impl<F: JaxCallable> GradFn<F> {
    pub fn options(&self) -> &GradOptions {
        &self.options
    }

    pub fn call(&self, args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
        let (_val, aux, mut grads) = eval_value_and_grad_with_aux(&self.fun, &self.options, args)?;
        if self.options.has_aux {
            grads.extend(aux);
        }
        Ok(grads)
    }

    pub fn call1(&self, x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
        JaxCallable::call1(self, x)
    }

    pub fn call2(&self, x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
        JaxCallable::call2(self, x, y)
    }
}

impl<F: JaxCallable> JaxCallable for GradFn<F> {
    fn call_values(&self, args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
        self.call(args)
    }
}

/// Callable returned by [`value_and_grad`] and [`value_and_grad_with_options`].
#[derive(Clone)]
pub struct ValueAndGradFn<F> {
    fun: F,
    options: GradOptions,
}

/// Transform `fun` into a function computing `(value, grads)` (upstream
/// `jax.value_and_grad`).
pub fn value_and_grad<F: JaxCallable>(fun: F) -> ValueAndGradFn<F> {
    value_and_grad_with_options(fun, GradOptions::default())
}

/// Transform `fun` into a `(value, grads)` function with explicit
/// [`GradOptions`].
pub fn value_and_grad_with_options<F: JaxCallable>(
    fun: F,
    options: GradOptions,
) -> ValueAndGradFn<F> {
    ValueAndGradFn { fun, options }
}

impl<F: JaxCallable> ValueAndGradFn<F> {
    pub fn options(&self) -> &GradOptions {
        &self.options
    }

    pub fn call(
        &self,
        args: &[CoreIrValue],
    ) -> Result<(CoreIrValue, Vec<CoreIrValue>), CoreIrError> {
        let (val, _aux, grads) = eval_value_and_grad_with_aux(&self.fun, &self.options, args)?;
        Ok((val, grads))
    }

    pub fn call_with_aux(
        &self,
        args: &[CoreIrValue],
    ) -> Result<(CoreIrValue, Vec<CoreIrValue>, Vec<CoreIrValue>), CoreIrError> {
        eval_value_and_grad_with_aux(&self.fun, &self.options, args)
    }

    pub fn call1(&self, x: &CoreIrValue) -> Result<(CoreIrValue, CoreIrValue), CoreIrError> {
        let (val, mut grads) = self.call(std::slice::from_ref(x))?;
        if grads.len() != 1 {
            return Err(value_error(format!(
                "value_and_grad call1 expected 1 gradient, got {}",
                grads.len()
            )));
        }
        Ok((val, grads.pop().expect("checked length 1")))
    }
}

impl<F: JaxCallable> JaxCallable for ValueAndGradFn<F> {
    fn call_values(&self, args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
        let (val, aux, grads) = self.call_with_aux(args)?;
        let mut out = Vec::with_capacity(1 + aux.len() + grads.len());
        out.push(val);
        out.extend(aux);
        out.extend(grads);
        Ok(out)
    }
}

/// Compute forward-mode Jacobian-vector product `(primals_out, tangents_out)`
/// for `fun` at `(primals, tangents)` (upstream `jax.jvp`).
pub fn jvp<F: JaxCallable>(
    fun: F,
    primals: &[CoreIrValue],
    tangents: &[CoreIrValue],
) -> Result<(Vec<CoreIrValue>, Vec<CoreIrValue>), CoreIrError> {
    ensure_api_rules();
    if primals.len() != tangents.len() {
        return Err(type_error(format!(
            "primal and tangent arguments to jax.jvp must have the same length; got {} primals and {} tangents",
            primals.len(),
            tangents.len()
        )));
    }
    let in_avals: Vec<ShapedArray> = primals
        .iter()
        .map(shaped_array_of_value)
        .collect::<Result<_, _>>()?;
    for (p_aval, t_val) in in_avals.iter().zip(tangents.iter()) {
        let t_aval = shaped_array_of_value(t_val)?;
        if p_aval.shape() != t_aval.shape() {
            return Err(value_error(format!(
                "jvp called with different primal and tangent shapes; got {:?} and {:?}",
                p_aval.shape(),
                t_aval.shape()
            )));
        }
        let expected_dtype = if crate::_src::dtypes::is_inexact(p_aval.dtype()) {
            p_aval.dtype()
        } else {
            DType::Float0
        };
        if t_aval.dtype() != expected_dtype {
            return Err(type_error(format!(
                "primal and tangent dtypes to jax.jvp do not match: primal {}, expected tangent {}, got {}",
                p_aval.dtype(),
                expected_dtype,
                t_aval.dtype()
            )));
        }
    }

    if let Some(res) = fun.custom_jvp_override(primals, tangents) {
        return res;
    }

    let (jaxpr, _consts) = trace_to_jaxpr(|args| fun.call_values(args), &in_avals)?;
    let out_count = jaxpr.out_avals().len();
    let nonzeros = vec![true; primals.len()];
    let instantiate = vec![true; out_count];
    let provider = ApiAdProvider;
    let (jvp_jaxpr, out_nonzeros) =
        ad::jvp_jaxpr(&jaxpr, &nonzeros, &instantiate, &provider).map_err(jaxpr_err_to_core)?;

    let jvp_consts = jvp_jaxpr
        .consts()
        .read()
        .expect("jaxpr consts lock")
        .clone();
    let mut call_args = Vec::with_capacity(primals.len() + tangents.len());
    call_args.extend(primals.iter().cloned());
    call_args.extend(tangents.iter().cloned());
    let mut eval_bridge = ApiJaxprEvalBridge;
    let all_out = core::eval_jaxpr(&jvp_jaxpr, &jvp_consts, &call_args, false, &mut eval_bridge)
        .map_err(jaxpr_err_to_core)?;

    let (out_primals_slice, nz_tangents_slice) = all_out.split_at(out_count);
    let out_primals = out_primals_slice.to_vec();
    let mut nz_iter = nz_tangents_slice.iter();
    let mut out_tangents = Vec::with_capacity(out_count);
    for (primal, &nz) in out_primals.iter().zip(out_nonzeros.iter()) {
        if nz {
            let t = nz_iter
                .next()
                .ok_or_else(|| runtime_error("jvp_jaxpr produced fewer tangents than expected"))?;
            out_tangents.push(Arc::clone(t));
        } else {
            let zero = ad::p2tz_core(primal, &provider)?;
            out_tangents.push(ad::instantiate_zeros(zero, &provider)?);
        }
    }
    Ok((out_primals, out_tangents))
}

/// Pullback callable returned by [`vjp`].
#[derive(Clone)]
pub struct VjpPullback {
    tangent_jaxpr: Jaxpr,
    residuals: Vec<CoreIrValue>,
    in_avals: Vec<ShapedArray>,
    out_nonzeros: Vec<bool>,
}

impl VjpPullback {
    /// Propagate output cotangents back to input cotangents.
    pub fn call(&self, cotangents: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
        ensure_api_rules();
        if cotangents.len() != self.out_nonzeros.len() {
            return Err(value_error(format!(
                "vjp pullback expected {} cotangent(s), got {}",
                self.out_nonzeros.len(),
                cotangents.len()
            )));
        }
        let provider = ApiAdProvider;
        let mut primals_in = Vec::with_capacity(self.residuals.len() + self.in_avals.len());
        primals_in.extend(self.residuals.iter().cloned());
        for aval in &self.in_avals {
            let ct_aval = AbstractValueRef::new(AdShapedAval(aval.tangent_aval()));
            primals_in.push(Arc::new(UndefinedPrimal::new(ct_aval)) as CoreIrValue);
        }
        let cts_in: Vec<CoreIrValue> = cotangents
            .iter()
            .zip(self.out_nonzeros.iter())
            .filter_map(|(ct, &nz)| nz.then(|| Arc::clone(ct)))
            .collect();
        let tangent_consts = self
            .tangent_jaxpr
            .consts()
            .read()
            .expect("tangent jaxpr consts lock")
            .clone();
        let (cts_out, _logs) = run_backward_pass(
            &self.tangent_jaxpr,
            &tangent_consts,
            &primals_in,
            &cts_in,
            &provider,
        )?;

        let num_res = self.residuals.len();
        let mut grads = Vec::with_capacity(self.in_avals.len());
        for ct in cts_out.into_iter().skip(num_res) {
            grads.push(ad::instantiate_zeros(ct, &provider)?);
        }
        Ok(grads)
    }

    /// Single-cotangent convenience wrapper around [`VjpPullback::call`].
    pub fn call1(&self, cotangent: &CoreIrValue) -> Result<Vec<CoreIrValue>, CoreIrError> {
        self.call(std::slice::from_ref(cotangent))
    }
}

impl JaxCallable for VjpPullback {
    fn call_values(&self, args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
        self.call(args)
    }
}

/// Compute reverse-mode vector-Jacobian product `(primals_out, vjp_pullback)`
/// for `fun` at `primals` (upstream `jax.vjp`).
pub fn vjp<F: JaxCallable>(
    fun: F,
    primals: &[CoreIrValue],
) -> Result<(Vec<CoreIrValue>, VjpPullback), CoreIrError> {
    ensure_api_rules();
    let in_avals: Vec<ShapedArray> = primals
        .iter()
        .map(shaped_array_of_value)
        .collect::<Result<_, _>>()?;
    let (jaxpr, _consts) = trace_to_jaxpr(|args| fun.call_values(args), &in_avals)?;
    let out_count = jaxpr.out_avals().len();
    let nonzeros = vec![true; primals.len()];
    let instantiate = vec![false; out_count];
    let provider = ApiAdProvider;
    let lin = ad::linearize_jaxpr(
        &jaxpr,
        &nonzeros,
        &instantiate,
        &[false],
        true,
        &provider,
    )
    .map_err(jaxpr_err_to_core)?;

    let fwd_consts = lin
        .fwd_jaxpr
        .consts()
        .read()
        .expect("fwd jaxpr consts lock")
        .clone();
    let mut eval_bridge = ApiJaxprEvalBridge;
    let fwd_out = core::eval_jaxpr(&lin.fwd_jaxpr, &fwd_consts, primals, false, &mut eval_bridge)
        .map_err(jaxpr_err_to_core)?;
    let (out_primals_slice, residuals_slice) = fwd_out.split_at(out_count);
    let out_primals = out_primals_slice.to_vec();
    let residuals = residuals_slice.to_vec();

    upgrade_jaxpr_vars_for_ct(&lin.tangent_jaxpr);

    let pullback = VjpPullback {
        tangent_jaxpr: lin.tangent_jaxpr,
        residuals,
        in_avals,
        out_nonzeros: lin.out_nonzeros,
    };
    Ok((out_primals, pullback))
}

fn eval_value_and_grad_with_aux<F: JaxCallable>(
    fun: &F,
    options: &GradOptions,
    args: &[CoreIrValue],
) -> Result<(CoreIrValue, Vec<CoreIrValue>, Vec<CoreIrValue>), CoreIrError> {
    ensure_api_rules();
    if let Some(res) = fun.custom_vjp_value_and_grad(args, options) {
        return res;
    }
    let in_avals: Vec<ShapedArray> = args
        .iter()
        .map(shaped_array_of_value)
        .collect::<Result<_, _>>()?;
    let arg_dtypes: Vec<DType> = in_avals.iter().map(ShapedArray::dtype).collect();

    let (jaxpr, _consts) = trace_to_jaxpr(|vals| fun.call_values(vals), &in_avals)?;
    let out_avals = jaxpr.out_avals();
    if out_avals.is_empty() {
        return Err(type_error("grad requires a function returning at least one output"));
    }
    if options.has_aux && out_avals.len() < 2 {
        return Err(type_error(format!(
            "grad with has_aux=True requires fun to return at least 2 outputs (value, aux), got {}",
            out_avals.len()
        )));
    }
    if !options.has_aux && out_avals.len() != 1 {
        return Err(type_error(format!(
            "grad requires a scalar-output function returning 1 output, got {}",
            out_avals.len()
        )));
    }
    let primary_out = aval_to_shaped(&out_avals[0])?;
    let out_shape = shaped_usize_dims(&primary_out)?;
    validate_grad_contract(
        &options.argnums,
        &arg_dtypes,
        &out_shape,
        primary_out.dtype(),
        options.holomorphic,
        options.allow_int,
    )?;

    let mut nonzeros = vec![false; args.len()];
    for &idx in &options.argnums {
        nonzeros[idx] = true;
    }
    let nz_indices: Vec<usize> = nonzeros
        .iter()
        .enumerate()
        .filter_map(|(i, &nz)| nz.then_some(i))
        .collect();

    let out_count = out_avals.len();
    let instantiate = vec![false; out_count];
    let provider = ApiAdProvider;
    let lin = ad::linearize_jaxpr(
        &jaxpr,
        &nonzeros,
        &instantiate,
        &[false],
        true,
        &provider,
    )
    .map_err(jaxpr_err_to_core)?;

    let fwd_consts = lin
        .fwd_jaxpr
        .consts()
        .read()
        .expect("fwd jaxpr consts lock")
        .clone();
    let mut eval_bridge = ApiJaxprEvalBridge;
    let fwd_out = core::eval_jaxpr(&lin.fwd_jaxpr, &fwd_consts, args, false, &mut eval_bridge)
        .map_err(jaxpr_err_to_core)?;
    let (out_primals_slice, residuals_slice) = fwd_out.split_at(out_count);
    let primary_value = Arc::clone(&out_primals_slice[0]);
    let aux_values = if options.has_aux && out_primals_slice.len() > 1 {
        out_primals_slice[1..].to_vec()
    } else {
        Vec::new()
    };
    let residuals = residuals_slice.to_vec();

    upgrade_jaxpr_vars_for_ct(&lin.tangent_jaxpr);

    let mut primals_in = Vec::with_capacity(residuals.len() + nz_indices.len());
    primals_in.extend(residuals.iter().cloned());
    for &idx in &nz_indices {
        let ct_aval = AbstractValueRef::new(AdShapedAval(in_avals[idx].tangent_aval()));
        primals_in.push(Arc::new(UndefinedPrimal::new(ct_aval)) as CoreIrValue);
    }

    let mut cts_in = Vec::new();
    for (out_idx, &nz) in lin.out_nonzeros.iter().enumerate() {
        if !nz {
            continue;
        }
        if out_idx == 0 {
            cts_in.push(ones_scalar_of_dtype(primary_out.dtype())?);
        } else {
            let aux_aval = aval_to_shaped(&out_avals[out_idx])?;
            let ct_aval = AbstractValueRef::new(AdShapedAval(aux_aval.tangent_aval()));
            cts_in.push(Arc::new(Zero::new(ct_aval)) as CoreIrValue);
        }
    }

    let tangent_consts = lin
        .tangent_jaxpr
        .consts()
        .read()
        .expect("tangent jaxpr consts lock")
        .clone();
    let (cts_out, _logs) = run_backward_pass(
        &lin.tangent_jaxpr,
        &tangent_consts,
        &primals_in,
        &cts_in,
        &provider,
    )?;

    let mut grad_by_idx: HashMap<usize, CoreIrValue> = HashMap::with_capacity(nz_indices.len());
    for (&idx, ct) in nz_indices
        .iter()
        .zip(cts_out.into_iter().skip(residuals.len()))
    {
        grad_by_idx.insert(idx, ad::instantiate_zeros(ct, &provider)?);
    }
    let ordered_grads: Vec<CoreIrValue> = options
        .argnums
        .iter()
        .map(|idx| Arc::clone(&grad_by_idx[idx]))
        .collect();
    Ok((primary_value, aux_values, ordered_grads))
}

// ---------------------------------------------------------------------------
// `vmap`
// ---------------------------------------------------------------------------

/// Callable returned by [`vmap`] and [`vmap_with_options`].
#[derive(Clone)]
pub struct VmapFn<F> {
    fun: F,
    options: VmapOptions,
}

/// Vectorize `fun` along axis `0` (upstream `jax.vmap`).
pub fn vmap<F: JaxCallable>(fun: F) -> VmapFn<F> {
    vmap_with_options(fun, VmapOptions::default())
}

/// Vectorize `fun` with explicit [`VmapOptions`].
pub fn vmap_with_options<F: JaxCallable>(fun: F, options: VmapOptions) -> VmapFn<F> {
    VmapFn { fun, options }
}

impl<F: JaxCallable> VmapFn<F> {
    pub fn options(&self) -> &VmapOptions {
        &self.options
    }

    pub fn call(&self, args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
        ensure_api_rules();
        let in_axes_opt: Vec<Option<isize>> = if self.options.in_axes.is_empty() {
            vec![Some(0); args.len()]
        } else if self.options.in_axes.len() == args.len() {
            self.options.in_axes.clone()
        } else {
            return Err(value_error(format!(
                "vmap in_axes length {} does not match {} arguments",
                self.options.in_axes.len(),
                args.len()
            )));
        };

        let mut mapped_sizes = Vec::new();
        let mut in_bdims = Vec::with_capacity(args.len());
        let mut unbatched_in_avals = Vec::with_capacity(args.len());

        for (arg, axis_spec) in args.iter().zip(in_axes_opt.iter()) {
            let shaped = shaped_array_of_value(arg)?;
            let mut dims = shaped_usize_dims(&shaped)?;
            match axis_spec {
                None => {
                    in_bdims.push(BatchDim::NotMapped);
                    unbatched_in_avals.push(shaped);
                }
                Some(ax) => {
                    let canon = batching::canonicalize_axis_usize(*ax, dims.len())?;
                    mapped_sizes.push(dims[canon]);
                    dims.remove(canon);
                    in_bdims.push(BatchDim::Axis(canon));
                    unbatched_in_avals.push(ShapedArray::new(
                        dims.into_iter().map(BigInt::from).collect(),
                        shaped.dtype(),
                        shaped.weak_type(),
                    ));
                }
            }
        }

        let axis_size = validate_vmap_axis_size(&mapped_sizes, self.options.axis_size)?;
        let (jaxpr, _consts) =
            trace_to_jaxpr(|vals| self.fun.call_values(vals), &unbatched_in_avals)?;
        let out_count = jaxpr.out_avals().len();

        let out_dests: Vec<OutAxisDest> = if self.options.out_axes.is_empty() {
            vec![OutAxisDest::Axis(0); out_count]
        } else if self.options.out_axes.len() == out_count {
            let mut dests = Vec::with_capacity(out_count);
            for (out_aval, &spec) in jaxpr.out_avals().iter().zip(self.options.out_axes.iter()) {
                match spec {
                    None => dests.push(OutAxisDest::NotMapped),
                    Some(ax) => {
                        let out_rank = shaped_usize_dims(&aval_to_shaped(out_aval)?)?.len();
                        let canon = batching::canonicalize_axis_usize(ax, out_rank + 1)?;
                        dests.push(OutAxisDest::Axis(canon));
                    }
                }
            }
            dests
        } else {
            return Err(value_error(format!(
                "vmap out_axes length {} does not match {} outputs",
                self.options.out_axes.len(),
                out_count
            )));
        };

        let axis_data = AxisData::new(self.options.axis_name.clone(), axis_size, None, None);
        let provider = ApiBatchProvider;
        let (batched_jaxpr, _out_batched) =
            batching::batch_jaxpr_axes(&jaxpr, &axis_data, &in_bdims, &out_dests, &provider)
                .map_err(jaxpr_err_to_core)?;

        let batched_consts = batched_jaxpr
            .consts()
            .read()
            .expect("batched jaxpr consts lock")
            .clone();
        let mut eval_bridge = ApiJaxprEvalBridge;
        let _trace_guard = push_active_dynamic_trace(find_active_dynamic_trace(args));
        core::eval_jaxpr(&batched_jaxpr, &batched_consts, args, false, &mut eval_bridge)
            .map_err(jaxpr_err_to_core)
    }

    pub fn call1(&self, x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
        JaxCallable::call1(self, x)
    }

    pub fn call2(&self, x: &CoreIrValue, y: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
        JaxCallable::call2(self, x, y)
    }
}

impl<F: JaxCallable> JaxCallable for VmapFn<F> {
    fn call_values(&self, args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
        self.call(args)
    }
}

// ---------------------------------------------------------------------------
// `remat` / `checkpoint`
// ---------------------------------------------------------------------------

/// Callable returned by [`remat`], [`remat_with_options`], [`checkpoint`], and
/// [`checkpoint_with_options`].
#[derive(Clone)]
pub struct RematFn<F> {
    fun: F,
    options: RematOptions,
}

/// Wrap `fun` for activation rematerialization (upstream `jax.remat`).
pub fn remat<F: JaxCallable>(fun: F) -> RematFn<F> {
    remat_with_options(fun, RematOptions::default())
}

/// Wrap `fun` for rematerialization with explicit [`RematOptions`].
pub fn remat_with_options<F: JaxCallable>(fun: F, options: RematOptions) -> RematFn<F> {
    RematFn { fun, options }
}

/// Alias for [`remat`] (upstream `jax.checkpoint`).
pub fn checkpoint<F: JaxCallable>(fun: F) -> RematFn<F> {
    remat(fun)
}

/// Alias for [`remat_with_options`].
pub fn checkpoint_with_options<F: JaxCallable>(fun: F, options: RematOptions) -> RematFn<F> {
    remat_with_options(fun, options)
}

impl<F: JaxCallable> RematFn<F> {
    pub fn options(&self) -> &RematOptions {
        &self.options
    }

    pub fn call(&self, args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
        ensure_api_rules();
        let Some(dyn_trace) = find_active_dynamic_trace(args) else {
            return self.fun.call_values(args);
        };
        let in_avals: Vec<ShapedArray> = args
            .iter()
            .map(shaped_array_of_value)
            .collect::<Result<_, _>>()?;
        let (inner_jaxpr, consts) = trace_to_jaxpr(|vals| self.fun.call_values(vals), &in_avals)?;
        let inner_no_consts = if consts.is_empty() {
            inner_jaxpr
        } else {
            partial_eval::convert_constvars_jaxpr(&inner_jaxpr).map_err(jaxpr_err_to_core)?
        };
        let mut all_args = Vec::with_capacity(consts.len() + args.len());
        all_args.extend(consts);
        all_args.extend(args.iter().cloned());
        let parent: CoreIrValue = Arc::new(dyn_trace);
        let packed = ad_checkpoint::remat_bind(
            &all_args,
            inner_no_consts,
            self.options.prevent_cse,
            false,
            self.options.policy.clone(),
            Some(&parent),
            &ApiAdProvider,
        )?;
        ad::unpack_multi_values(&packed)
    }

    pub fn call1(&self, x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
        JaxCallable::call1(self, x)
    }
}

impl<F: JaxCallable> JaxCallable for RematFn<F> {
    fn call_values(&self, args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
        self.call(args)
    }
}

// ---------------------------------------------------------------------------
// Device & backend helpers (backward-compatible)
// ---------------------------------------------------------------------------

