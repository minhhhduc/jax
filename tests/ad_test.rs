use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use indexmap::IndexMap;
use jax::_src::ad_util::{self, AdUtilProvider, SymbolicZero, Zero};
use jax::_src::core::{
    AbstractValue, AbstractValueRef, Atom, CoreIrError, CoreIrValue, EvalOutput, Jaxpr,
    JaxprConstructionRuntime, JaxprEqn, JaxprEqnContext, JaxprEqnContextProvider,
    JaxprEvalProvider, JaxprParams, JaxprTuple, Primitive, PrimitiveCallback, PrimitiveRef,
    SourceError, SourceErrorClass, TraceTag, Var, eval_jaxpr, new_jaxpr_eqn,
};
use jax::_src::effects::Effects;
use jax::_src::interpreters::ad::{
    AdProvider, CustomLinBwd, CustomVJPException, GradAccum, LinearizeCallOutput, UndefinedPrimal,
    backward_pass, backward_pass3, bind_primitive_with_parent, call_transpose, custom_lin_p,
    defbilinear, defjvp, defjvp_zero, defjvp2, deflinear, deflinear2, get_primitive_transpose,
    identity, is_undefined_primal, jvp, jvp_process_primitive, jvp_subtrace_2, linearize,
    linearize_jaxpr, linearize_process_primitive, linearize_subtrace_2,
    raise_custom_vjp_error_on_jvp, register_fancy_transpose, vjp_node,
};
use jax::_src::interpreters::partial_eval::{
    FwdSpec, Instantiate, PartialEvalEvalRuntime, PartialEvalRuntime, PartialEvalValueProvider,
    partial_eval_jaxpr_nounits, partial_eval_jaxpr_nounits_fwd,
};
use jax::_src::linear_util::{DebugInfo, ResultPaths};
use jax::_src::source_info_util::{NameStack, SourceInfo, new_source_info};
use jax::_src::tree_util::{tree_flatten, tree_unflatten};

#[derive(Clone, Debug, PartialEq)]
struct ScalarF64Aval;

impl AbstractValue for ScalarF64Aval {
    fn concrete_type_id(&self) -> Option<TypeId> {
        Some(TypeId::of::<ScalarF64Aval>())
    }

    fn to_tangent_aval(&self) -> Result<AbstractValueRef, CoreIrError> {
        Ok(f64_aval())
    }

    fn to_ct_aval(&self) -> Result<AbstractValueRef, CoreIrError> {
        Ok(f64_aval())
    }

    fn source_repr(&self) -> Result<String, SourceError> {
        Ok("f64[]".to_owned())
    }
}

fn f64_aval() -> AbstractValueRef {
    static AVAL: OnceLock<AbstractValueRef> = OnceLock::new();
    AVAL.get_or_init(|| AbstractValueRef::new(ScalarF64Aval))
        .clone()
}

fn f64_val(x: &CoreIrValue) -> f64 {
    *(&**x as &dyn Any).downcast_ref::<f64>().unwrap()
}

fn f64_arc(x: f64) -> CoreIrValue {
    Arc::new(x)
}

struct TestAdProvider {
    checks: bool,
    prims: HashMap<usize, Primitive>,
}

impl TestAdProvider {
    fn new(prims: Vec<Primitive>) -> Self {
        ad_util::register_raw_jaxval_adder(
            TypeId::of::<f64>(),
            Arc::new(|x, y| Ok(f64_arc(f64_val(x) + f64_val(y)))),
        );
        ad_util::register_aval_zeros_liker(
            TypeId::of::<ScalarF64Aval>(),
            Arc::new(|_| Ok(f64_arc(0.0))),
        );
        let mut map = HashMap::new();
        for p in prims {
            map.insert(p.allocation_id(), p);
        }
        Self {
            checks: true,
            prims: map,
        }
    }
}

impl AdUtilProvider for TestAdProvider {
    fn typeof_val(&self, val: &CoreIrValue) -> Result<AbstractValueRef, CoreIrError> {
        if (&**val as &dyn Any).downcast_ref::<f64>().is_some() {
            return Ok(f64_aval());
        }
        Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::TypeError,
            "expected f64 in TestAdProvider",
        )))
    }

    fn valid_jaxtype(&self, val: &CoreIrValue) -> bool {
        (&**val as &dyn Any).downcast_ref::<f64>().is_some()
    }
}

impl PartialEvalValueProvider for TestAdProvider {
    fn typeof_val(&self, val: &CoreIrValue) -> Result<AbstractValueRef, CoreIrError> {
        AdUtilProvider::typeof_val(self, val)
    }

    fn valid_jaxtype(&self, val: &CoreIrValue) -> bool {
        AdUtilProvider::valid_jaxtype(self, val)
    }

    fn is_literalable(&self, val: &CoreIrValue) -> bool {
        (&**val as &dyn Any).downcast_ref::<f64>().is_some()
    }
}

impl JaxprConstructionRuntime for TestAdProvider {
    fn enable_checks(&self) -> bool {
        self.checks
    }
}

impl jax::_src::interpreters::partial_eval::DceProvider for TestAdProvider {}

impl PartialEvalEvalRuntime for TestAdProvider {
    fn eval_primitive(
        &self,
        primitive: &PrimitiveRef,
        args: &[CoreIrValue],
        params: &JaxprParams,
    ) -> Result<CoreIrValue, CoreIrError> {
        AdProvider::eval_primitive(self, primitive, args, params)
    }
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

fn empty_ctx() -> JaxprEqnContext {
    JaxprEqnContext::new(&EmptyCtxProvider).unwrap()
}

impl PartialEvalRuntime for TestAdProvider {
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

impl AdProvider for TestAdProvider {
    fn eval_primitive(
        &self,
        primitive: &PrimitiveRef,
        args: &[CoreIrValue],
        params: &JaxprParams,
    ) -> Result<CoreIrValue, CoreIrError> {
        if primitive.name().as_deref().ok() == Some("remat") {
            let jaxpr = params
                .read()
                .unwrap()
                .get("jaxpr")
                .unwrap()
                .downcast_ref::<Jaxpr>()
                .unwrap()
                .clone();
            let consts = jaxpr.consts().read().unwrap().clone();
            let mut bridge = AdEvalBridge(self);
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
        if let Some(p) = primitive.as_primitive() {
            return p.call_impl(args, params);
        }
        if let Some(p) = self.prims.get(&primitive.allocation_id()) {
            return p.call_impl(args, params);
        }
        Err(CoreIrError::Source(SourceError::new(
            SourceErrorClass::NotImplementedError,
            "unknown primitive in TestAdProvider",
        )))
    }
}

struct AdEvalBridge<'a>(&'a TestAdProvider);

impl JaxprEvalProvider for AdEvalBridge<'_> {
    fn bind_primitive(
        &mut self,
        eqn: &JaxprEqn,
        args: &[CoreIrValue],
        bind_params: JaxprParams,
        _source_info: &SourceInfo,
    ) -> Result<EvalOutput, CoreIrError> {
        let out = AdProvider::eval_primitive(self.0, &eqn.primitive(), args, &bind_params)?;
        if eqn.primitive().multiple_results() {
            let t = (&*out as &dyn Any).downcast_ref::<JaxprTuple>().unwrap();
            Ok(EvalOutput::Multiple(t.items().to_vec()))
        } else {
            Ok(EvalOutput::Single(out))
        }
    }
}

fn make_scalar_unary_prim(name: &str, f: fn(f64) -> f64) -> Primitive {
    let p = Primitive::new(name);
    let impl_cb: PrimitiveCallback = Arc::new(move |args, _| Ok(f64_arc(f(f64_val(&args[0])))));
    let abs_cb: PrimitiveCallback = Arc::new(|_, _| Ok(Arc::new(f64_aval()) as CoreIrValue));
    p.def_impl(impl_cb);
    p.def_abstract_eval(abs_cb);
    p
}

fn make_scalar_binary_prim(name: &str, f: fn(f64, f64) -> f64) -> Primitive {
    let p = Primitive::new(name);
    let impl_cb: PrimitiveCallback =
        Arc::new(move |args, _| Ok(f64_arc(f(f64_val(&args[0]), f64_val(&args[1])))));
    let abs_cb: PrimitiveCallback = Arc::new(|_, _| Ok(Arc::new(f64_aval()) as CoreIrValue));
    p.def_impl(impl_cb);
    p.def_abstract_eval(abs_cb);
    p
}

struct MathPrims {
    add: Primitive,
    mul: Primitive,
    neg: Primitive,
    sin: Primitive,
    cos: Primitive,
    square: Primitive,
    zero_jvp_const: Primitive,
    no_jvp: Primitive,
}

fn setup_math_prims() -> (MathPrims, TestAdProvider) {
    let add = make_scalar_binary_prim("add", |a, b| a + b);
    let mul = make_scalar_binary_prim("mul", |a, b| a * b);
    let neg = make_scalar_unary_prim("neg", |a| -a);
    let sin = make_scalar_unary_prim("sin", f64::sin);
    let cos = make_scalar_unary_prim("cos", f64::cos);
    let square = make_scalar_unary_prim("square", |a| a * a);
    let zero_jvp_const = make_scalar_unary_prim("floor", f64::floor);
    let no_jvp = make_scalar_unary_prim("opaque_step", |a| a + 1.0);

    // deflinear / deflinear2
    let neg_t = neg.clone();
    deflinear(
        &neg,
        Arc::new(move |ct, _args, _params, prov| {
            let r = bind_primitive_with_parent(
                None,
                &PrimitiveRef::from(&neg_t),
                &[ct],
                &JaxprParams::default(),
                prov,
            )?;
            Ok(vec![Some(r)])
        }),
    );
    deflinear2(
        &add,
        Arc::new(|ct, _args, _params, _prov| Ok(vec![Some(Arc::clone(&ct)), Some(ct)])),
    );

    // defbilinear on mul
    let mul_l = mul.clone();
    let mul_r = mul.clone();
    defbilinear(
        &mul,
        Arc::new(move |ct, _x, y, params, prov| {
            bind_primitive_with_parent(
                None,
                &PrimitiveRef::from(&mul_l),
                &[ct, Arc::clone(y)],
                params,
                prov,
            )
        }),
        Arc::new(move |ct, x, _y, params, prov| {
            bind_primitive_with_parent(
                None,
                &PrimitiveRef::from(&mul_r),
                &[Arc::clone(x), ct],
                params,
                prov,
            )
        }),
    );

    // defjvp for sin / cos
    let cos_p = cos.clone();
    let mul_p1 = mul.clone();
    defjvp(
        &sin,
        vec![Some(Arc::new(move |parent, g, primals, params, prov| {
            let c = bind_primitive_with_parent(
                parent,
                &PrimitiveRef::from(&cos_p),
                &[Arc::clone(&primals[0])],
                params,
                prov,
            )?;
            bind_primitive_with_parent(parent, &PrimitiveRef::from(&mul_p1), &[g, c], params, prov)
        }))],
    );
    let sin_p = sin.clone();
    let neg_p2 = neg.clone();
    let mul_p2 = mul.clone();
    defjvp(
        &cos,
        vec![Some(Arc::new(move |parent, g, primals, params, prov| {
            let s = bind_primitive_with_parent(
                parent,
                &PrimitiveRef::from(&sin_p),
                &[Arc::clone(&primals[0])],
                params,
                prov,
            )?;
            let ns = bind_primitive_with_parent(
                parent,
                &PrimitiveRef::from(&neg_p2),
                &[s],
                params,
                prov,
            )?;
            bind_primitive_with_parent(parent, &PrimitiveRef::from(&mul_p2), &[g, ns], params, prov)
        }))],
    );

    // defjvp2 for square: d/dx(x^2) = 2 * x * dx (also exercises val_out binding)
    let mul_p3 = mul.clone();
    defjvp2(
        &square,
        vec![Some(Arc::new(
            move |parent, g, _val_out, primals, params, prov| {
                let two_x = bind_primitive_with_parent(
                    parent,
                    &PrimitiveRef::from(&mul_p3),
                    &[f64_arc(2.0), Arc::clone(&primals[0])],
                    params,
                    prov,
                )?;
                bind_primitive_with_parent(
                    parent,
                    &PrimitiveRef::from(&mul_p3),
                    &[two_x, g],
                    params,
                    prov,
                )
            },
        ))],
    );

    defjvp_zero(&zero_jvp_const);

    let all = vec![
        add.clone(),
        mul.clone(),
        neg.clone(),
        sin.clone(),
        cos.clone(),
        square.clone(),
        zero_jvp_const.clone(),
        no_jvp.clone(),
    ];
    let pr = MathPrims {
        add,
        mul,
        neg,
        sin,
        cos,
        square,
        zero_jvp_const,
        no_jvp,
    };
    (pr, TestAdProvider::new(all))
}

#[test]
fn jvp_first_and_second_order_and_zero_shortcircuit_work() {
    let (p, prov) = setup_math_prims();
    let empty = JaxprParams::default();

    // f(x, y) = x * sin(x) + square(y) + floor(x)
    // df/dx = sin(x) + x*cos(x), df/dy = 2*y
    let (primals, tangents) = jvp(
        |trace, args| {
            let tv: CoreIrValue = Arc::new(trace.clone());
            let sx = jvp_process_primitive(
                trace,
                &PrimitiveRef::from(&p.sin),
                &[Arc::clone(&args[0])],
                &empty,
                &prov,
            )?
            .pop()
            .unwrap();
            let xsx = bind_primitive_with_parent(
                Some(&tv),
                &PrimitiveRef::from(&p.mul),
                &[Arc::clone(&args[0]), sx],
                &empty,
                &prov,
            )?;
            let sqy = bind_primitive_with_parent(
                Some(&tv),
                &PrimitiveRef::from(&p.square),
                &[Arc::clone(&args[1])],
                &empty,
                &prov,
            )?;
            let fl = bind_primitive_with_parent(
                Some(&tv),
                &PrimitiveRef::from(&p.zero_jvp_const),
                &[Arc::clone(&args[0])],
                &empty,
                &prov,
            )?;
            let sum1 = bind_primitive_with_parent(
                Some(&tv),
                &PrimitiveRef::from(&p.add),
                &[xsx, sqy],
                &empty,
                &prov,
            )?;
            let total = bind_primitive_with_parent(
                Some(&tv),
                &PrimitiveRef::from(&p.add),
                &[sum1, fl],
                &empty,
                &prov,
            )?;
            Ok(vec![total])
        },
        None,
        &[f64_arc(2.0), f64_arc(3.0)],
        &[f64_arc(1.0), f64_arc(0.5)],
        &[true],
        &prov,
    )
    .unwrap();

    let expected_p = 2.0 * 2.0_f64.sin() + 9.0 + 2.0;
    let expected_t = (2.0_f64.sin() + 2.0 * 2.0_f64.cos()) * 1.0 + 6.0 * 0.5;
    assert!((f64_val(&primals[0]) - expected_p).abs() < 1e-12);
    assert!((f64_val(&tangents[0]) - expected_t).abs() < 1e-12);

    // Zero tangent skips JVP rule even for `no_jvp`.
    let zero = Arc::new(Zero::new(f64_aval())) as CoreIrValue;
    let (zp, zt) = jvp(
        |trace, args| {
            let tv: CoreIrValue = Arc::new(trace.clone());
            let out = bind_primitive_with_parent(
                Some(&tv),
                &PrimitiveRef::from(&p.no_jvp),
                &[Arc::clone(&args[0])],
                &empty,
                &prov,
            )?;
            Ok(vec![out])
        },
        None,
        &[f64_arc(4.0)],
        &[zero],
        &[false],
        &prov,
    )
    .unwrap();
    assert!((f64_val(&zp[0]) - 5.0).abs() < 1e-12);
    assert!((&*zt[0] as &dyn Any).downcast_ref::<Zero>().is_some());

    // Nested jvp: d^2/dx^2 (x * x * x) at x=2 -> 6*x = 12
    let (p2, t2) = jvp(
        |outer_t, outer_args| {
            let outer_tv: CoreIrValue = Arc::new(outer_t.clone());
            let (_inner_p, inner_tan) = jvp(
                |inner_t, inner_args| {
                    let inner_tv: CoreIrValue = Arc::new(inner_t.clone());
                    let x2 = bind_primitive_with_parent(
                        Some(&inner_tv),
                        &PrimitiveRef::from(&p.mul),
                        &[Arc::clone(&inner_args[0]), Arc::clone(&inner_args[0])],
                        &empty,
                        &prov,
                    )?;
                    let x3 = bind_primitive_with_parent(
                        Some(&inner_tv),
                        &PrimitiveRef::from(&p.mul),
                        &[x2, Arc::clone(&inner_args[0])],
                        &empty,
                        &prov,
                    )?;
                    Ok(vec![x3])
                },
                Some(&outer_tv),
                &[Arc::clone(&outer_args[0])],
                &[f64_arc(1.0)],
                &[true],
                &prov,
            )?;
            Ok(inner_tan)
        },
        None,
        &[f64_arc(2.0)],
        &[f64_arc(1.0)],
        &[true],
        &prov,
    )
    .unwrap();
    assert!((f64_val(&p2[0]) - 12.0).abs() < 1e-12);
    assert!((f64_val(&t2[0]) - 12.0).abs() < 1e-12);

    // Direct test of `cos` and `neg`: d/dx (-cos(x)) = sin(x)
    let (nc_p, nc_t) = jvp(
        |trace, args| {
            let tv: CoreIrValue = Arc::new(trace.clone());
            let c = bind_primitive_with_parent(
                Some(&tv),
                &PrimitiveRef::from(&p.cos),
                &[Arc::clone(&args[0])],
                &empty,
                &prov,
            )?;
            let nc = bind_primitive_with_parent(
                Some(&tv),
                &PrimitiveRef::from(&p.neg),
                &[c],
                &empty,
                &prov,
            )?;
            Ok(vec![nc])
        },
        None,
        &[f64_arc(1.5)],
        &[f64_arc(2.0)],
        &[true],
        &prov,
    )
    .unwrap();
    assert!((f64_val(&nc_p[0]) + 1.5_f64.cos()).abs() < 1e-12);
    assert!((f64_val(&nc_t[0]) - 2.0 * 1.5_f64.sin()).abs() < 1e-12);
}

#[test]
fn jvp_jaxpr_linearize_jaxpr_and_backward_pass_compute_exact_gradients() {
    let (p, prov) = setup_math_prims();
    let dbg = DebugInfo::new(
        "test",
        "f",
        Some(vec!["x".to_owned(), "y".to_owned()]),
        ResultPaths::known(["out"]),
    );
    let x = Var::new(f64_aval());
    let y = Var::new(f64_aval());
    let x2 = Var::new(f64_aval());
    let xy = Var::new(f64_aval());
    let out = Var::new(f64_aval());
    let eqns = vec![
        new_jaxpr_eqn(
            vec![Atom::Var(x.clone()), Atom::Var(x.clone())],
            vec![x2.clone()],
            PrimitiveRef::from(&p.mul),
            JaxprParams::default(),
            Effects::new(),
            Some(new_source_info()),
            empty_ctx(),
        ),
        new_jaxpr_eqn(
            vec![Atom::Var(x.clone()), Atom::Var(y.clone())],
            vec![xy.clone()],
            PrimitiveRef::from(&p.mul),
            JaxprParams::default(),
            Effects::new(),
            Some(new_source_info()),
            empty_ctx(),
        ),
        new_jaxpr_eqn(
            vec![Atom::Var(x2), Atom::Var(xy)],
            vec![out.clone()],
            PrimitiveRef::from(&p.add),
            JaxprParams::default(),
            Effects::new(),
            Some(new_source_info()),
            empty_ctx(),
        ),
    ];
    let jaxpr = Jaxpr::new_normal(
        &prov,
        Vec::new(),
        vec![x, y],
        vec![Atom::Var(out)],
        eqns,
        Effects::new(),
        Some(dbg),
        false,
        None,
    )
    .unwrap();

    // 1. jvp_jaxpr + rearrange_binders
    let (jvp_jx, out_nz) =
        jax::macros::_src::interpreters::ad::jvp_jaxpr!(&jaxpr, &[true, true], &[false], &prov)
            .unwrap();
    assert_eq!(out_nz, vec![true]);
    let jvp_eval = eval_jaxpr(
        &jvp_jx,
        &[],
        &[f64_arc(3.0), f64_arc(4.0), f64_arc(1.0), f64_arc(2.0)],
        true,
        &mut AdEvalBridge(&prov),
    )
    .unwrap();
    // f(3,4) = 9 + 12 = 21; df = (2*3 + 4)*1 + 3*2 = 10 + 6 = 16
    assert!((f64_val(&jvp_eval[0]) - 21.0).abs() < 1e-12);
    assert!((f64_val(&jvp_eval[1]) - 16.0).abs() < 1e-12);

    let reordered = jax::macros::_src::interpreters::ad::rearrange_binders!(
        &jvp_jx,
        &[1, 1],
        &[1, 1],
        &[1],
        &[1],
        &prov
    )
    .unwrap();
    assert_eq!(reordered.invars().read().unwrap().len(), 4);

    // 2. linearize_jaxpr + backward_pass3 (VJP: d/dx (x^2 + x*y) = 2x + y, d/dy = x)
    let lin = linearize_jaxpr(&jaxpr, &[true, true], &[false], &[true, true], true, &prov).unwrap();
    assert_eq!(lin.out_nonzeros, vec![true]);
    let fwd_outs = eval_jaxpr(
        &lin.fwd_jaxpr,
        &lin.fwd_jaxpr.consts().read().unwrap().clone(),
        &[f64_arc(3.0), f64_arc(4.0)],
        true,
        &mut AdEvalBridge(&prov),
    )
    .unwrap();
    assert!((f64_val(&fwd_outs[0]) - 21.0).abs() < 1e-12);

    // Build tangent args: forwarded residuals resolved from [3.0, 4.0] + undefined primals
    let mut tangent_primals = Vec::new();
    let mut extra_res = fwd_outs[1..].iter();
    for f in &lin.fwds {
        match f {
            Some(idx) => tangent_primals.push(if *idx == 0 {
                f64_arc(3.0)
            } else {
                f64_arc(4.0)
            }),
            None => tangent_primals.push(Arc::clone(extra_res.next().unwrap())),
        }
    }
    tangent_primals.push(Arc::new(UndefinedPrimal::new(f64_aval())));
    tangent_primals.push(Arc::new(UndefinedPrimal::new(f64_aval())));

    let (cts_out, _) = backward_pass(
        &lin.tangent_jaxpr,
        true,
        &[],
        &tangent_primals,
        &[f64_arc(1.0)],
        &prov,
    )
    .unwrap();
    let n_res = lin.fwds.len();
    assert!((f64_val(&cts_out[n_res]) - 10.0).abs() < 1e-12); // 2*3 + 4
    assert!((f64_val(&cts_out[n_res + 1]) - 3.0).abs() < 1e-12); // x = 3

    // Also test call_transpose directly
    let ct2 = call_transpose(&lin.tangent_jaxpr, &tangent_primals, &[f64_arc(2.0)], &prov).unwrap();
    assert!((f64_val(&ct2[n_res]) - 20.0).abs() < 1e-12);
    assert!((f64_val(&ct2[n_res + 1]) - 6.0).abs() < 1e-12);
}

#[test]
fn custom_lin_fancy_transpose_logs_and_errors_work() {
    let (_p, prov) = setup_math_prims();
    // custom_lin_p rejects JVP
    let err = custom_lin_p()
        .call_impl(&[], &JaxprParams::default())
        .unwrap_err();
    assert_eq!(err.source_class(), Some(SourceErrorClass::TypeError));
    assert!(
        err.to_string()
            .contains("can't apply forward-mode autodiff")
    );

    // missing transpose rule produces NotImplementedError
    let missing = Primitive::new("no_transpose");
    let t_err = get_primitive_transpose(&PrimitiveRef::from(&missing))
        .err()
        .unwrap();
    assert_eq!(
        t_err.source_class(),
        Some(SourceErrorClass::NotImplementedError)
    );

    // custom_lin_p in backward_pass3 merges logs and rejects duplicate keys
    let logged_p = Primitive::new("logged_lin");
    logged_p.set_multiple_results(false);
    let abs_cb: PrimitiveCallback = Arc::new(|_, _| Ok(Arc::new(f64_aval()) as CoreIrValue));
    logged_p.def_abstract_eval(abs_cb);
    register_fancy_transpose(
        &logged_p,
        Arc::new(|ct, args, params, _prov| {
            let map = params.read().unwrap();
            let key = map
                .get("log_key")
                .unwrap()
                .downcast_ref::<String>()
                .unwrap()
                .clone();
            if let Some(acc) = (&*args[0] as &dyn Any).downcast_ref::<GradAccum>() {
                acc.accum(Some(ct), _prov)?;
            }
            let mut log = IndexMap::new();
            log.insert(key, f64_arc(42.0));
            Ok(Some(log))
        }),
    );

    let x = Var::new(f64_aval());
    let mid = Var::new(f64_aval());
    let out = Var::new(f64_aval());
    let mut p1 = IndexMap::new();
    p1.insert(
        "log_key".to_owned(),
        Arc::new("k1".to_owned()) as CoreIrValue,
    );
    let mut p2 = IndexMap::new();
    p2.insert(
        "log_key".to_owned(),
        Arc::new("k2".to_owned()) as CoreIrValue,
    );

    let jx = Jaxpr::new_normal(
        &prov,
        Vec::new(),
        vec![x.clone()],
        vec![Atom::Var(out.clone())],
        vec![
            new_jaxpr_eqn(
                vec![Atom::Var(x.clone())],
                vec![mid.clone()],
                PrimitiveRef::from(&logged_p),
                Arc::new(std::sync::RwLock::new(p1.clone())),
                Effects::new(),
                Some(new_source_info()),
                empty_ctx(),
            ),
            new_jaxpr_eqn(
                vec![Atom::Var(mid.clone())],
                vec![out.clone()],
                PrimitiveRef::from(&logged_p),
                Arc::new(std::sync::RwLock::new(p2)),
                Effects::new(),
                Some(new_source_info()),
                empty_ctx(),
            ),
        ],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();

    let acc_in = GradAccum::val(f64_aval(), None, &prov).unwrap();
    let logs = backward_pass3(
        &jx,
        false,
        &[],
        &[Arc::new(acc_in.clone())],
        &[f64_arc(5.0)],
        &prov,
    )
    .unwrap();
    assert_eq!(f64_val(&acc_in.freeze(&prov).unwrap()), 5.0);
    assert_eq!(f64_val(&logs["k1"]), 42.0);
    assert_eq!(f64_val(&logs["k2"]), 42.0);

    // Duplicate log key error
    let dup_jx = Jaxpr::new_normal(
        &prov,
        Vec::new(),
        vec![x.clone()],
        vec![Atom::Var(out.clone())],
        vec![
            new_jaxpr_eqn(
                vec![Atom::Var(x)],
                vec![mid.clone()],
                PrimitiveRef::from(&logged_p),
                Arc::new(std::sync::RwLock::new(p1.clone())),
                Effects::new(),
                Some(new_source_info()),
                empty_ctx(),
            ),
            new_jaxpr_eqn(
                vec![Atom::Var(mid)],
                vec![out],
                PrimitiveRef::from(&logged_p),
                Arc::new(std::sync::RwLock::new(p1)),
                Effects::new(),
                Some(new_source_info()),
                empty_ctx(),
            ),
        ],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let acc_dup = Arc::new(GradAccum::val(f64_aval(), None, &prov).unwrap()) as CoreIrValue;
    let dup_err =
        backward_pass3(&dup_jx, false, &[], &[acc_dup], &[f64_arc(1.0)], &prov).unwrap_err();
    assert_eq!(dup_err.source_class(), Some(SourceErrorClass::ValueError));
    assert!(
        dup_err
            .to_string()
            .contains("Duplicate backward-pass log key")
    );

    // custom_lin_p fancy transpose via CustomLinBwd with symbolic zeros
    let clin_res = Var::new(f64_aval());
    let clin_tan = Var::new(f64_aval());
    let clin_out = Var::new(f64_aval());
    let mut clin_params = IndexMap::new();
    clin_params.insert("num_res".to_owned(), Arc::new(1_usize) as CoreIrValue);
    clin_params.insert(
        "out_avals".to_owned(),
        Arc::new(JaxprTuple::new(vec![Arc::new(f64_aval())])) as CoreIrValue,
    );
    clin_params.insert("symbolic_zeros".to_owned(), Arc::new(true) as CoreIrValue);
    clin_params.insert("in_zeros".to_owned(), Arc::new(vec![false]) as CoreIrValue);
    clin_params.insert(
        "bwd".to_owned(),
        Arc::new(CustomLinBwd {
            func_name: "my_bwd".to_owned(),
            callback: Arc::new(|res, cts_out, _prov| {
                let sym = (&*cts_out[0] as &dyn Any).downcast_ref::<SymbolicZero>();
                let r = f64_val(&res[0]);
                let ct = if sym.is_some() {
                    0.0
                } else {
                    f64_val(&cts_out[0])
                };
                let mut l = IndexMap::new();
                l.insert("custom".to_owned(), f64_arc(r));
                Ok((vec![f64_arc(r * ct)], Some(l)))
            }),
        }) as CoreIrValue,
    );
    let clin_jx = Jaxpr::new_normal(
        &prov,
        Vec::new(),
        vec![clin_res.clone(), clin_tan.clone()],
        vec![Atom::Var(clin_out.clone())],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(clin_res), Atom::Var(clin_tan)],
            vec![clin_out],
            PrimitiveRef::from(custom_lin_p()),
            Arc::new(std::sync::RwLock::new(clin_params)),
            Effects::new(),
            Some(new_source_info()),
            empty_ctx(),
        )],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let acc_clin = GradAccum::val(f64_aval(), None, &prov).unwrap();
    let clin_logs = backward_pass3(
        &clin_jx,
        false,
        &[],
        &[f64_arc(3.0), Arc::new(acc_clin.clone())],
        &[f64_arc(7.0)],
        &prov,
    )
    .unwrap();
    assert_eq!(f64_val(&acc_clin.freeze(&prov).unwrap()), 21.0);
    assert_eq!(f64_val(&clin_logs["custom"]), 3.0);

    // UndefinedPrimal RustTree round-trip & vjp_node & CustomVJPException
    let up = Arc::new(UndefinedPrimal::new(f64_aval())) as CoreIrValue;
    assert!(is_undefined_primal(&up));
    let (leaves, td) = tree_flatten(&up, None).unwrap();
    assert!(leaves.is_empty());
    let rt = tree_unflatten(&td, leaves).unwrap();
    assert!(is_undefined_primal(&rt));

    let vnode = vjp_node(&logged_p);
    assert!(vnode.repr().starts_with("vjp_node["));
    assert!(
        CustomVJPException::new()
            .to_string()
            .contains("closed-over value")
    );
}

#[test]
fn linearize_returns_primals_zeros_jaxpr_and_consts() {
    let (p, prov) = setup_math_prims();
    let empty = JaxprParams::default();

    // f(x) = sin(x) at x = 3: primal sin(3), tangent dx -> cos(3) * dx.
    let lin = linearize(
        |trace, args| {
            let out = linearize_process_primitive(
                trace,
                &PrimitiveRef::from(&p.sin),
                &[Arc::clone(&args[0])],
                &empty,
                &prov,
            )?
            .pop()
            .unwrap();
            Ok(LinearizeCallOutput {
                outputs: vec![out],
                aux: Vec::new(),
            })
        },
        None,
        &[f64_arc(3.0)],
        false,
        false,
        None,
        &prov,
    )
    .unwrap();

    assert!((f64_val(&lin.out_primals[0]) - 3.0_f64.sin()).abs() < 1e-12);
    assert_eq!(lin.out_zeros, vec![false]);
    assert!(lin.structured_residuals.is_empty());
    assert!(lin.auxs.is_empty());
    let invars = lin.jaxpr.invars().read().unwrap().len();
    let outvars = lin.jaxpr.outvars().read().unwrap().len();
    assert_eq!(invars, lin.consts.len() + 1);
    assert_eq!(outvars, 1);

    let tangent_out = eval_jaxpr(
        &lin.jaxpr,
        &lin.consts,
        &[f64_arc(1.0)],
        true,
        &mut AdEvalBridge(&prov),
    )
    .unwrap();
    assert!((f64_val(&tangent_out[0]) - 3.0_f64.cos()).abs() < 1e-12);

    // A zero-tangent input produces an all-zero output pattern and no tangent
    // computation for that trace.
    let zero_lin = linearize(
        |trace, args| {
            let out = linearize_process_primitive(
                trace,
                &PrimitiveRef::from(&p.sin),
                &[Arc::clone(&args[0])],
                &empty,
                &prov,
            )?
            .pop()
            .unwrap();
            Ok(LinearizeCallOutput {
                outputs: vec![out],
                aux: Vec::new(),
            })
        },
        None,
        &[f64_arc(1.5)],
        false,
        false,
        Some(&[false]),
        &prov,
    )
    .unwrap();
    assert!((f64_val(&zero_lin.out_primals[0]) - 1.5_f64.sin()).abs() < 1e-12);
    assert_eq!(zero_lin.out_zeros, vec![true]);
    assert!(zero_lin.consts.is_empty());

    assert_eq!(f64_val(&identity(f64_arc(2.5))), 2.5);

    // Aux outputs are stripped of LinearizeTracers from this trace.
    let aux_lin = linearize(
        |trace, args| {
            let out = linearize_process_primitive(
                trace,
                &PrimitiveRef::from(&p.sin),
                &[Arc::clone(&args[0])],
                &empty,
                &prov,
            )?
            .pop()
            .unwrap();
            Ok(LinearizeCallOutput {
                outputs: vec![out],
                aux: vec![Arc::clone(&args[0])],
            })
        },
        None,
        &[f64_arc(0.75)],
        true,
        false,
        None,
        &prov,
    )
    .unwrap();
    assert_eq!(aux_lin.auxs.len(), 1);
    assert_eq!(f64_val(&aux_lin.auxs[0]), 0.75);

    let err = raise_custom_vjp_error_on_jvp();
    assert_eq!(
        err.to_string(),
        "can't apply forward-mode autodiff (jvp) to a custom_vjp function."
    );
}

#[test]
fn partial_eval_jaxpr_nounits_splits_known_and_unknown_parts() {
    let (p, prov) = setup_math_prims();
    let dbg = DebugInfo::new(
        "test",
        "f",
        Some(vec!["a".to_owned(), "b".to_owned()]),
        ResultPaths::known(["c", "f"]),
    );
    let a = Var::new(f64_aval());
    let b = Var::new(f64_aval());
    let c = Var::new(f64_aval());
    let d = Var::new(f64_aval());
    let f = Var::new(f64_aval());
    let eqns = vec![
        new_jaxpr_eqn(
            vec![Atom::Var(a.clone())],
            vec![c.clone()],
            PrimitiveRef::from(&p.sin),
            JaxprParams::default(),
            Effects::new(),
            Some(new_source_info()),
            empty_ctx(),
        ),
        new_jaxpr_eqn(
            vec![Atom::Var(c.clone())],
            vec![d.clone()],
            PrimitiveRef::from(&p.neg),
            JaxprParams::default(),
            Effects::new(),
            Some(new_source_info()),
            empty_ctx(),
        ),
        new_jaxpr_eqn(
            vec![Atom::Var(d.clone()), Atom::Var(b.clone())],
            vec![f.clone()],
            PrimitiveRef::from(&p.mul),
            JaxprParams::default(),
            Effects::new(),
            Some(new_source_info()),
            empty_ctx(),
        ),
    ];
    let jaxpr = Jaxpr::new_normal(
        &prov,
        Vec::new(),
        vec![a, b],
        vec![Atom::Var(c), Atom::Var(f)],
        eqns,
        Effects::new(),
        Some(dbg),
        false,
        None,
    )
    .unwrap();

    let result =
        partial_eval_jaxpr_nounits(&jaxpr, &[false, true], Instantiate::All(false), &prov).unwrap();
    assert_eq!(result.out_unknowns, vec![false, true]);
    assert_eq!(result.res_avals.len(), 1);
    assert_eq!(result.fwds, vec![None]);
    assert_eq!(result.jaxpr_known.outvars().read().unwrap().len(), 2);
    assert_eq!(result.jaxpr_unknown.invars().read().unwrap().len(), 2);
    assert_eq!(result.jaxpr_unknown.outvars().read().unwrap().len(), 1);

    // Known part: c = sin(2), residual d = -sin(2).
    let known_out = eval_jaxpr(
        &result.jaxpr_known,
        &result.jaxpr_known.consts().read().unwrap().clone(),
        &[f64_arc(2.0)],
        true,
        &mut AdEvalBridge(&prov),
    )
    .unwrap();
    assert!((f64_val(&known_out[0]) - 2.0_f64.sin()).abs() < 1e-12);
    let residual = -2.0_f64.sin();
    assert!((f64_val(&known_out[1]) - residual).abs() < 1e-12);

    // Unknown part: f = d * b evaluated from the residual and the unknown input.
    let unknown_out = eval_jaxpr(
        &result.jaxpr_unknown,
        &result.jaxpr_unknown.consts().read().unwrap().clone(),
        &[f64_arc(3.0), f64_arc(residual)],
        true,
        &mut AdEvalBridge(&prov),
    )
    .unwrap();
    assert!((f64_val(&unknown_out[0]) - residual * 3.0).abs() < 1e-12);

    // fwd=false replaces forwarded residuals with the known input value.
    let unfwd = partial_eval_jaxpr_nounits_fwd(
        &jaxpr,
        &[false, true],
        Instantiate::All(false),
        FwdSpec::All(false),
        &prov,
    )
    .unwrap();
    assert!(unfwd.fwds.iter().all(Option::is_none));
}

#[test]
fn ad_subtrace_2_helpers_expose_tagged_jvp_and_linearization() {
    let (p, prov) = setup_math_prims();
    let empty = JaxprParams::default();

    let (primals, tangents) = jvp_subtrace_2(
        |trace, args| {
            let out = jvp_process_primitive(
                trace,
                &PrimitiveRef::from(&p.sin),
                &[Arc::clone(&args[0])],
                &empty,
                &prov,
            )?
            .pop()
            .unwrap();
            Ok(vec![out])
        },
        None,
        TraceTag::new(),
        &[f64_arc(1.2)],
        &[f64_arc(2.0)],
        &prov,
    )
    .unwrap();
    assert!((f64_val(&primals[0]) - 1.2_f64.sin()).abs() < 1e-12);
    assert!((f64_val(&tangents[0]) - 2.0 * 1.2_f64.cos()).abs() < 1e-12);

    let lin = linearize_subtrace_2(
        |trace, args| {
            let out = linearize_process_primitive(
                trace,
                &PrimitiveRef::from(&p.sin),
                &[Arc::clone(&args[0])],
                &empty,
                &prov,
            )?
            .pop()
            .unwrap();
            Ok(vec![out])
        },
        false,
        TraceTag::new(),
        &[true],
        DebugInfo::new(
            "test",
            "sin",
            Some(vec!["x".to_owned()]),
            ResultPaths::Unknown,
        ),
        None,
        &[f64_arc(1.2)],
        &prov,
    )
    .unwrap();
    assert!((f64_val(&lin.out_primals[0]) - 1.2_f64.sin()).abs() < 1e-12);
    assert_eq!(lin.out_nonzeros, vec![true]);
    // The primal `cos(1.2)` folds into the tangent jaxpr as a literal, so the
    // jaxpr takes only the tangent as an input (no residuals/env needed).
    assert!(lin.ures.is_empty());
    assert!(lin.env.is_empty());
    assert!(lin.in_fwd.is_empty());
    assert!(lin.out_fwd.is_empty());
    assert!(lin.sres.is_empty());
    assert_eq!(lin.jaxpr.invars().read().unwrap().len(), 1);
    assert!(lin.jaxpr.consts().read().unwrap().is_empty());
    let out = eval_jaxpr(
        &lin.jaxpr,
        &lin.jaxpr.consts().read().unwrap().clone(),
        &[f64_arc(2.0)],
        true,
        &mut AdEvalBridge(&prov),
    )
    .unwrap();
    assert!((f64_val(&out[0]) - 2.0 * 1.2_f64.cos()).abs() < 1e-12);

    // With a primal supplied by an enclosing dynamic trace, the primal cos(x)
    // becomes a residual (forwarded from the outer trace) instead of a literal.
    let captured = std::cell::RefCell::new(None);
    let _ = jax::_src::interpreters::partial_eval::trace_to_jaxpr_dynamic(
        |outer, args| {
            let outer_trace: CoreIrValue = Arc::new(outer.clone());
            let inner = linearize_subtrace_2(
                |trace, inner_args| {
                    let value = linearize_process_primitive(
                        trace,
                        &PrimitiveRef::from(&p.sin),
                        &[Arc::clone(&inner_args[0])],
                        &empty,
                        &prov,
                    )?
                    .pop()
                    .unwrap();
                    Ok(vec![value])
                },
                false,
                TraceTag::new(),
                &[true],
                DebugInfo::new(
                    "test",
                    "sin",
                    Some(vec!["x".to_owned()]),
                    ResultPaths::Unknown,
                ),
                Some(&outer_trace),
                &[Arc::clone(&args[0])],
                &prov,
            )
            .unwrap();
            let primal = inner.out_primals[0].clone();
            captured.replace(Some(inner));
            Ok(vec![primal])
        },
        &[f64_aval()],
        None,
        false,
        false,
        DebugInfo::new("outer", "outer", None, ResultPaths::Unknown),
        None,
        &prov,
        &prov,
    )
    .unwrap();
    let inner = captured.into_inner().unwrap();
    assert_eq!(inner.ures.len(), 1);
    assert!(inner.env.is_empty());
    assert_eq!(inner.in_fwd, vec![None]);
    assert_eq!(inner.out_fwd, vec![None]);
    assert_eq!(inner.jaxpr.invars().read().unwrap().len(), 2);
}

#[test]
fn remat_jvp_rule_rematerializes_through_the_tangent_jaxpr() {
    use jax::_src::ad_checkpoint::{install_remat_rules, remat_bind};
    install_remat_rules();

    let (p, prov) = setup_math_prims();
    let x = Var::new(f64_aval());
    let y = Var::new(f64_aval());
    let jaxpr = Jaxpr::new_normal(
        &prov,
        vec![],
        vec![x.clone()],
        vec![Atom::Var(y.clone())],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(x)],
            vec![y],
            PrimitiveRef::from(&p.sin),
            JaxprParams::default(),
            Effects::new(),
            Some(new_source_info()),
            empty_ctx(),
        )],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();

    let (primals_out, tangents_out) = jvp(
        |trace, args| {
            let parent: CoreIrValue = Arc::new(trace.clone());
            let out = remat_bind(
                &[Arc::clone(&args[0])],
                jaxpr.clone(),
                true,
                false,
                None,
                Some(&parent),
                &prov,
            )?;
            jax::_src::interpreters::ad::unpack_multi_values(&out)
        },
        None,
        &[f64_arc(1.2)],
        &[f64_arc(2.0)],
        &[true],
        &prov,
    )
    .unwrap();
    assert!((f64_val(&primals_out[0]) - 1.2_f64.sin()).abs() < 1e-12);
    assert!((f64_val(&tangents_out[0]) - 2.0 * 1.2_f64.cos()).abs() < 1e-12);
}

#[test]
fn remat_dce_prunes_dead_remat_equations_and_inputs() {
    use jax::_src::ad_checkpoint::remat_dce;
    use jax::_src::core::primitive;

    let (p, prov) = setup_math_prims();
    let x = Var::new(f64_aval());
    let y = Var::new(f64_aval());
    let out = Var::new(f64_aval());
    let jaxpr = Jaxpr::new_normal(
        &prov,
        vec![],
        vec![x.clone(), y.clone()],
        vec![Atom::Var(out.clone())],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(x.clone()), Atom::Var(y.clone())],
            vec![out.clone()],
            PrimitiveRef::from(&p.mul),
            JaxprParams::default(),
            Effects::new(),
            Some(new_source_info()),
            empty_ctx(),
        )],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let mut params = indexmap::IndexMap::new();
    params.insert("jaxpr".to_owned(), Arc::new(jaxpr.clone()) as CoreIrValue);
    params.insert("prevent_cse".to_owned(), Arc::new(true) as CoreIrValue);
    let eqn = new_jaxpr_eqn(
        vec![Atom::Var(x.clone()), Atom::Var(y.clone())],
        vec![out.clone()],
        PrimitiveRef::from(&primitive("custom_call")),
        Arc::new(std::sync::RwLock::new(params)),
        Effects::new(),
        Some(new_source_info()),
        empty_ctx(),
    );

    let (used_inputs, new_eqn) = remat_dce(&[true], &[true, true], &eqn, &prov, &prov).unwrap();
    assert_eq!(used_inputs, vec![true, true]);
    let new_eqn = new_eqn.expect("live remat equation stays");
    assert_eq!(new_eqn.invars().read().unwrap().len(), 2);
    assert_eq!(new_eqn.outvars().read().unwrap().len(), 1);

    // Unused outputs with no effects delete the whole equation.
    let (used_inputs, new_eqn) = remat_dce(&[false], &[true, true], &eqn, &prov, &prov).unwrap();
    assert_eq!(used_inputs, vec![false, false]);
    assert!(new_eqn.is_none());

    // An unused input is pruned when the output stays live.
    let unused_jaxpr = Jaxpr::new_normal(
        &prov,
        vec![],
        vec![x.clone(), y.clone()],
        vec![Atom::Var(out.clone())],
        vec![new_jaxpr_eqn(
            vec![Atom::Var(x.clone()), Atom::Var(x.clone())],
            vec![out.clone()],
            PrimitiveRef::from(&p.mul),
            JaxprParams::default(),
            Effects::new(),
            Some(new_source_info()),
            empty_ctx(),
        )],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    let mut params = indexmap::IndexMap::new();
    params.insert("jaxpr".to_owned(), Arc::new(unused_jaxpr) as CoreIrValue);
    params.insert("prevent_cse".to_owned(), Arc::new(true) as CoreIrValue);
    let unused_eqn = new_jaxpr_eqn(
        vec![Atom::Var(x.clone()), Atom::Var(y.clone())],
        vec![out.clone()],
        PrimitiveRef::from(&primitive("custom_call")),
        Arc::new(std::sync::RwLock::new(params)),
        Effects::new(),
        Some(new_source_info()),
        empty_ctx(),
    );
    let (used_inputs, new_eqn) =
        remat_dce(&[true], &[true, true], &unused_eqn, &prov, &prov).unwrap();
    assert_eq!(used_inputs, vec![true, false]);
    let new_eqn = new_eqn.unwrap();
    assert_eq!(new_eqn.invars().read().unwrap().len(), 1);
}
