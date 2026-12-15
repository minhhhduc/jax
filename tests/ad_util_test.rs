use std::any::{Any, TypeId};
use std::sync::Arc;

use jax::_src::ad_util::{
    AdUtilProvider, SymbolicZero, Zero, a2tz, add_any_p, add_jaxvals, add_jaxvals_p,
    empty_like_aval, instantiate, p2cz, p2tz, register_aval_empty_liker, register_aval_zeros_liker,
    register_raw_jaxval_adder, replace_internal_symbolic_zeros, replace_rule_output_symbolic_zeros,
    stop_gradient_impl, stop_gradient_p, zero_from_primal, zeros_like_aval, zeros_like_jaxval,
    zeros_like_p,
};
use jax::_src::core::{
    AbstractValue, AbstractValueRef, CoreIrError, CoreIrValue, JaxprParams, JaxprTuple,
    SourceError, SourceErrorClass,
};
use jax::tree_util::{PyTreeTuple, tree_flatten, tree_unflatten};

#[derive(Clone)]
struct F32Aval {
    n: usize,
}

impl AbstractValue for F32Aval {
    fn concrete_type_id(&self) -> Option<TypeId> {
        Some(TypeId::of::<Self>())
    }

    fn to_tangent_aval(&self) -> Result<AbstractValueRef, CoreIrError> {
        Ok(AbstractValueRef::new(F32Aval { n: self.n }))
    }

    fn to_ct_aval(&self) -> Result<AbstractValueRef, CoreIrError> {
        Ok(AbstractValueRef::new(F32Aval { n: self.n }))
    }

    fn source_repr(&self) -> Result<String, SourceError> {
        Ok(format!("f32[{}]", self.n))
    }
}

#[derive(Clone, Debug, PartialEq)]
struct HostF32Vec(Vec<f32>);

#[derive(Debug)]
struct InvalidInput;

struct TestAdProvider;

impl AdUtilProvider for TestAdProvider {
    fn typeof_val(&self, val: &CoreIrValue) -> Result<AbstractValueRef, CoreIrError> {
        if let Some(v) = (&**val as &dyn Any).downcast_ref::<HostF32Vec>() {
            Ok(AbstractValueRef::new(F32Aval { n: v.0.len() }))
        } else {
            Err(CoreIrError::Source(SourceError::new(
                SourceErrorClass::TypeError,
                "invalid host array",
            )))
        }
    }

    fn valid_jaxtype(&self, val: &CoreIrValue) -> bool {
        (&**val as &dyn Any).downcast_ref::<HostF32Vec>().is_some()
    }
}

fn ensure_test_ad_registrations() {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        register_raw_jaxval_adder(
            TypeId::of::<HostF32Vec>(),
            Arc::new(|x, y| {
                let a = (&**x as &dyn Any).downcast_ref::<HostF32Vec>().unwrap();
                let b = (&**y as &dyn Any).downcast_ref::<HostF32Vec>().unwrap();
                let sum: Vec<f32> = a.0.iter().zip(b.0.iter()).map(|(l, r)| l + r).collect();
                Ok(Arc::new(HostF32Vec(sum)) as CoreIrValue)
            }),
        );
        register_aval_zeros_liker(
            TypeId::of::<F32Aval>(),
            Arc::new(|aval| {
                let n = aval
                    .str_short(false, false)
                    .unwrap()
                    .strip_prefix("f32[")
                    .unwrap()
                    .strip_suffix(']')
                    .unwrap()
                    .parse::<usize>()
                    .unwrap();
                Ok(Arc::new(HostF32Vec(vec![0.0; n])) as CoreIrValue)
            }),
        );
        register_aval_empty_liker(
            TypeId::of::<F32Aval>(),
            Arc::new(|aval| {
                let n = aval
                    .str_short(false, false)
                    .unwrap()
                    .strip_prefix("f32[")
                    .unwrap()
                    .strip_suffix(']')
                    .unwrap()
                    .parse::<usize>()
                    .unwrap();
                Ok(Arc::new(HostF32Vec(vec![-1.0; n])) as CoreIrValue)
            }),
        );
    });
}

#[test]
fn ad_util_primitives_zero_pytree_and_macros_work() {
    ensure_test_ad_registrations();
    let provider = TestAdProvider;

    assert!(add_jaxvals_p().same_identity(add_any_p()));
    assert_eq!(stop_gradient_p().name().unwrap(), "stop_gradient");
    assert_eq!(zeros_like_p().name().unwrap(), "zeros_like");

    let x: CoreIrValue = Arc::new(HostF32Vec(vec![1.0, 2.0]));
    let y: CoreIrValue = Arc::new(HostF32Vec(vec![3.0, 4.0]));
    let sum = add_jaxvals(Arc::clone(&x), Arc::clone(&y), &provider).unwrap();
    assert_eq!(
        (&*sum as &dyn Any).downcast_ref::<HostF32Vec>().unwrap(),
        &HostF32Vec(vec![4.0, 6.0])
    );

    let sg_out = stop_gradient_p()
        .call_impl(&[Arc::clone(&x)], &JaxprParams::default())
        .unwrap();
    assert!(Arc::ptr_eq(&sg_out, &x));
    assert!(stop_gradient_impl(Arc::clone(&x), &provider).is_ok());
    assert!(stop_gradient_impl(Arc::new(InvalidInput), &provider).is_err());

    let sg_abs = stop_gradient_p()
        .abstract_eval(
            &[Arc::new(AbstractValueRef::new(F32Aval { n: 2 }))],
            &JaxprParams::default(),
        )
        .unwrap();
    assert!(sg_abs.downcast_ref::<JaxprTuple>().is_some());

    // Zero & SymbolicZero + PyTree round-trip + instantiate + macros
    let z = p2tz(&x, &provider).unwrap();
    assert_eq!(z.try_repr().unwrap(), "Zero(f32[2])");
    let z_cz = p2cz(&x, &provider).unwrap();
    assert_eq!(z_cz.try_repr().unwrap(), "Zero(f32[2])");
    let z_a = a2tz(&AbstractValueRef::new(F32Aval { n: 2 })).unwrap();
    let z_a_macro =
        jax::macros::_src::ad_util::a2tz!(&AbstractValueRef::new(F32Aval { n: 2 })).unwrap();
    assert_eq!(z_a.try_repr().unwrap(), "Zero(f32[2])");
    assert_eq!(z_a_macro.try_repr().unwrap(), "Zero(f32[2])");
    let _ = jax::macros::_src::ad_util::p2tz!(&x, &provider).unwrap();
    let _ = jax::macros::_src::ad_util::p2cz!(&x, &provider).unwrap();

    let wrapped: CoreIrValue = Arc::new(PyTreeTuple(vec![Arc::new(z.clone())]));
    let (leaves, td) = tree_flatten(&wrapped, None).unwrap();
    assert!(leaves.is_empty());
    let rebuilt = tree_unflatten(&td, leaves).unwrap();
    let tup = (&*rebuilt as &dyn Any)
        .downcast_ref::<PyTreeTuple>()
        .unwrap();
    let rebuilt_z = (&*tup.0[0] as &dyn Any).downcast_ref::<Zero>().unwrap();
    assert!(rebuilt_z.aval.ptr_eq(&z.aval));

    let inst_zero = instantiate(Arc::new(z.clone()), &provider).unwrap();
    assert_eq!(
        (&*inst_zero as &dyn Any)
            .downcast_ref::<HostF32Vec>()
            .unwrap(),
        &HostF32Vec(vec![0.0, 0.0])
    );
    let inst_passthrough =
        jax::macros::_src::ad_util::instantiate!(Arc::clone(&x), &provider).unwrap();
    assert!(Arc::ptr_eq(&inst_passthrough, &x));

    let z_like = zeros_like_jaxval(&x, &provider).unwrap();
    assert_eq!(
        (&*z_like as &dyn Any).downcast_ref::<HostF32Vec>().unwrap(),
        &HostF32Vec(vec![0.0, 0.0])
    );
    let _ = zeros_like_aval(&z.aval, &provider).unwrap();
    let _ = jax::macros::_src::ad_util::zeros_like_aval!(&z.aval, &provider).unwrap();
    let emp = empty_like_aval(&z.aval, &provider).unwrap();
    assert_eq!(
        (&*emp as &dyn Any).downcast_ref::<HostF32Vec>().unwrap(),
        &HostF32Vec(vec![-1.0, -1.0])
    );

    // zero_from_primal maps over PyTrees
    let primal_tree: CoreIrValue = Arc::new(PyTreeTuple(vec![Arc::clone(&x), Arc::clone(&y)]));
    let sym_tree = zero_from_primal(&primal_tree, true, &provider).unwrap();
    let (sym_leaves, _) = tree_flatten(&sym_tree, None).unwrap();
    assert_eq!(sym_leaves.len(), 2);
    assert_eq!(
        (&*sym_leaves[0] as &dyn Any)
            .downcast_ref::<SymbolicZero>()
            .unwrap()
            .repr(),
        "SymbolicZero"
    );
    let mat_tree = zero_from_primal(&primal_tree, false, &provider).unwrap();
    let (mat_leaves, _) = tree_flatten(&mat_tree, None).unwrap();
    assert_eq!(
        (&*mat_leaves[1] as &dyn Any)
            .downcast_ref::<HostF32Vec>()
            .unwrap(),
        &HostF32Vec(vec![0.0, 0.0])
    );

    // SymbolicZero <-> Zero replacements
    let sz = jax::macros::_src::ad_util::replace_internal_symbolic_zeros!(Arc::new(z.clone()));
    assert!((&*sz as &dyn Any).downcast_ref::<SymbolicZero>().is_some());
    let back_to_zero =
        jax::macros::_src::ad_util::replace_rule_output_symbolic_zeros!(Arc::clone(&sz));
    assert!(
        (&*back_to_zero as &dyn Any)
            .downcast_ref::<Zero>()
            .is_some()
    );
    let untouched = replace_internal_symbolic_zeros(Arc::clone(&x));
    assert!(Arc::ptr_eq(&untouched, &x));
    let untouched2 = replace_rule_output_symbolic_zeros(Arc::clone(&x));
    assert!(Arc::ptr_eq(&untouched2, &x));
    assert!(SymbolicZero::from_primal_value(&x, &provider).is_ok());
}
