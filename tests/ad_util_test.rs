use std::any::{Any, TypeId};
use std::error::Error;
use std::fmt;
use std::sync::Arc;

use jax::_src::ad_util::{
    AdUtilProvider, SymbolicZero, Zero, a2tz, add_abstract, add_any_p, add_jaxvals, add_jaxvals_p,
    empty_like_aval, instantiate, p2cz, p2tz, register_aval_empty_liker, register_aval_zeros_liker,
    register_raw_jaxval_adder, replace_internal_symbolic_zeros, replace_rule_output_symbolic_zeros,
    stop_gradient_impl, stop_gradient_p, zero_from_primal, zeros_like_aval, zeros_like_jaxval,
    zeros_like_p,
};
use jax::_src::core::{
    AbstractValue, AbstractValueRef, AvalComparison, CoreIrError, CoreIrValue, JaxprParams,
    JaxprTuple, MemorySpace, SourceError, SourceErrorClass,
};
use jax::_src::dtypes::DType;
use jax::tree_util::{RustTreeTuple, tree_flatten, tree_unflatten};
use num_bigint::BigInt;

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

#[derive(Clone)]
struct ComparableAval {
    shape: usize,
    weak_type: bool,
    memory_space: MemorySpace,
}

impl AbstractValue for ComparableAval {
    fn concrete_type_id(&self) -> Option<TypeId> {
        Some(TypeId::of::<Self>())
    }

    fn to_tangent_aval(&self) -> Result<AbstractValueRef, CoreIrError> {
        Ok(AbstractValueRef::new(self.clone()))
    }

    fn to_ct_aval(&self) -> Result<AbstractValueRef, CoreIrError> {
        Ok(AbstractValueRef::new(self.clone()))
    }

    fn comparison(&self) -> Option<AvalComparison> {
        Some(AvalComparison {
            shape: vec![BigInt::from(self.shape)],
            dtype: DType::Float32,
            weak_type: self.weak_type,
            memory_space: self.memory_space,
            manual_axis_type: None,
            layout: None,
            sharding: None,
        })
    }

    fn source_repr(&self) -> Result<String, SourceError> {
        Ok("same-provider-aval".to_owned())
    }
}

#[derive(Clone, Debug, PartialEq)]
struct HostF32Vec(Vec<f32>);

#[derive(Debug)]
struct InvalidInput;

#[derive(Debug)]
struct NestedProviderCause;

impl fmt::Display for NestedProviderCause {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("nested provider cause")
    }
}

impl Error for NestedProviderCause {}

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

struct SourceFailingAdProvider;

impl AdUtilProvider for SourceFailingAdProvider {
    fn typeof_val(&self, _val: &CoreIrValue) -> Result<AbstractValueRef, CoreIrError> {
        Err(CoreIrError::Source(SourceError::with_cause(
            SourceErrorClass::TypeError,
            "provider type failure",
            NestedProviderCause,
        )))
    }

    fn valid_jaxtype(&self, _val: &CoreIrValue) -> bool {
        false
    }
}

struct NonSourceFailingAdProvider;

impl AdUtilProvider for NonSourceFailingAdProvider {
    fn typeof_val(&self, _val: &CoreIrValue) -> Result<AbstractValueRef, CoreIrError> {
        Err(CoreIrError::NotImplemented {
            method: "provider_type",
        })
    }

    fn valid_jaxtype(&self, _val: &CoreIrValue) -> bool {
        false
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
fn add_abstract_uses_typematch_and_retains_assert_arguments() {
    let left = AbstractValueRef::new(ComparableAval {
        shape: 2,
        weak_type: false,
        memory_space: MemorySpace::Device,
    });
    let weak_right = AbstractValueRef::new(ComparableAval {
        shape: 2,
        weak_type: true,
        memory_space: MemorySpace::Device,
    });
    let direct = add_abstract(&left, &weak_right).unwrap();
    assert!(direct.ptr_eq(&left));
    let via_macro = jax::macros::_src::ad_util::add_abstract!(&left, &weak_right).unwrap();
    assert!(via_macro.ptr_eq(&left));
    let left_arg: CoreIrValue = Arc::new(left.clone());
    let matched = add_jaxvals_p()
        .abstract_eval(
            &[Arc::clone(&left_arg), Arc::new(weak_right) as CoreIrValue],
            &JaxprParams::default(),
        )
        .unwrap();
    let matched = matched.downcast_ref::<JaxprTuple>().unwrap().items();
    assert!(Arc::ptr_eq(&matched[0], &left_arg));
    assert!(
        matched[0]
            .downcast_ref::<AbstractValueRef>()
            .unwrap()
            .ptr_eq(&left)
    );

    let different_memory = AbstractValueRef::new(ComparableAval {
        shape: 2,
        weak_type: false,
        memory_space: MemorySpace::Host,
    });
    let error = add_jaxvals_p()
        .abstract_eval(
            &[
                Arc::new(left.clone()) as CoreIrValue,
                Arc::new(different_memory.clone()) as CoreIrValue,
            ],
            &JaxprParams::default(),
        )
        .unwrap_err();
    let CoreIrError::Source(source) = error else {
        panic!("expected source assertion error")
    };
    assert_eq!(source.class(), SourceErrorClass::AssertionError);
    assert_eq!(
        source.message(),
        "<deferred add_abstract assertion arguments>"
    );
    let rendered = source
        .try_message_with::<(AbstractValueRef, AbstractValueRef), _>(|arguments| {
            Ok(format!("({:?}, {:?})", arguments.0, arguments.1))
        })
        .unwrap();
    assert!(rendered.contains("same-provider-aval"));
}

#[test]
fn zero_from_primal_preserves_nested_source_error_and_macro_parity() {
    ensure_test_ad_registrations();
    let provider = TestAdProvider;
    let x: CoreIrValue = Arc::new(HostF32Vec(vec![1.0]));
    let direct = zero_from_primal(&x, true, &provider).unwrap();
    let via_macro = jax::macros::_src::ad_util::zero_from_primal!(&x, true, &provider).unwrap();
    assert_eq!(
        (&*direct as &dyn Any)
            .downcast_ref::<SymbolicZero>()
            .unwrap()
            .aval
            .source_repr()
            .unwrap(),
        (&*via_macro as &dyn Any)
            .downcast_ref::<SymbolicZero>()
            .unwrap()
            .aval
            .source_repr()
            .unwrap()
    );

    let failing = SourceFailingAdProvider;
    let error = zero_from_primal(&x, true, &failing).unwrap_err();
    let CoreIrError::Source(source) = error else {
        panic!("expected source error")
    };
    assert_eq!(source.class(), SourceErrorClass::TypeError);
    assert_eq!(source.message(), "provider type failure");
    let cause = source.cause().expect("nested provider cause retained");
    assert_eq!(cause.to_string(), "nested provider cause");
    assert!(cause.downcast_ref::<NestedProviderCause>().is_some());

    let fallback = zero_from_primal(&x, true, &NonSourceFailingAdProvider).unwrap_err();
    let CoreIrError::Source(fallback) = fallback else {
        panic!("expected non-source error to be wrapped")
    };
    assert_eq!(fallback.class(), SourceErrorClass::NotImplementedError);
    assert_eq!(fallback.message(), "must override");
}

#[test]
fn ad_util_primitives_zero_rusttree_and_macros_work() {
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

    // Zero & SymbolicZero + RustTree round-trip + instantiate + macros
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

    let wrapped: CoreIrValue = Arc::new(RustTreeTuple(vec![Arc::new(z.clone())]));
    let (leaves, td) = tree_flatten(&wrapped, None).unwrap();
    assert!(leaves.is_empty());
    let rebuilt = tree_unflatten(&td, leaves).unwrap();
    let tup = (&*rebuilt as &dyn Any)
        .downcast_ref::<RustTreeTuple>()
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

    // zero_from_primal maps over RustTrees
    let primal_tree: CoreIrValue = Arc::new(RustTreeTuple(vec![Arc::clone(&x), Arc::clone(&y)]));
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

#[test]
fn ad_util_contract_surface_keeps_zero_identity() {
    ensure_test_ad_registrations();
    let provider = TestAdProvider;
    let value: CoreIrValue = Arc::new(HostF32Vec(vec![1.0]));
    let zero = p2tz(&value, &provider).unwrap();
    let replaced = replace_internal_symbolic_zeros(Arc::new(zero.clone()));
    assert!((&*replaced as &dyn Any).downcast_ref::<SymbolicZero>().is_some());
    let restored = replace_rule_output_symbolic_zeros(replaced);
    assert!((&*restored as &dyn Any).downcast_ref::<Zero>().is_some());
}
