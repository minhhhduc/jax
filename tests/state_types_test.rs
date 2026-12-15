use std::sync::Arc;

use indexmap::IndexMap;
use jax::_src::core::{
    AbstractValue, AbstractValueRef, Atom, CoreIrValue, Jaxpr, JaxprConstructionRuntime, JaxprEqn,
    JaxprEqnContext, JaxprEqnContextProvider, JaxprTypeError, JaxprTypecheckProvider,
    ManualAxisType, MemorySpace, Primitive, ShapedArray, SourceError, SourceErrorClass, Var,
    check_jaxpr, new_jaxpr_eqn, positional_effects, primitive_ref, subst_input_effects,
};
use jax::_src::dtypes::DType;
use jax::_src::effects::{
    EffectValue, Effects, control_flow_allowed_effects, custom_derivatives_allowed_effects,
    partial_eval_kept_effects, remat_allowed_effects,
};
use jax::_src::linear_util::{DebugInfo, ResultPaths};
use jax::_src::state::types::{
    AbstractLinVal, AbstractRef, AccumEffect, BitcastTransform, ReadEffect, ReshapeTransform,
    Transform, WriteEffect, canonicalize_reshape, eval_bitcast_shape, register_state_effects,
};

struct EmptyCtxProvider;

impl JaxprEqnContextProvider for EmptyCtxProvider {
    fn current_xla_metadata(&self) -> Result<Option<Vec<(String, CoreIrValue)>>, SourceError> {
        Ok(None)
    }

    fn jaxpr_eqn_ctx_values(&self) -> Result<Vec<CoreIrValue>, SourceError> {
        Ok(Vec::new())
    }
}

struct TestRuntime;

impl JaxprConstructionRuntime for TestRuntime {
    fn enable_checks(&self) -> bool {
        false
    }
}

struct RefCheckProvider;

impl JaxprTypecheckProvider for RefCheckProvider {
    fn is_abstract_ref(&self, aval: &AbstractValueRef) -> bool {
        aval.downcast_ref::<AbstractRef>().is_some()
    }

    fn abstract_eval_eqn(
        &self,
        _eqn: &JaxprEqn,
        in_avals: &[AbstractValueRef],
    ) -> Result<(Vec<AbstractValueRef>, Effects), JaxprTypeError> {
        Ok((in_avals.to_vec(), Effects::new()))
    }
}

#[test]
fn state_ref_effects_resolve_substitute_and_register() {
    register_state_effects();
    jax::macros::_src::state::types::register_state_effects!();

    let v0 = Var::new(AbstractValueRef::new(ShapedArray::new(
        [2],
        DType::Float32,
        false,
    )));
    let v1 = Var::new(AbstractValueRef::new(ShapedArray::new(
        [2],
        DType::Float32,
        false,
    )));

    let read_v0 = EffectValue::new(ReadEffect::new(v0.clone()));
    let write_v0 = EffectValue::new(WriteEffect::new(v0.clone()));
    let accum_v0 = EffectValue::new(AccumEffect::new(v0.clone()));
    assert_ne!(read_v0, write_v0);
    assert_ne!(write_v0, accum_v0);

    for set in [
        &control_flow_allowed_effects,
        &custom_derivatives_allowed_effects,
        &partial_eval_kept_effects,
        &remat_allowed_effects,
    ] {
        assert!(set.contains(&read_v0));
        assert!(set.contains(&write_v0));
        assert!(set.contains(&accum_v0));
    }

    let mut effs = Effects::new();
    effs.insert(read_v0);
    let sub = subst_input_effects(&effs, &|var| {
        if var == &v0 { Some(v1.clone()) } else { None }
    });
    assert!(sub.contains(EffectValue::new(ReadEffect::new(v1.clone()))));

    let ctx = JaxprEqnContext::new(&EmptyCtxProvider).unwrap();
    let p = Primitive::new("ref_op");
    let out = Var::new(AbstractValueRef::new(ShapedArray::new(
        [2],
        DType::Float32,
        false,
    )));
    let mut eqn_eff = Effects::new();
    eqn_eff.insert(EffectValue::new(WriteEffect::new(0_usize)));
    let eqn = new_jaxpr_eqn(
        vec![Atom::Var(v0.clone())],
        vec![out],
        primitive_ref(&p),
        Arc::new(std::sync::RwLock::new(IndexMap::new())),
        eqn_eff,
        None,
        ctx,
    );
    assert!(
        eqn.effects()
            .contains(EffectValue::new(WriteEffect::new(v0.clone())))
    );

    let runtime = TestRuntime;
    let jaxpr = Jaxpr::new_normal(
        &runtime,
        vec![],
        vec![v0.clone()],
        vec![],
        vec![eqn],
        Effects::new(),
        Some(DebugInfo::new(
            "st",
            "st test.py:1",
            None,
            ResultPaths::Unknown,
        )),
        false,
        None,
    )
    .unwrap();
    let mut jeffs = Effects::new();
    jeffs.insert(EffectValue::new(WriteEffect::new(v0)));
    let jaxpr = jaxpr
        .replace(
            &runtime,
            jax::_src::core::JaxprReplacement {
                effects: Some(jeffs),
                ..Default::default()
            },
        )
        .unwrap();
    let pos = positional_effects(&jaxpr);
    assert!(pos.contains(EffectValue::new(WriteEffect::new(0_usize))));
}

#[test]
fn abstract_ref_lin_val_and_transforms() {
    let mat = ManualAxisType {
        varying: vec!["x".to_owned()],
        unreduced: vec!["u".to_owned()],
        reduced: vec![],
    };
    let host_arr =
        ShapedArray::new([2, 4], DType::Float32, false).with_memory_space(MemorySpace::Host);
    let mismatch = AbstractRef::new(
        AbstractValueRef::new(host_arr.clone()),
        Some(MemorySpace::Device),
        None,
    )
    .unwrap_err();
    assert_eq!(mismatch.class, SourceErrorClass::ValueError);

    let ref_host = AbstractRef::new(
        AbstractValueRef::new(host_arr),
        Some(MemorySpace::Host),
        Some("test".to_owned()),
    )
    .unwrap();
    assert_eq!(ref_host.shape().unwrap(), &[2, 4]);
    assert_eq!(ref_host.dtype().unwrap(), DType::Float32);
    assert_eq!(ref_host.ndim().unwrap(), 2);
    assert_eq!(ref_host.size().unwrap(), 8);
    assert!(!ref_host.weak_type().unwrap());
    assert_eq!(
        ref_host.str_short(true, false).unwrap(),
        "Ref{f32[2,4]}<Host>"
    );

    let ref_high = AbstractRef::new(
        AbstractValueRef::new(
            ShapedArray::new([2, 4], DType::Int32, false).with_manual_axis_type(mat),
        ),
        None,
        None,
    )
    .unwrap();
    let ref_high_handle = AbstractValueRef::new(ref_high.clone());
    assert!(ref_high_handle.is_high());
    let tangent = ref_high_handle.to_tangent_aval().unwrap();
    assert_eq!(tangent.str_short(true, false).unwrap(), "Ref{f0[2,4]}");
    assert_eq!(tangent.str_short(false, false).unwrap(), "Ref{float0[2,4]}");

    // check_jaxpr rejects returned AbstractRef when mutable_array_checks is true
    let runtime = TestRuntime;
    let rv = Var::new(ref_high_handle);
    let ret_ref = Jaxpr::new_normal(
        &runtime,
        vec![],
        vec![rv.clone()],
        vec![Atom::Var(rv)],
        vec![],
        Effects::new(),
        Some(DebugInfo::new(
            "ret_ref",
            "f test.py:1",
            None,
            ResultPaths::Unknown,
        )),
        false,
        None,
    )
    .unwrap();
    assert!(check_jaxpr(&ret_ref, &RefCheckProvider).is_err());

    let lin = AbstractLinVal::new(AbstractValueRef::new(ShapedArray::new(
        [3],
        DType::Float32,
        false,
    )));
    assert_eq!(lin.str_short(true, false).unwrap(), "LinVal{f32[3]}");

    // BitcastTransform
    let bc = BitcastTransform::new(DType::Int8);
    assert_eq!(bc.pretty_print(), "{bitcast(int8)}");
    let casted = bc
        .transform_type(&AbstractValueRef::new(ref_host.clone()))
        .unwrap();
    let casted_ref = casted.downcast_ref::<AbstractRef>().unwrap();
    assert_eq!(casted_ref.shape().unwrap(), &[2, 4, 4]);
    assert_eq!(casted_ref.dtype().unwrap(), DType::Int8);

    assert_eq!(
        jax::macros::_src::state::types::eval_bitcast_shape!(&[2, 4, 4], DType::Int8, DType::Int32)
            .unwrap(),
        eval_bitcast_shape(&[2, 4, 4], DType::Int8, DType::Int32).unwrap()
    );

    // ReshapeTransform
    let rs = ReshapeTransform::new([4, -1]);
    assert_eq!(rs.pretty_print(), "{reshape([4, -1])}");
    let reshaped = rs.transform_type(&AbstractValueRef::new(ref_host)).unwrap();
    assert_eq!(
        reshaped
            .downcast_ref::<AbstractRef>()
            .unwrap()
            .shape()
            .unwrap(),
        &[4, 2]
    );
    assert_eq!(
        jax::macros::_src::state::types::canonicalize_reshape!(&[2, 4], &[4, -1]).unwrap(),
        canonicalize_reshape(&[2, 4], &[4, -1]).unwrap()
    );
    assert!(canonicalize_reshape(&[2, 4], &[3, -1]).is_err());
}
