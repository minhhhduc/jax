//! Port checks for the pure `jax/_src/pallas/mpmd.py` helpers.

use std::collections::BTreeMap;
use std::sync::Arc;

use indexmap::IndexMap;

use jax::_src::core::{
    AbstractValueRef, Atom, CoreIrError, CoreIrValue, Effects, Jaxpr, JaxprConstructionRuntime,
    JaxprEqnContext, JaxprEqnContextProvider, MemorySpace as AvalMemorySpace, PrimitiveRef,
    ShapedArray, SourceError, Var, new_jaxpr_eqn, primitive,
};
use jax::_src::dtypes::DType;
use jax::_src::effects::EffectValue;
use jax::_src::ndarray_host::NdArrayValue;
use jax::_src::pallas::core::{MemorySpace, Mesh};
use jax::_src::pallas::mpmd::{
    aval_to_ref_aval, dedup_consts_and_unify_jaxpr_signatures, default_memory_space,
    error_if_non_ref_consts, get_super_mesh_shape, get_unique_consts,
    jaxpr_has_unbatchable_dataflow, validate_mpmd_map_inputs,
};
use jax::_src::state::types::{AbstractRef, Transform};
use num_bigint::BigInt;

struct TestMesh {
    space: MemorySpace,
}

impl std::fmt::Debug for TestMesh {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "TestMesh({:?})", self.space)
    }
}

impl Mesh for TestMesh {
    fn default_memory_space(&self) -> MemorySpace {
        self.space
    }
    fn shape(&self) -> Vec<(String, usize)> {
        Vec::new()
    }
    fn core_type_name(&self) -> &str {
        "TestCore"
    }
    fn discharges_effect(&self, _effect: &EffectValue) -> bool {
        false
    }
    fn supported_memory_spaces(&self) -> Vec<MemorySpace> {
        vec![self.space]
    }
}

fn source_error(error: CoreIrError) -> SourceError {
    match error {
        CoreIrError::Source(error) => error,
        other => panic!("expected a source error, got {other:?}"),
    }
}

fn shaped(shape: &[usize], dtype: DType, memory_space: AvalMemorySpace) -> AbstractValueRef {
    AbstractValueRef::new(ShapedArray::new_with(
        shape.iter().map(|&dim| BigInt::from(dim)).collect(),
        dtype,
        false,
        None,
        None,
        memory_space,
        None,
    ))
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

impl JaxprConstructionRuntime for EmptyCtxProvider {
    fn enable_checks(&self) -> bool {
        false
    }
}

#[test]
fn default_memory_space_requires_agreement() {
    let vmem = TestMesh {
        space: MemorySpace::Default,
    };
    let also_vmem = TestMesh {
        space: MemorySpace::Default,
    };
    assert_eq!(
        default_memory_space(&[&vmem, &also_vmem]).unwrap(),
        MemorySpace::Default
    );

    let hbm = TestMesh {
        space: MemorySpace::Any,
    };
    let error = default_memory_space(&[&vmem, &hbm]).unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("Multiple meshes with different default memory spaces are not supported."));
}

#[test]
fn mpmd_input_and_super_mesh_contracts_match_source() {
    assert!(validate_mpmd_map_inputs(1).is_ok());
    let error = source_error(validate_mpmd_map_inputs(0).unwrap_err());
    assert_eq!(error.class(), jax::_src::core::SourceErrorClass::ValueError);
    assert!(error.message().contains("At least one mesh/function pair is required"));

    let merged = get_super_mesh_shape(&[
        BTreeMap::from([(String::from("tc_core"), 1)]),
        BTreeMap::from([(String::from("s_core"), 1), (String::from("tc_core"), 1)]),
    ])
    .unwrap();
    assert_eq!(merged.get("tc_core"), Some(&1));
    assert_eq!(merged.get("s_core"), Some(&1));

    let error = source_error(
        get_super_mesh_shape(&[
            BTreeMap::from([(String::from("s_core"), 1)]),
            BTreeMap::from([(String::from("s_core"), 2)]),
        ])
        .unwrap_err(),
    );
    assert_eq!(error.class(), jax::_src::core::SourceErrorClass::AssertionError);
    assert!(error.message().contains("Conflicting size for axis s_core"));
}

#[test]
fn avals_convert_to_ref_avals() {
    let mesh = TestMesh {
        space: MemorySpace::Default,
    };
    let device_aval = shaped(&[2, 3], DType::Float32, AvalMemorySpace::Device);
    let reference = aval_to_ref_aval(&device_aval, &[&mesh]).unwrap();
    let (inner, memory_space) = reference.ref_parts().expect("ref aval");
    assert_eq!(memory_space, Some(AvalMemorySpace::Device));
    assert_eq!(inner.comparison().unwrap().shape, vec![BigInt::from(2), BigInt::from(3)]);

    // An existing ref passes through by identity.
    let again = aval_to_ref_aval(&reference, &[&mesh]).unwrap();
    assert!(again.ptr_eq(&reference));

    // A host aval keeps its own memory space (source passes it through).
    let host_aval = shaped(&[1], DType::Int32, AvalMemorySpace::Host);
    let reference = aval_to_ref_aval(&host_aval, &[&mesh]).unwrap();
    let (_, memory_space) = reference.ref_parts().expect("ref aval");
    assert_eq!(memory_space, Some(AvalMemorySpace::Host));

    // A non-shaped aval becomes a space-less ref.
    let token = AbstractValueRef::new(jax::_src::core::ShapedArray::new(
        Vec::new(),
        DType::Float32,
        false,
    ));
    assert!(aval_to_ref_aval(&token, &[&mesh]).unwrap().ref_parts().is_some());
}

#[test]
fn non_ref_consts_must_be_scalars() {
    let scalar = shaped(&[], DType::Float32, AvalMemorySpace::Device);
    let array = shaped(&[4], DType::Float32, AvalMemorySpace::Device);
    let reference = AbstractValueRef::new(
        AbstractRef::new(array.clone(), Some(AvalMemorySpace::Device), None).unwrap(),
    );
    assert!(error_if_non_ref_consts(&[scalar.clone(), reference.clone()], "kernel").is_ok());

    let error =
        error_if_non_ref_consts(&[scalar, array, reference], "kernel").unwrap_err();
    let message = source_error(error).message().to_owned();
    assert!(message.contains("The kernel function in mpmd_map kernel captures non-scalar array constants"));
    assert!(message.contains("arrays must be passed as explicit inputs."));
}

#[test]
fn unique_consts_deduplicate_by_identity() {
    let first = Arc::new(NdArrayValue::from_vec_f32(vec![1.0])) as CoreIrValue;
    let second = Arc::new(NdArrayValue::from_vec_f32(vec![2.0])) as CoreIrValue;
    let groups = vec![
        vec![first.clone(), second.clone()],
        vec![first.clone()],
    ];
    let (unique, ids) = get_unique_consts(&groups);
    assert_eq!(unique.len(), 2);
    assert_eq!(ids.len(), 2);
    assert!(Arc::ptr_eq(&unique[0], &first));
    assert!(Arc::ptr_eq(&unique[1], &second));
}

fn jaxpr_with_eqn(batched_uses: bool) -> Jaxpr {
    let x = Var::new(shaped(&[2], DType::Float32, AvalMemorySpace::Device));
    let y = Var::new(shaped(&[2], DType::Float32, AvalMemorySpace::Device));
    let out = Var::new(shaped(&[2], DType::Float32, AvalMemorySpace::Device));
    let invars: Vec<Atom> = if batched_uses {
        vec![Atom::Var(x.clone()), Atom::Var(y.clone())]
    } else {
        vec![Atom::Var(y.clone())]
    };
    Jaxpr::new_normal(
        &EmptyCtxProvider,
        Vec::new(),
        vec![x, y],
        vec![Atom::Var(out.clone())],
        vec![new_jaxpr_eqn(
            invars,
            vec![out],
            PrimitiveRef::from(&primitive("copy")),
            IndexMap::new(),
            Effects::new(),
            Some(jax::_src::source_info_util::new_source_info()),
            JaxprEqnContext::new(&EmptyCtxProvider).unwrap(),
        )],
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap()
}

#[test]
fn unbatchable_dataflow_is_detected() {
    let jaxpr = jaxpr_with_eqn(true);
    let batched = jaxpr.invars().read().expect("invars").first().cloned().unwrap();
    assert!(jaxpr_has_unbatchable_dataflow(&jaxpr, &[batched]));

    // No batched variables means no explicit-loop fallback.
    assert!(!jaxpr_has_unbatchable_dataflow(&jaxpr, &[]));

    // A batched variable that the eqn does not use is fine.
    let jaxpr = jaxpr_with_eqn(false);
    let unused = jaxpr.invars().read().expect("invars").first().cloned().unwrap();
    let used = jaxpr.invars().read().expect("invars").get(1).cloned().unwrap();
    assert!(!jaxpr_has_unbatchable_dataflow(&jaxpr, &[unused]));
    assert!(jaxpr_has_unbatchable_dataflow(&jaxpr, &[used]));

    let error = dedup_consts_and_unify_jaxpr_signatures().unwrap_err();
    assert!(source_error(error)
        .message()
        .contains("needs the jaxpr tracing layer"));
}

#[test]
fn aval_transform_trait_stays_in_scope() {
    // Guard the import of the Transform trait used by ref-aval construction.
    fn _assert_transform<T: Transform>() {}
    _assert_transform::<jax::_src::pallas::mosaic::core::AccessAssumptionTransform>();
}
