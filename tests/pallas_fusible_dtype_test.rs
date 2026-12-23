//! Port checks for the `jax/_src/pallas/fuser/fusible_dtype.py` model.

use std::sync::Arc;

use jax::_src::core::{
    AbstractValueRef, CoreIrError, Effects, Jaxpr, JaxprConstructionRuntime,
    JaxprEqnContextProvider, PrimitiveRef, ShapedArray, SourceError, primitive,
};
use jax::_src::dtypes::DType;
use jax::_src::pallas::fuser::fusible_dtype::{
    FusionDType, FusionOpRegistry, assert_no_fusion_types, has_fusion_dtypes, is_fusion_type,
    pack_dtype_abstract_eval, physicalize, unpack_dtype_abstract_eval,
};

fn source_error(error: CoreIrError) -> SourceError {
    match error {
        CoreIrError::Source(error) => error,
        other => panic!("expected a source error, got {other:?}"),
    }
}

fn aval(shape: &[usize], dtype: DType) -> AbstractValueRef {
    AbstractValueRef::new(ShapedArray::new(
        shape
            .iter()
            .map(|&dim| num_bigint::BigInt::from(dim))
            .collect(),
        dtype,
        false,
    ))
}

/// A minimal two-component fusion dtype for the abstract rules.
struct PairF32 {
    registry: FusionOpRegistry,
}

impl FusionDType for PairF32 {
    fn name(&self) -> String {
        "pair_f32".to_owned()
    }

    fn abstract_unpack(
        &self,
        x: &AbstractValueRef,
    ) -> Result<Vec<AbstractValueRef>, CoreIrError> {
        let comparison = x.comparison().expect("shaped aval");
        Ok(vec![
            AbstractValueRef::new(ShapedArray::new(
                comparison.shape.clone(),
                DType::Float32,
                false,
            ));
            2
        ])
    }

    fn abstract_pack(
        &self,
        xs: &[AbstractValueRef],
    ) -> Result<AbstractValueRef, CoreIrError> {
        let comparison = xs.first().expect("at least one component").comparison().unwrap();
        Ok(AbstractValueRef::new(ShapedArray::new(
            comparison.shape,
            DType::Float32,
            false,
        )))
    }

    fn op_registry(&self) -> &FusionOpRegistry {
        &self.registry
    }
}

struct EmptyCtxProvider;

impl JaxprEqnContextProvider for EmptyCtxProvider {
    fn current_xla_metadata(&self) -> Result<Option<Vec<(String, jax::_src::core::CoreIrValue)>>, SourceError> {
        Ok(None)
    }
    fn jaxpr_eqn_ctx_values(&self) -> Result<Vec<jax::_src::core::CoreIrValue>, SourceError> {
        Ok(Vec::new())
    }
}

impl JaxprConstructionRuntime for EmptyCtxProvider {
    fn enable_checks(&self) -> bool {
        false
    }
}

#[test]
fn pack_and_unpack_dispatch_through_the_fusion_dtype() {
    let dtype = PairF32 {
        registry: FusionOpRegistry::new(),
    };
    let component = aval(&[3], DType::Float32);
    let packed = pack_dtype_abstract_eval(
        &[component.clone(), component.clone()],
        Some(&dtype),
        "pair_f32",
    )
    .unwrap();
    assert_eq!(packed.comparison().unwrap().shape, vec![num_bigint::BigInt::from(3)]);

    let components = unpack_dtype_abstract_eval(&packed, Some(&dtype), "pair_f32").unwrap();
    assert_eq!(components.len(), 2);
    assert!(components
        .iter()
        .all(|aval| aval.comparison().unwrap().dtype == DType::Float32));

    // Non-fusion dtypes use the source messages.
    assert!(source_error(pack_dtype_abstract_eval(&[component.clone()], None, "float32").unwrap_err())
        .message()
        .contains("Attempted to pack non-fusion dtype: float32"));
    assert!(source_error(unpack_dtype_abstract_eval(&component, None, "float32").unwrap_err())
        .message()
        .contains("Attempted to unpack non-fusion dtype: float32"));
}

#[test]
fn op_rules_register_per_primitive() {
    let registry = FusionOpRegistry::new();
    let add = PrimitiveRef::from(&primitive("add"));
    assert!(registry.get_op_rule(&add).is_none());
    registry.register_op(&add, "pair-add-rule");
    let rule = registry.get_op_rule(&add).expect("registered");
    assert_eq!(rule.downcast_ref::<&str>(), Some(&"pair-add-rule"));

    // The trait default registry is empty.
    let dtype = PairF32 {
        registry: FusionOpRegistry::new(),
    };
    assert!(dtype.op_registry().get_op_rule(&add).is_none());

    let jaxpr = Jaxpr::new_normal(
        &EmptyCtxProvider,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Effects::new(),
        None,
        false,
        None,
    )
    .unwrap();
    assert!(!has_fusion_dtypes(&jaxpr));
    assert!(!is_fusion_type(&aval(&[1], DType::Float32)));
    assert!(assert_no_fusion_types(&[aval(&[1], DType::Float32)]).is_ok());

    assert!(source_error(physicalize())
        .message()
        .contains("needs extended fusion dtypes on avals"));
    let _ = Arc::new(());
}
