use std::sync::Arc;

use jax::_src::core::{SourceError, SourceErrorClass};
use jax::_src::custom_api_util::ClassToken;
use jax::tree_util::{PyTreeNodeClass, PyTreeValue, flatten_one_level, register_pytree_node_class};

fn value<T: Send + Sync + 'static>(value: T) -> PyTreeValue {
    Arc::new(value)
}

#[jax::_src::tree_util::register_pytree_node_class]
struct EarlyAttributed(i32);

impl PyTreeNodeClass for EarlyAttributed {
    fn tree_flatten(
        &self,
    ) -> Result<(Vec<PyTreeValue>, jax::tree_util::PyTreeAuxValue), SourceError> {
        Ok((vec![value(self.0)], jax::tree_util::PyTreeAuxValue::none()))
    }

    fn tree_unflatten(
        _aux_data: &jax::tree_util::PyTreeAuxValue,
        children: Vec<PyTreeValue>,
    ) -> Result<Self, SourceError> {
        let child = children
            .first()
            .ok_or_else(|| SourceError::new(SourceErrorClass::ValueError, "missing early child"))?;
        let value = (&**child as &dyn std::any::Any)
            .downcast_ref::<i32>()
            .copied()
            .ok_or_else(|| SourceError::new(SourceErrorClass::TypeError, "expected i32"))?;
        Ok(Self(value))
    }
}

#[test]
fn manual_registration_sees_attribute_before_first_flatten() {
    let token = ClassToken::native::<EarlyAttributed>();
    let duplicate = register_pytree_node_class::<EarlyAttributed>(token).unwrap_err();
    assert_eq!(duplicate.class, SourceErrorClass::ValueError);
    assert!(
        duplicate
            .message
            .contains("Duplicate custom PyTreeDef type registration")
    );

    let flattened = flatten_one_level(&value(EarlyAttributed(3))).unwrap();
    assert_eq!(
        (&*flattened.0[0] as &dyn std::any::Any)
            .downcast_ref::<i32>()
            .copied(),
        Some(3)
    );
}
