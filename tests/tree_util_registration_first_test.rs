use std::sync::Arc;

use jax::_src::core::{SourceError, SourceErrorClass};
use jax::_src::custom_api_util::ClassToken;
use jax::tree_util::{
    GetAttrKey, KeyEntry, PyTreeAuxValue, PyTreeDataclass, PyTreeDataclassFieldValue,
    PyTreeRegistry, PyTreeValue, RegistryConfig, default_registry, flatten_one_level_with_keys,
    register_dataclass, register_dataclass_with_registry, tree_flatten, tree_flatten_with_path,
};
use jax::tree_util::{PyTreeNodeClass, flatten_one_level, register_pytree_node_class};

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

#[jax::_src::core::dataclass(init = preserve, eq = none)]
struct EarlyAttributedDataclass {
    value: PyTreeValue,
    #[dataclass(static_field)]
    tag: i32,
}

impl PyTreeDataclass for EarlyAttributedDataclass {
    fn dataclass_get_field(&self, name: &str) -> Result<PyTreeDataclassFieldValue, SourceError> {
        match name {
            "value" => Ok(PyTreeDataclassFieldValue::Data(Arc::clone(&self.value))),
            "tag" => Ok(PyTreeDataclassFieldValue::Meta(PyTreeAuxValue::new(
                self.tag,
            ))),
            _ => Err(SourceError::new(
                SourceErrorClass::AttributeError,
                "unknown field",
            )),
        }
    }

    fn dataclass_construct(
        fields: Vec<(String, PyTreeDataclassFieldValue)>,
    ) -> Result<Self, SourceError> {
        let tag = match fields.first() {
            Some((name, PyTreeDataclassFieldValue::Meta(value))) if name == "tag" => *value
                .downcast_ref::<i32>()
                .ok_or_else(|| SourceError::new(SourceErrorClass::TypeError, "tag type"))?,
            _ => return Err(SourceError::new(SourceErrorClass::TypeError, "tag field")),
        };
        let value = match fields.get(1) {
            Some((name, PyTreeDataclassFieldValue::Data(value))) if name == "value" => {
                Arc::clone(value)
            }
            _ => return Err(SourceError::new(SourceErrorClass::TypeError, "value field")),
        };
        Ok(Self { value, tag })
    }
}

#[jax::_src::tree_util::register_dataclass]
#[jax::_src::core::dataclass(init = preserve, eq = none)]
struct StackedDataclass {
    value: PyTreeValue,
    #[dataclass(static_field)]
    tag: i32,
}

impl PyTreeDataclass for StackedDataclass {
    fn dataclass_get_field(&self, name: &str) -> Result<PyTreeDataclassFieldValue, SourceError> {
        match name {
            "value" => Ok(PyTreeDataclassFieldValue::Data(Arc::clone(&self.value))),
            "tag" => Ok(PyTreeDataclassFieldValue::Meta(PyTreeAuxValue::new(
                self.tag,
            ))),
            _ => Err(SourceError::new(
                SourceErrorClass::AttributeError,
                "unknown field",
            )),
        }
    }

    fn dataclass_construct(
        fields: Vec<(String, PyTreeDataclassFieldValue)>,
    ) -> Result<Self, SourceError> {
        let tag = match fields.first() {
            Some((name, PyTreeDataclassFieldValue::Meta(value))) if name == "tag" => *value
                .downcast_ref::<i32>()
                .ok_or_else(|| SourceError::new(SourceErrorClass::TypeError, "tag type"))?,
            _ => return Err(SourceError::new(SourceErrorClass::TypeError, "tag field")),
        };
        let value = match fields.get(1) {
            Some((name, PyTreeDataclassFieldValue::Data(value))) if name == "value" => {
                Arc::clone(value)
            }
            _ => return Err(SourceError::new(SourceErrorClass::TypeError, "value field")),
        };
        Ok(Self { value, tag })
    }
}

#[jax::_src::core::dataclass(init = preserve, eq = none)]
struct LaterGetterDataclass {
    first: PyTreeValue,
    #[allow(dead_code)]
    later: PyTreeValue,
}

impl PyTreeDataclass for LaterGetterDataclass {
    fn dataclass_get_field(&self, name: &str) -> Result<PyTreeDataclassFieldValue, SourceError> {
        match name {
            "first" => Ok(PyTreeDataclassFieldValue::Data(Arc::clone(&self.first))),
            "later" => Err(SourceError::new(
                SourceErrorClass::AttributeError,
                "later getter failed",
            )),
            _ => Err(SourceError::new(
                SourceErrorClass::AttributeError,
                "unknown field",
            )),
        }
    }

    fn dataclass_construct(
        _fields: Vec<(String, PyTreeDataclassFieldValue)>,
    ) -> Result<Self, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::TypeError,
            "not constructed",
        ))
    }
}

#[jax::_src::core::dataclass(init = preserve, eq = none)]
struct SelectiveDataclass {
    value: PyTreeValue,
    #[dataclass(static_field)]
    tag: i32,
}

impl PyTreeDataclass for SelectiveDataclass {
    fn dataclass_get_field(&self, name: &str) -> Result<PyTreeDataclassFieldValue, SourceError> {
        match name {
            "value" => Ok(PyTreeDataclassFieldValue::Data(Arc::clone(&self.value))),
            "tag" => Ok(PyTreeDataclassFieldValue::Meta(PyTreeAuxValue::new(
                self.tag,
            ))),
            _ => Err(SourceError::new(
                SourceErrorClass::AttributeError,
                "unknown field",
            )),
        }
    }

    fn dataclass_construct(
        _fields: Vec<(String, PyTreeDataclassFieldValue)>,
    ) -> Result<Self, SourceError> {
        Err(SourceError::new(
            SourceErrorClass::TypeError,
            "not constructed",
        ))
    }
}

#[test]
fn dataclass_explicit_registry_is_selective() {
    let registry = PyTreeRegistry::new(RegistryConfig::default());
    register_dataclass_with_registry::<SelectiveDataclass>(
        &registry,
        ClassToken::native::<SelectiveDataclass>(),
        None,
        None,
        &[],
    )
    .unwrap();
    let macro_registry = PyTreeRegistry::new(RegistryConfig::default());
    jax::macros::_src::tree_util::register_dataclass!(
        SelectiveDataclass,
        ClassToken::native::<SelectiveDataclass>(),
        &macro_registry,
        None,
        None,
        &[],
    )
    .unwrap();
    let tree = value(SelectiveDataclass {
        value: value(11_i32),
        tag: 3,
    });
    assert!(registry.flatten_one_level(&tree).unwrap().is_some());
    assert!(macro_registry.flatten_one_level(&tree).unwrap().is_some());
    assert!(
        default_registry()
            .flatten_one_level(&tree)
            .unwrap()
            .is_none()
    );
}
#[test]
fn dataclass_full_flatten_retains_later_getter_error() {
    register_dataclass::<LaterGetterDataclass>(ClassToken::native::<LaterGetterDataclass>())
        .unwrap();
    let error = tree_flatten(
        &value(LaterGetterDataclass {
            first: value(1_i32),
            later: value(2_i32),
        }),
        None,
    )
    .unwrap_err();
    assert_eq!(error.class, SourceErrorClass::AttributeError);
    assert_eq!(error.message, "later getter failed");
}
#[test]
fn manual_dataclass_registration_consumes_attribute_metadata_first() {
    let token = ClassToken::native::<EarlyAttributedDataclass>();
    register_dataclass::<EarlyAttributedDataclass>(token).unwrap();
    let duplicate = register_dataclass::<EarlyAttributedDataclass>(token).unwrap_err();
    assert_eq!(duplicate.class, SourceErrorClass::ValueError);
    assert!(
        duplicate
            .message
            .contains("Duplicate custom dataclass PyTreeDef")
    );
    let flattened = flatten_one_level(&value(EarlyAttributedDataclass {
        value: value(3_i32),
        tag: 7,
    }))
    .unwrap();
    assert_eq!(flattened.0.len(), 1);
}

#[test]
fn stacked_dataclass_registration_uses_generated_metadata_inventory() {
    let flattened = flatten_one_level(&value(StackedDataclass {
        value: value(4_i32),
        tag: 8,
    }))
    .unwrap();
    assert_eq!(flattened.0.len(), 1);
    let keyed = flatten_one_level_with_keys(&value(StackedDataclass {
        value: value(5_i32),
        tag: 9,
    }))
    .unwrap();
    assert_eq!(
        keyed.0[0].0,
        KeyEntry::GetAttr(GetAttrKey {
            name: "value".to_owned(),
        })
    );
    let (paths, _) = tree_flatten_with_path(
        &value(StackedDataclass {
            value: value(6_i32),
            tag: 10,
        }),
        None,
    )
    .unwrap();
    assert_eq!(
        paths[0].0,
        vec![KeyEntry::GetAttr(GetAttrKey {
            name: "value".to_owned(),
        })]
    );
    assert_eq!(
        flattened
            .1
            .downcast_ref::<jax::tree_util::PyTreeDataclassAux>()
            .unwrap()
            .meta
            .len(),
        1
    );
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
