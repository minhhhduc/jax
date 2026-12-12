use std::any::Any;
use std::sync::Arc;

use jax::_src::core::{
    AbstractValue, AbstractValueRef, CoreIrError, CoreIrValue, DropVar, Var, VarNameContext, gensym,
};

#[derive(Clone)]
struct TestAval {
    label: &'static str,
}

impl AbstractValue for TestAval {
    fn clone_aval(&self) -> AbstractValueRef {
        Arc::new(self.clone())
    }

    fn str_short(&self, _short_dtypes: bool, _mesh_axis_types: bool) -> String {
        self.label.to_owned()
    }
}

#[derive(Default)]
struct Names;

impl VarNameContext for Names {
    fn var_name(&self, _var: &Var) -> String {
        "v0".to_owned()
    }
}

#[test]
fn fresh_vars_have_allocation_identity_and_clones_alias() {
    let first = Var::new(TestAval { label: "i32[]" });
    let second = Var::new(TestAval { label: "i32[]" });
    assert!(!first.same_identity(&second));
    assert_ne!(first, second);
    assert!(first.same_identity(&first.clone()));
    assert_eq!(first, first.clone());
    assert!(format!("{first}").starts_with("Var(id="));
    assert!(format!("{first}").ends_with(":i32[]"));
}

#[test]
fn aval_is_mutable_through_identity_aliases() {
    let first = Var::new(TestAval { label: "old" });
    let alias = first.clone();
    first.set_aval(TestAval { label: "new" });
    assert_eq!(alias.aval().str_short(false, false), "new");
}

#[test]
fn dropvar_is_a_var_with_drop_repr_and_ignored_context() {
    let drop = DropVar::new(TestAval { label: "f32[]" });
    let as_var = drop.as_var();
    assert!(as_var.is_drop_var());
    assert!(drop.is_drop_var());
    assert_eq!(format!("{drop:?}"), "_");
    assert_eq!(drop.pretty_print(&Names, false), "_");
    assert_eq!(as_var.pretty_print(&Names, true), "v0");
}

#[test]
fn gensym_returns_constructor_instead_of_counter() {
    let constructor = gensym();
    let value = constructor(Arc::new(TestAval { label: "bool[]" }));
    assert!(!value.is_drop_var());
    assert_eq!(value.aval().str_short(false, false), "bool[]");
}

#[test]
fn abstract_value_source_defaults_and_frontiers_are_explicit() {
    let aval = TestAval { label: "aval" };
    assert!(!aval.is_high());
    assert_eq!(aval.leading_axis_spec(), 0);
    assert_eq!(aval.lo_ty().len(), 1);
    let value: CoreIrValue = Arc::new(7_i32);
    assert_eq!(aval.lower_val(Arc::clone(&value)).unwrap().len(), 1);
    assert!(matches!(
        aval.raise_val(&[]),
        Err(CoreIrError::InvalidArity { .. })
    ));
    assert!(matches!(
        aval.to_tangent_aval(),
        Err(CoreIrError::NotImplemented {
            method: "to_tangent_aval"
        })
    ));
    assert!(matches!(
        aval.dec_rank(1, &()),
        Err(CoreIrError::UnsupportedProvider {
            operation: "mapped_aval"
        })
    ));
}

#[test]
fn mutable_aval_does_not_require_a_python_or_native_runtime() {
    let value: Arc<dyn Any + Send + Sync> = Arc::new(1_u64);
    let aval = TestAval { label: "host" };
    assert_eq!(aval.lower_val(value).unwrap().len(), 1);
}
