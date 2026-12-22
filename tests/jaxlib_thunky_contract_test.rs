use jaxlib::thunky::{self, python::dialect_search_prefix};

#[test]
fn thunky_python_binding_registers_the_parent_dialect_namespace() {
    assert_eq!(thunky::register_dialect().namespace, "thunky");
    assert_eq!(dialect_search_prefix(), "jaxlib.thunky");
}
