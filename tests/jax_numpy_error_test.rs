//! Port of `jax/tests/jax_numpy_error_test.py`.

use jax::_src::numpy::error::{parse_category, Category};

#[test]
fn parse_category_handles_oob_and_rejects_deprecated_or_invalid() {
    assert_eq!(parse_category("oob").unwrap(), Category::Oob);
    assert!(parse_category("nan").is_err());
    assert!(parse_category("divide").is_err());
    assert!(parse_category("definitely_not_a_category").is_err());
}
