//! Port of `jax/tests/core_test.py`.

use jax::_src::core::{
    AbstractToken, AbstractValue, AbstractValueRef, SourceError, gensym, is_concrete, typematch,
};

#[test]
fn gensym_and_is_concrete_are_callable() {
    let g = gensym();
    let _ = g;
    let _ = is_concrete;
}

#[test]
fn typematch_no_dtype_check_distinguishes_bracketless_avals() {
    #[derive(Clone, Debug)]
    struct OtherAval;
    impl AbstractValue for OtherAval {
        fn str_short(&self, _: bool, _: bool) -> Result<String, SourceError> {
            Ok("Other".to_owned())
        }
        fn source_repr(&self) -> Result<String, SourceError> {
            Ok("Other".to_owned())
        }
    }
    let tok = AbstractValueRef::new(AbstractToken);
    let other = AbstractValueRef::new(OtherAval);
    assert!(typematch(&tok, &tok, true));
    assert!(!typematch(&tok, &other, true));
}
