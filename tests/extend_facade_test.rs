use jax::extend::{core, linear_util, source_info_util};

#[test]
fn public_extend_facades_expose_existing_symbols() {
    let _ = core::AbstractToken;
    let _ = core::Effects::new();
    let _ = std::mem::size_of::<core::ClosedJaxpr>();
    let _ = std::mem::size_of::<linear_util::StoreException>();
    let _ = std::mem::size_of::<linear_util::WrappedFun>();

    let stack = source_info_util::new_name_stack();
    let mut manager = source_info_util::set_name_stack(stack.clone());
    manager.enter();
    assert_eq!(source_info_util::current_name_stack(), stack);
    manager.exit().expect("exit");
}
