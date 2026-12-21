use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::custom_batching::{CustomVmapDescriptor, CustomVmapOptions};

#[test]
fn custom_vmap_frontend_descriptor_registers_and_checks_rule() {
    let function = Arc::new(|args: &[CoreIrValue]| Ok(args.to_vec()));
    let mut descriptor = CustomVmapDescriptor::new(
        function,
        CustomVmapOptions::new("multiply", vec![1]),
    );
    let value: CoreIrValue = Arc::new(3_i32);
    assert!(descriptor.invoke(std::slice::from_ref(&value)).is_ok());
    assert!(descriptor.invoke_vmap(2, &[true], std::slice::from_ref(&value)).is_err());

    descriptor.def_vmap(Arc::new(|axis_size, in_batched, args| {
        Ok((args.to_vec(), vec![axis_size > 0 && in_batched[0]]))
    }));
    let (outputs, out_batched) = descriptor
        .invoke_vmap(2, &[true], std::slice::from_ref(&value))
        .unwrap();
    assert_eq!(outputs.len(), 1);
    assert_eq!(out_batched, [true]);
}
