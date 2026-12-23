use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::debugging::{debug_callback, debug_print};

#[test]
fn debugging_frontend_callback_and_print_contracts() {
    let seen = Arc::new(std::sync::Mutex::new(0_usize));
    let seen_callback = Arc::clone(&seen);
    let spec = debug_callback(
        Arc::new(move |args: &[CoreIrValue]| {
            *seen_callback.lock().unwrap() = args.len();
            Ok(())
        }),
        true,
        false,
    );
    let value: CoreIrValue = Arc::new(4_i32);
    spec.invoke(std::slice::from_ref(&value)).unwrap();
    assert_eq!(*seen.lock().unwrap(), 1);
    assert!(spec.ordered);
    assert!(!spec.partitioned);

    let print = debug_print("value={} {{escaped}}", 1, false, true).unwrap();
    assert_eq!(print.placeholder_count, 1);
    assert!(print.partitioned);
    assert!(debug_print("bad {", 0, false, false).is_err());
    assert!(debug_print("{}", 0, false, false).is_err());
}
