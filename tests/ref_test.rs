use jax::_src::r#ref::new_ref;

#[test]
fn new_ref_supports_get_set_and_validates_kind() {
    let r = new_ref(10i32, None, None, false).unwrap();
    assert_eq!(r.get(), 10);
    assert_eq!(r.kind(), None);
    assert!(!r.pin());
    r.set(42);
    assert_eq!(r.get(), 42);

    let r_pinned = new_ref(1.5f32, None, Some("no_grad_no_remat"), true).unwrap();
    assert_eq!(r_pinned.kind(), Some("no_grad_no_remat"));
    assert!(r_pinned.pin());

    assert!(new_ref(0i32, None, Some("invalid_kind"), false).is_err());
}
