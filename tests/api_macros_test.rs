#[jax::macros::jit_attr]
fn bare_jitted(x: f64) -> f64 {
    x + 1.0
}

#[jax::macros::jit_attr(
    static_argnums = [0, -1],
    static_argnames = ["mode"],
    donate_argnums = 1,
    donate_argnames = "buf",
    keep_unused = true,
    inline = true,
    backend = "cpu",
)]
pub fn configured_jitted(x: f64, y: f64) -> f64 {
    x * y
}

#[jax::macros::jit_attr(static_argnums = (2,), static_argnames = ("a", "b"))]
fn paren_jitted(x: f64) -> f64 {
    x
}

#[jax::macros::custom_jvp_attr]
fn bare_jvp_fn(x: f64) -> f64 {
    x * x
}

#[jax::macros::custom_jvp_attr(nondiff_argnums = [0, -1], nondiff_argnames = "cfg")]
pub fn configured_jvp_fn(flag: bool, x: f64) -> f64 {
    if flag { x } else { -x }
}

#[jax::macros::custom_vjp_attr]
fn bare_vjp_fn(x: f64) -> f64 {
    x + 2.0
}

#[jax::macros::custom_vjp_attr(nondiff_argnums = 0, nondiff_argnames = ["axis", "keepdims"])]
pub fn configured_vjp_fn(axis: i64, x: f64) -> f64 {
    let _ = axis;
    x * 3.0
}

#[test]
fn jit_attribute_macro_preserves_fn_and_emits_options_helper() {
    assert_eq!(bare_jitted(2.0), 3.0);
    let bare_opts = __jax_jit_options_bare_jitted();
    assert!(bare_opts.static_argnums.is_empty());
    assert!(bare_opts.static_argnames.is_empty());
    assert!(bare_opts.donate_argnums.is_empty());
    assert!(bare_opts.donate_argnames.is_empty());
    assert!(!bare_opts.keep_unused);
    assert!(!bare_opts.inline);
    assert!(bare_opts.compiler_options.is_none());

    assert_eq!(configured_jitted(3.0, 4.0), 12.0);
    let cfg_opts = __jax_jit_options_configured_jitted();
    assert_eq!(cfg_opts.static_argnums, vec![0, -1]);
    assert_eq!(cfg_opts.static_argnames, vec!["mode".to_owned()]);
    assert_eq!(cfg_opts.donate_argnums, vec![1]);
    assert_eq!(cfg_opts.donate_argnames, vec!["buf".to_owned()]);
    assert!(cfg_opts.keep_unused);
    assert!(cfg_opts.inline);
    let comp_opts = cfg_opts
        .compiler_options
        .expect("backend option should populate compiler_options");
    assert_eq!(
        comp_opts
            .get("backend")
            .and_then(|v| v.downcast_ref::<String>())
            .map(String::as_str),
        Some("cpu")
    );

    assert_eq!(paren_jitted(5.0), 5.0);
    let paren_opts = __jax_jit_options_paren_jitted();
    assert_eq!(paren_opts.static_argnums, vec![2]);
    assert_eq!(
        paren_opts.static_argnames,
        vec!["a".to_owned(), "b".to_owned()]
    );
}

#[test]
fn custom_derivative_attribute_macros_preserve_fn_and_emit_nondiff_helpers() {
    assert_eq!(bare_jvp_fn(4.0), 16.0);
    assert_eq!(
        __jax_custom_jvp_nondiff_bare_jvp_fn(),
        (Vec::<isize>::new(), Vec::<String>::new())
    );

    assert_eq!(configured_jvp_fn(true, 5.0), 5.0);
    assert_eq!(
        __jax_custom_jvp_nondiff_configured_jvp_fn(),
        (vec![0, -1], vec!["cfg".to_owned()])
    );

    assert_eq!(bare_vjp_fn(3.0), 5.0);
    assert_eq!(
        __jax_custom_vjp_nondiff_bare_vjp_fn(),
        (Vec::<isize>::new(), Vec::<String>::new())
    );

    assert_eq!(configured_vjp_fn(1, 2.0), 6.0);
    assert_eq!(
        __jax_custom_vjp_nondiff_configured_vjp_fn(),
        (vec![0], vec!["axis".to_owned(), "keepdims".to_owned()])
    );
}
