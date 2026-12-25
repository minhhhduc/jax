use jax::_src::cache_key::{add_flag_prefixes, clear_flag_prefixes, compute_cache_key, get_flag_prefixes};
use jax::_src::compute_on::{check_valid_compute_type, current_compute_type, extend_compute_type};
use jax::_src::dlpack::is_supported_dtype;
use jax::_src::dtypes::DType;
use jax::_src::error_check::{check_error_code, clear_error_list, register_error, NO_ERROR};
use jax::_src::program_order::ProgramOrderOptions;

#[test]
fn runtime_helpers_behave_as_expected() {
    clear_flag_prefixes();
    add_flag_prefixes(["--xla_cpu_"]);
    assert_eq!(get_flag_prefixes(), vec!["--xla_cpu_"]);
    let k1 = compute_cache_key("mod", "cpu", "h");
    clear_flag_prefixes();
    let k2 = compute_cache_key("mod", "cpu", "h");
    assert_ne!(k1, k2);
    let digest = k1.strip_prefix("module-").expect("expected module name prefix");
    assert_eq!(digest.len(), 64);
    assert!(digest.bytes().all(|b| b.is_ascii_hexdigit()));

    assert!(check_valid_compute_type("device_host").is_ok());
    assert!(check_valid_compute_type("gpu_stream:1").is_ok());
    assert!(check_valid_compute_type("bad").is_err());
    {
        let _g = extend_compute_type(Some("device")).unwrap();
        assert_eq!(current_compute_type().as_deref(), Some("device"));
    }
    assert!(current_compute_type().is_none());

    assert!(is_supported_dtype(DType::Float32));
    assert!(is_supported_dtype(DType::Bfloat16));
    assert!(!is_supported_dtype(DType::Float0));

    clear_error_list();
    assert!(check_error_code(NO_ERROR).is_ok());
    let code = register_error("boom", "tb");
    assert_eq!(check_error_code(code).unwrap_err().message, "boom");
    assert!(check_error_code(code + 10).is_err());
    clear_error_list();

    assert!(ProgramOrderOptions::new(true, true, false, vec![]).is_ok());
    assert!(ProgramOrderOptions::new(true, false, false, vec!["x".into()]).is_err());
    assert!(ProgramOrderOptions::new(false, true, false, vec![]).is_err());
}
