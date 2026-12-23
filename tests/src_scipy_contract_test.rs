use jax::{
    _src::scipy::{bessel, signal, special},
    scipy::signal as public_signal,
};

#[test]
fn internal_scipy_public_surfaces_match_source() {
    assert_eq!(bessel::SRC_BESSEL_PUBLIC_EXPORTS, &["iv", "jn", "kn", "yn"]);
    assert!(bessel::has_bessel_export("jn"));
    assert!(!bessel::has_bessel_export("_jn"));

    assert_eq!(signal::SRC_SIGNAL_PUBLIC_EXPORTS.len(), 11);
    assert!(signal::has_signal_export("fftconvolve"));
    assert!(signal::has_signal_export("istft"));
    assert!(!signal::has_signal_export("_fft_helper"));

    assert!(special::has_src_special_export("gammainccinv"));
    assert!(special::has_src_special_export("hyp2f1"));
    assert!(!special::has_src_special_export("_gammaincinv_impl"));
}

#[test]
fn signal_argument_contracts_retain_source_defaults() {
    assert!(signal::is_valid_signal_mode("full"));
    assert!(signal::is_valid_signal_mode("same"));
    assert!(signal::is_valid_signal_mode("valid"));
    assert!(!signal::is_valid_signal_mode("wrap"));
    assert!(signal::is_valid_signal_method("auto"));
    assert!(signal::is_valid_signal_method("direct"));
    assert!(signal::is_valid_signal_method("fft"));
    assert!(!signal::is_valid_signal_method("unknown"));

    assert_eq!(public_signal::hann_window(1), vec![1.0]);
    assert_eq!(public_signal::hamming_window(1), vec![1.0]);
}
