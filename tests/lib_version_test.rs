use jax::_src::lib::{JaxlibVersionError, check_jaxlib_version};
use jax::macros::_src::lib::check_jaxlib_version as check_jaxlib_version_macro;
use num_bigint::BigInt;

fn version(parts: &[u32]) -> Vec<BigInt> {
    parts.iter().copied().map(BigInt::from).collect()
}

#[test]
fn accepts_suffixes_and_preserves_dotted_tuple_order() {
    assert_eq!(
        check_jaxlib_version("2.5.dev234", "1.2.3", "1.2.3").unwrap(),
        version(&[1, 2, 3])
    );
    assert!(check_jaxlib_version("0.12", "0.12.0", "0.12").is_err());
    assert_eq!(
        check_jaxlib_version("0.12.0", "0.12", "0.12").unwrap(),
        version(&[0, 12])
    );
}

#[test]
fn parser_requires_ascii_prefix_and_reports_the_first_bad_input() {
    for input in ["", "dev1.2", "¹.2", "１.２", "=1.2"] {
        let error = check_jaxlib_version(input, "1.2", "1.0").unwrap_err();
        assert_eq!(error.parse_input(), Some(input));
        assert_eq!(
            error.to_string(),
            format!("Unable to parse jaxlib version '{input}'")
        );
    }

    // A suffix starts where the source regex stops, including before a
    // malformed next dotted component.
    assert_eq!(
        check_jaxlib_version("1.2.3rc1", "1.2.3+local", "1.0").unwrap(),
        version(&[1, 2, 3])
    );
    assert_eq!(
        check_jaxlib_version("1.2.abc", "1.2", "1.0").unwrap(),
        version(&[1, 2])
    );
    assert_eq!(
        check_jaxlib_version("1.2.", "1.2", "1.0").unwrap(),
        version(&[1, 2])
    );
}

#[test]
fn parsing_happens_jax_then_minimum_then_jaxlib() {
    let error = check_jaxlib_version("bad-jax", "bad-native", "bad-minimum").unwrap_err();
    assert_eq!(error.parse_input(), Some("bad-jax"));

    let error = check_jaxlib_version("1.2", "bad-native", "bad-minimum").unwrap_err();
    assert_eq!(error.parse_input(), Some("bad-minimum"));

    let error = check_jaxlib_version("1.2", "bad-native", "1.0").unwrap_err();
    assert_eq!(error.parse_input(), Some("bad-native"));
}

#[test]
fn bounds_keep_original_strings_and_exact_messages() {
    let error = check_jaxlib_version("1.2.3", "1.0", "1.2.3").unwrap_err();
    assert_eq!(
        error,
        JaxlibVersionError::BelowMinimum {
            jaxlib_version: "1.0".to_owned(),
            minimum_jaxlib_version: "1.2.3".to_owned(),
        }
    );
    assert_eq!(
        error.to_string(),
        "jaxlib is version 1.0, but this version of jax requires version >= 1.2.3."
    );

    let error = check_jaxlib_version("1.2.3", "1.2.4+cuda", "1.0").unwrap_err();
    assert_eq!(
        error,
        JaxlibVersionError::NewerThanJax {
            jaxlib_version: "1.2.4+cuda".to_owned(),
            jax_version: "1.2.3".to_owned(),
        }
    );
    assert_eq!(
        error.to_string(),
        "jaxlib version 1.2.4+cuda is newer than and incompatible with jax version 1.2.3. Please update your jax and/or jaxlib packages."
    );
}

#[test]
fn huge_components_are_not_narrowed() {
    let huge = "999999999999999999999999999999999999999999999999";
    let jax = format!("{huge}.1");
    let jaxlib = format!("{huge}.0");
    let minimum = format!("{huge}.0");
    let result = check_jaxlib_version(&jax, &jaxlib, &minimum).unwrap();
    assert_eq!(result[0], BigInt::parse_bytes(huge.as_bytes(), 10).unwrap());
    assert_eq!(result[1], BigInt::from(0_u8));
}

#[test]
fn macro_forwards_to_the_same_function_once_per_input() {
    let mut calls = Vec::new();
    let result = check_jaxlib_version_macro!(
        {
            calls.push("jax");
            "1.2.3"
        },
        {
            calls.push("jaxlib");
            "1.2.3"
        },
        {
            calls.push("minimum");
            "1.0"
        },
    )
    .unwrap();
    assert_eq!(result, version(&[1, 2, 3]));
    assert_eq!(calls, ["jax", "jaxlib", "minimum"]);
}
