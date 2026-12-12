use std::collections::HashMap;

use jax::_src::clusters::{CloudTpuStatus, ClusterContext, ClusterError, SlurmCluster};
use num_bigint::BigInt;

#[derive(Default)]
struct MapContext {
    values: HashMap<String, String>,
}

impl MapContext {
    fn with(values: &[(&str, &str)]) -> Self {
        Self {
            values: values
                .iter()
                .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
                .collect(),
        }
    }
}

impl ClusterContext for MapContext {
    fn env(&self, name: &str) -> Option<String> {
        self.values.get(name).cloned()
    }
}

fn complete_context(node_list: &str, job_id: &str) -> MapContext {
    MapContext::with(&[
        ("SLURM_JOB_ID", job_id),
        ("SLURM_STEP_NODELIST", node_list),
        ("SLURM_NTASKS", "900719925474099312345"),
        ("SLURM_PROCID", "-7"),
        ("SLURM_LOCALID", "12345678901234567890"),
    ])
}

#[test]
fn slurm_presence_requires_exact_source_environment_keys() {
    let complete = complete_context("node001", "1");
    assert!(SlurmCluster::is_env_present(&complete));

    let missing = MapContext::with(&[
        ("SLURM_JOB_ID", "1"),
        ("SLURM_STEP_NODELIST", "node001"),
        ("SLURM_NTASKS", "2"),
        ("SLURM_PROCID", "0"),
    ]);
    assert!(!SlurmCluster::is_env_present(&missing));
}

#[test]
fn slurm_coordinator_parses_all_source_first_hostname_shapes() {
    for (node_list, expected) in [
        ("node001", "node001:61441"),
        ("node001,host2", "node001:61441"),
        ("node[001-0015],host2", "node001:61441"),
        ("node[001,007-015],host2", "node001:61441"),
    ] {
        let context = complete_context(node_list, "1");
        assert_eq!(
            SlurmCluster::get_coordinator_address(&context, None, None).unwrap(),
            expected
        );
    }
}

#[test]
fn slurm_coordinator_preserves_override_port_and_python_negative_modulo() {
    let context = complete_context("node001", "-1");
    assert_eq!(
        SlurmCluster::get_coordinator_address(&context, None, Some("12345")).unwrap(),
        "node001:12345"
    );
    assert_eq!(
        SlurmCluster::get_coordinator_address(&context, None, None).unwrap(),
        "node001:65535"
    );
}

#[test]
fn slurm_getters_preserve_unbounded_and_negative_integer_values() {
    let context = complete_context("node001", "1");
    assert_eq!(
        SlurmCluster::get_process_count(&context).unwrap(),
        BigInt::parse_bytes(b"900719925474099312345", 10).unwrap()
    );
    assert_eq!(
        SlurmCluster::get_process_id(&context).unwrap(),
        BigInt::from(-7_i32)
    );
    assert_eq!(
        SlurmCluster::get_local_process_id(&context).unwrap(),
        Some(BigInt::parse_bytes(b"12345678901234567890", 10).unwrap())
    );
}

#[test]
fn slurm_integer_parser_accepts_python_style_explicit_plus_sign() {
    let context = MapContext::with(&[("SLURM_PROCID", "+42")]);
    assert_eq!(
        SlurmCluster::get_process_id(&context).unwrap(),
        BigInt::from(42_u8)
    );
}

#[test]
fn slurm_integer_parser_accepts_python_underscores_unicode_decimal_digits_and_space() {
    let context = MapContext::with(&[("SLURM_PROCID", "  +١_٢٣٤  ")]);
    assert_eq!(
        SlurmCluster::get_process_id(&context).unwrap(),
        BigInt::from(1234_u16)
    );

    let fullwidth = MapContext::with(&[("SLURM_PROCID", "－１２")]);
    // Python's int() accepts Unicode decimal digits but only ASCII signs.
    assert!(matches!(
        SlurmCluster::get_process_id(&fullwidth),
        Err(ClusterError::InvalidInteger { .. })
    ));
    let fullwidth_digits = MapContext::with(&[("SLURM_PROCID", "１２３４")]);
    assert_eq!(
        SlurmCluster::get_process_id(&fullwidth_digits).unwrap(),
        BigInt::from(1234_u16)
    );
}

#[test]
fn slurm_integer_parser_handles_adjacent_math_nd_sets_and_non_bmp_adlam() {
    let math_firsts = MapContext::with(&[("SLURM_PROCID", " +\u{1d7d8}\u{1d7d9}_\u{1d7e2} ")]);
    assert_eq!(
        SlurmCluster::get_process_id(&math_firsts).unwrap(),
        BigInt::from(10_u8)
    );

    let math_last_nines = MapContext::with(&[(
        "SLURM_PROCID",
        "\u{1d7d7}\u{1d7e1}\u{1d7eb}\u{1d7f5}\u{1d7ff}",
    )]);
    assert_eq!(
        SlurmCluster::get_process_id(&math_last_nines).unwrap(),
        BigInt::from(99_999_u32)
    );

    let adlam = MapContext::with(&[("SLURM_PROCID", "\u{1e950}_\u{1e959}")]);
    assert_eq!(
        SlurmCluster::get_process_id(&adlam).unwrap(),
        BigInt::from(9_u8)
    );
}

#[test]
fn slurm_missing_and_invalid_environment_values_are_explicit_errors() {
    let missing = MapContext::default();
    assert_eq!(
        SlurmCluster::get_process_id(&missing),
        Err(ClusterError::MissingEnvironment {
            variable: "SLURM_PROCID"
        })
    );

    let invalid = MapContext::with(&[("SLURM_PROCID", "not-an-int")]);
    assert_eq!(
        SlurmCluster::get_process_id(&invalid),
        Err(ClusterError::InvalidInteger {
            variable: "SLURM_PROCID",
            value: "not-an-int".to_owned()
        })
    );
    for value in ["_10", "10_", "1__0"] {
        let invalid = MapContext::with(&[("SLURM_PROCID", value)]);
        let error = SlurmCluster::get_process_id(&invalid).unwrap_err();
        assert_eq!(
            error.to_string(),
            format!("invalid literal for int() with base 10: '{value}'")
        );
    }
    let superscript = MapContext::with(&[("SLURM_PROCID", "1\u{00b2}")]);
    assert_eq!(
        SlurmCluster::get_process_id(&superscript)
            .unwrap_err()
            .to_string(),
        "invalid literal for int() with base 10: '1²'"
    );
}

#[test]
fn unknown_cloud_tpu_context_is_not_fabricated_by_the_provider() {
    let context = complete_context("node001", "1");
    assert_eq!(context.cloud_tpu_status(), CloudTpuStatus::Unknown);
}
