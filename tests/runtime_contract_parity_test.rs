//! Frontend contracts from JAX 0.12.1. No hardware or cluster services required.
use jax::_src::clusters::{cluster::ClusterContext, k8s_cluster, slurm_cluster::SlurmCluster};
use jax::_src::core::SourceErrorClass;
use jax::_src::custom_partitioning_sharding_rule::str_to_sdy_sharding_rule;
use jax::_src::debugger::core as debugger;
use jax::_src::dtypes::DType;
use jax::_src::pallas::mosaic::interpret::{
    race_detection_state, utils::RangeEntry, vector_clock::NpVectorClock,
};
use jax::_src::pallas::mosaic_gpu::core as gpu;
use jax::_src::thunky::thunky::{self, SliceSpec};
use jax::_src::{callback, compilation_cache as cache, compute_on, config, dlpack, sharding_impls};
use std::sync::Arc;

#[test]
fn boolean_environment_tokens_and_defaults() {
    for value in [
        "Y", "yEs", "T", "TRUE", "On", "1", "N", "No", "F", "False", "Off", "0",
    ] {
        let expected = matches!(value, "Y" | "yEs" | "T" | "TRUE" | "On" | "1");
        assert_eq!(
            config::bool_env_from("A", !expected, |_| Some(value.into())).unwrap(),
            expected
        );
    }
    assert!(config::bool_env_from("A", true, |_| None).unwrap());
    assert_eq!(
        config::bool_env_from("A", false, |_| Some("YeP".into()))
            .unwrap_err()
            .to_string(),
        "invalid truth value 'yep' for environment 'A'"
    );
}

#[test]
fn compute_context_restores_nested_calls() {
    assert_eq!(compute_on::current_compute_type(), None);
    let _outer = compute_on::extend_compute_type(Some("device")).unwrap();
    {
        let _inner = compute_on::extend_compute_type(Some("gpu_stream:2")).unwrap();
        let _noop = compute_on::extend_compute_type(None).unwrap();
        assert_eq!(
            compute_on::current_compute_type().as_deref(),
            Some("gpu_stream:2")
        );
    }
    assert_eq!(
        compute_on::current_compute_type().as_deref(),
        Some("device")
    );
}

#[test]
fn debugger_ties_follow_registration_order() {
    let first: debugger::DebuggerCallback = Arc::new(|_| {});
    debugger::try_register_debugger("alpha", first.clone(), 7).unwrap();
    debugger::try_register_debugger("zulu", Arc::new(|_| {}), 7).unwrap();
    let err = debugger::try_register_debugger("alpha", Arc::new(|_| {}), 9).unwrap_err();
    assert_eq!(err.source_class(), Some(SourceErrorClass::ValueError));
    assert!(Arc::ptr_eq(
        &debugger::get_debugger(Some("alpha")).unwrap(),
        &first
    ));
    assert!(Arc::ptr_eq(&debugger::get_debugger(None).unwrap(), &first));
}

#[test]
fn callback_vectorization_and_ordering() {
    for method in [
        "sequential",
        "sequential_unrolled",
        "expand_dims",
        "broadcast_all",
        "legacy_vectorized",
    ] {
        callback::CallbackSpec::validate_vmap_method(Some(method)).unwrap();
    }
    callback::CallbackSpec::validate_vmap_method(None).unwrap();
    let err = callback::CallbackSpec::validate_vmap_method(Some("parallel")).unwrap_err();
    assert_eq!(err.source_class(), Some(SourceErrorClass::ValueError));
    callback::validate_io_callback_vmap(false).unwrap();
    assert!(
        callback::validate_io_callback_vmap(true)
            .unwrap_err()
            .to_string()
            .contains("Cannot `vmap` ordered IO callback.")
    );
}

#[test]
fn dlpack_dtype_matrix() {
    for dt in [
        DType::Bool,
        DType::Int8,
        DType::Int16,
        DType::Int32,
        DType::Int64,
        DType::Uint8,
        DType::Uint16,
        DType::Uint32,
        DType::Uint64,
        DType::Float16,
        DType::Bfloat16,
        DType::Float32,
        DType::Float64,
        DType::Complex64,
        DType::Complex128,
    ] {
        assert!(dlpack::is_supported_dtype(dt), "{dt:?}");
    }
    for dt in [DType::Int4, DType::Uint4] {
        assert!(!dlpack::is_supported_dtype(dt));
    }
}

#[test]
fn dlpack_version_floor_and_exception() {
    for version in [None, Some((0, 5)), Some((1, 0)), Some((2, 0))] {
        dlpack::validate_max_version(version).unwrap();
    }
    let err = dlpack::validate_max_version(Some((0, 4))).unwrap_err();
    assert_eq!(format!("{:?}", err.source_class().unwrap()), "BufferError");
    assert!(err.to_string().contains(
        "JAX does not support any version below (0, 5) but version ((0, 4)) was requested."
    ));
}

#[test]
fn cache_time_prefix_is_big_endian() {
    let encoded = cache::combine_executable_and_time(&[0, 255], 0x01234567);
    assert_eq!(encoded, [1, 35, 69, 103, 0, 255]);
    assert_eq!(
        cache::extract_executable_and_time(&encoded).unwrap(),
        (vec![0, 255], 0x01234567)
    );
}

#[test]
fn sharding_recovers_every_axis_order_with_a_unit_dimension() {
    let named = [
        ("x".into(), 2),
        ("unit".into(), 1),
        ("y".into(), 3),
        ("z".into(), 2),
    ];
    let sizes = [2, 3, 2];
    for order in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let mut assignment = Vec::new();
        for i in 0..sizes[order[0]] {
            for j in 0..sizes[order[1]] {
                for k in 0..sizes[order[2]] {
                    let mut coord = [0; 3];
                    coord[order[0]] = i;
                    coord[order[1]] = j;
                    coord[order[2]] = k;
                    assignment.push(6 * coord[0] + 2 * coord[1] + coord[2]);
                }
            }
        }
        let axes = sharding_impls::unflatten_array(&named, &assignment).unwrap();
        assert_eq!(axes, order.map(|axis| ["x", "y", "z"][axis]));
    }
}

#[test]
fn sharding_parser_rejects_single_factor_groups() {
    assert_eq!(
        str_to_sdy_sharding_rule("(a) -> a").unwrap_err(),
        "Brackets should contain at least two factors"
    );
}

#[test]
fn sharding_parser_distinguishes_ellipsis_and_bad_punctuation() {
    assert!(str_to_sdy_sharding_rule("... i j, j k -> ... i k").is_ok());
    for (rule, msg) in [
        (
            "i . -> i",
            "Character '.' must be used inside ellipsis '...'",
        ),
        (
            "i ... -> i",
            "Ellipsis can only be used at the beginning of a dimension",
        ),
        ("i -> j -> k", "There is no -> in rule: 'i -> j -> k'"),
    ] {
        assert_eq!(str_to_sdy_sharding_rule(rule).unwrap_err(), msg);
    }
}

struct Slurm(&'static str);
impl ClusterContext for Slurm {
    fn env(&self, name: &str) -> Option<String> {
        match name {
            "SLURM_STEP_NODELIST" => Some(self.0.into()),
            "SLURM_JOB_ID" => Some("4097".into()),
            _ => None,
        }
    }
}

#[test]
fn slurm_first_node_and_ephemeral_port() {
    for spec in [
        "node001",
        "node001,node2",
        "node[001-015],node2",
        "node[001,007-015],node2",
    ] {
        assert_eq!(
            SlurmCluster::get_coordinator_address(&Slurm(spec), None, None).unwrap(),
            "node001:61441"
        );
        assert_eq!(
            SlurmCluster::get_coordinator_address(&Slurm(spec), None, Some("5555")).unwrap(),
            "node001:5555"
        );
    }
}

#[test]
fn kubernetes_coordinator_contract() {
    assert_eq!(k8s_cluster::normalize_coordinator_port(Some("")), "55527");
    assert_eq!(
        k8s_cluster::normalize_coordinator_port(Some("8123")),
        "8123"
    );
    k8s_cluster::validate_controller_kind("Job").unwrap();
    assert!(k8s_cluster::validate_controller_kind("Deployment").is_err());
}

#[test]
fn thunky_memset_requires_32_bit_scalar_and_elements() {
    let buf = SliceSpec::new(0, [2], DType::Float32).unwrap();
    thunky::validate_memset_value(&buf, DType::Int32).unwrap();
    let scalar = thunky::validate_memset_value(&buf, DType::Int16).unwrap_err();
    assert_eq!(
        scalar.source_class(),
        Some(SourceErrorClass::NotImplementedError)
    );
    let short = SliceSpec::new(0, [4], DType::Float16).unwrap();
    let element = thunky::validate_memset_value(&short, DType::Float32).unwrap_err();
    assert_eq!(
        element.source_class(),
        Some(SourceErrorClass::NotImplementedError)
    );
}

#[test]
fn thunky_pairs_check_uniqueness_after_modulo() {
    assert_eq!(
        thunky::normalize_collective_permute_pairs(&[(2, 3), (3, 2)], 2).unwrap(),
        [(0, 1), (1, 0)]
    );
    for pairs in [[(0, 0), (2, 1)], [(0, 0), (1, 2)]] {
        assert!(thunky::normalize_collective_permute_pairs(&pairs, 2).is_err());
    }
}

#[test]
fn mosaic_alignment_uses_python_remainder() {
    for (x, a, result) in [(3, 4, 4), (-3, 4, 0), (4, 4, 4), (3, -4, 0), (-3, -4, -4)] {
        assert_eq!(gpu::align_to(x, a).unwrap(), result, "align_to({x}, {a})");
    }
}

#[test]
fn mosaic_ref_group_aligns_each_start_but_not_the_end() {
    let a = gpu::RefShape {
        shape: &[3],
        dtype: DType::Float32,
    };
    let b = gpu::RefShape {
        shape: &[2],
        dtype: DType::Int4,
    };
    assert_eq!(gpu::ref_group_size(&[a, b]).unwrap(), 1025);
    let err = gpu::ref_group_size(&[gpu::RefShape {
        shape: &[1],
        dtype: DType::Int4,
    }])
    .unwrap_err();
    assert_eq!(err.source_class(), Some(SourceErrorClass::ValueError));
}

#[test]
fn mosaic_vector_clock_partial_order() {
    let mut a = NpVectorClock::new(2);
    let mut b = a.clone();
    a.inc(0).unwrap();
    b.inc(1).unwrap();
    assert!(!a.ordered(&b));
    a.update(&b);
    assert!(b.lt(&a));
    assert!(!a.lt(&a));
}

#[test]
fn mosaic_vector_clock_broadcasts_singleton_update() {
    let mut a = NpVectorClock::new(2);
    let mut b = NpVectorClock::new(1);
    b.inc(0).unwrap();
    a.update(&b);
    assert_eq!(a.clock, [1, 1]);
}

#[test]
fn mosaic_range_padding_matches_slice_none_with_integer() {
    // _ranges_overlap pads missing dimensions with slice(None). The Python
    // helper returns False for that slice paired with an integer index.
    assert!(!race_detection_state::ranges_overlap(
        &[RangeEntry::Index(0)],
        &[RangeEntry::Index(0), RangeEntry::Index(1)]
    ));
}
