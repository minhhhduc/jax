//! JAX 0.12.1 array_serialization and jax2tf frontend boundaries.
use jax::experimental::{
    array_serialization::{rusttree_serialization as tree, rusttree_serialization_utils as wire},
    jax2tf as tf,
};
use serde_json::json;

// serialization.fbs: PyTreeDefKind.leaf = 0 (default), no children.
// Root offset 8, empty vtable [4,4], table pointing back four bytes.
const LEAF: &str = "CAAAAAQABAAEAAAA";

#[test]
fn decode_single_leaf_flatbuffer() {
    let repr = json!({"__jax_pytreedef_repr":LEAF,"__jax_leaf_ids":[0]});
    wire::deserialize_rusttreedef(&repr).unwrap();
}
#[test]
fn encode_single_leaf_flatbuffer() {
    let repr = wire::serialize_rusttreedef(&json!({"kind":"leaf","children":0}), 1).unwrap();
    assert_eq!(
        repr,
        json!({"__jax_pytreedef_repr":LEAF,"__jax_leaf_ids":[0]})
    );
}
#[test]
fn remote_prefix_after_path_normalization() {
    for prefix in ["gs:/", "s3:/", "gs://", "s3://"] {
        assert!(
            tree::is_remote_path(&format!("{prefix}bucket/path")),
            "{prefix}"
        );
    }
}
#[test]
fn resolve_nonexistent_local_path() {
    assert!(tree::normalize_path("missing-checkpoint/subdir").is_absolute());
}
#[test]
fn path_limit_counts_utf8_bytes_only_for_multiple_processes() {
    let boundary = "é".repeat(2048);
    tree::validate_remote_path_length(&boundary, true).unwrap();
    let over = boundary + "a";
    tree::validate_remote_path_length(&over, false).unwrap();
    assert_eq!(
        tree::validate_remote_path_length(&over, true).unwrap_err(),
        "Path exceeds maximum length of 4096 in multiprocess case."
    );
}
#[test]
fn number_descriptions_preserve_leaf_type() {
    assert_eq!(tree::leaf_to_desc(&json!(3)), "int");
    assert_eq!(tree::leaf_to_desc(&json!(3.25)), "float");
}
#[test]
fn literal_null_description_is_a_string() {
    // _desc_to_leaf checks identity with None before attempting a regex match.
    assert_eq!(tree::desc_to_leaf("null").unwrap(), json!("null"));
}
#[test]
fn nonmatching_array_descriptions_pass_through() {
    for s in [
        "Array(float32[-1])",
        "Array(float32[x])",
        "Array(float-32[1])",
        "Array(float32[1.0])",
    ] {
        assert_eq!(tree::desc_to_leaf(s).unwrap(), json!(s));
    }
}
#[test]
fn descriptor_prefix_match() {
    assert_eq!(
        tree::desc_to_leaf("Array(int32[2]) trailing").unwrap(),
        json!({"dtype":"int32","shape":[2]})
    );
}
#[test]
fn descriptor_skips_empty_fields() {
    assert_eq!(
        tree::desc_to_leaf("Array(float32[2,, 3, ])").unwrap(),
        json!({"dtype":"float32","shape":[2,3]})
    );
}
#[test]
fn descriptor_scalar_and_zero_dim() {
    for shape in [vec![], vec![0, 3]] {
        let x = json!({"dtype":"float32","shape":shape});
        assert_eq!(tree::desc_to_leaf(&tree::leaf_to_desc(&x)).unwrap(), x);
    }
}
#[test]
fn tf_complex_dtype() {
    assert_eq!(tf::to_jax_dtype("complex64").unwrap(), "complex64");
}
#[test]
fn tf_canonicalizes_wide_types_with_default_x64_disabled() {
    for (input, expected) in [
        ("float64", "float32"),
        ("int64", "int32"),
        ("uint64", "uint32"),
        ("complex128", "complex64"),
    ] {
        assert_eq!(tf::to_jax_dtype(input).unwrap(), expected);
    }
}
#[test]
fn tf_invalid_platform_repr() {
    let err = tf::ConvertOptions::default()
        .with_platforms(["cpu", "gpu"])
        .validate()
        .unwrap_err();
    let jax::_src::core::CoreIrError::Source(e) = err else {
        panic!("expected a source error")
    };
    assert_eq!(e.class, jax::_src::core::SourceErrorClass::ValueError);
    assert_eq!(
        e.message,
        "native_serialization_platforms must be a sequence containing a subset of {'cpu', 'cuda', 'rocm', 'tpu'}. Got: ['cpu', 'gpu']"
    );
}
#[test]
fn tf_concrete_function_indices_reuse_first_match() {
    let mut names = vec!["a".to_owned(), "b".to_owned(), "a".to_owned()];
    assert_eq!(
        tf::add_to_call_tf_concrete_function_list("a", &mut names),
        0
    );
    assert_eq!(
        tf::add_to_call_tf_concrete_function_list("c", &mut names),
        3
    );
    assert_eq!(names, ["a", "b", "a", "c"]);
}

mod sparse {
    use jax::_src::core::{CoreIrError, SourceErrorClass};
    use jax::experimental::sparse::{BCOO, CSR};

    #[test]
    fn bcoo_data_shape() {
        let CoreIrError::Source(e) = BCOO::new(vec![1.], vec![[0, 0]; 2], [2, 2]).unwrap_err()
        else {
            panic!()
        };
        assert_eq!(e.class, SourceErrorClass::ValueError);
        assert_eq!(
            e.message,
            "Invalid data.shape=(1,) for nse=2, n_batch=0, n_dense=0"
        );
    }

    // _bcoo_todense_impl scatters with add. Out-of-bounds padding is dropped.
    #[test]
    fn bcoo_padding() {
        let a = BCOO::new(vec![2., 0., 3.], vec![[0, 0], [1, 2], [0, 1]], [1, 2]).unwrap();
        assert_eq!(a.nse(), 3);
        assert_eq!(a.todense().unwrap(), [2., 3.]);
    }
    #[test]
    fn bcoo_out_of_bounds() {
        let a = BCOO::new(vec![2., 4., 8.], vec![[0, 1], [0, 2], [1, 0]], [1, 2]).unwrap();
        assert_eq!(a.todense().unwrap(), [0., 2.]);
    }
    #[test]
    fn bcoo_duplicates() {
        let a = BCOO::new(vec![2., 4., -2.], vec![[1, 1], [0, 0], [1, 1]], [2, 2]).unwrap();
        assert_eq!(a.nse(), 3);
        assert_eq!(a.todense().unwrap(), [4., 0., 0., 0.]);
        assert_eq!(a.matvec(&[3., 5.]).unwrap(), [12., 0.]);
    }
    #[test]
    fn csr_duplicates() {
        let a = CSR::new(vec![2., 4., 3.], vec![0, 0, 1], vec![0, 2, 3], [2, 2]).unwrap();
        assert_eq!(a.todense().unwrap(), [6., 0., 0., 3.]);
    }
    #[test]
    fn csr_unsorted_columns() {
        let a = CSR::new(vec![2., 4., 3.], vec![2, 0, 1], vec![0, 3], [1, 3]).unwrap();
        assert_eq!(a.todense().unwrap(), [4., 3., 2.]);
    }
    #[test]
    fn csr_empty_rows() {
        let a = CSR::new(vec![7.], vec![1], vec![0, 0, 1, 1], [3, 2]).unwrap();
        assert_eq!(a.todense().unwrap(), [0., 0., 0., 7., 0., 0.]);
        assert_eq!(
            a.transpose().unwrap().todense().unwrap(),
            [0., 0., 0., 0., 7., 0.]
        );
    }

    #[test]
    fn rectangular_dense_round_trip_and_products() {
        for m in 0..=3 {
            for n in 0..=3 {
                for mask in 0..(1 << (m * n)) {
                    let data: Vec<_> = (0..m * n)
                        .map(|i| {
                            if mask & (1 << i) == 0 {
                                0.
                            } else {
                                i as f64 + 1.
                            }
                        })
                        .collect();
                    let a = BCOO::fromdense(&data, [m, n]).unwrap();
                    let b = CSR::fromdense(&data, [m, n]).unwrap();
                    assert_eq!(a.todense().unwrap(), data);
                    assert_eq!(b.todense().unwrap(), data);
                    let x: Vec<_> = (0..n).map(|i| i as f64 - 1.).collect();
                    let y: Vec<f64> = (0..m)
                        .map(|i| (0..n).map(|j| data[i * n + j] * x[j]).sum())
                        .collect();
                    assert_eq!(a.matvec(&x).unwrap(), y);
                    assert_eq!(b.matvec(&x).unwrap(), y);
                    assert_eq!(b.matmul_dense(&x, 1).unwrap(), y);
                    assert_eq!(
                        b.transpose()
                            .unwrap()
                            .transpose()
                            .unwrap()
                            .todense()
                            .unwrap(),
                        data
                    );
                }
            }
        }
    }
}
