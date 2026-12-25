use jax::_src::numpy::error::{Category, parse_category};
use jax::_src::numpy::vectorize::parse_gufunc_signature;
use jax::experimental::sparse::{BCOO, CSR};

#[test]
fn bcoo_fromdense_todense_and_matvec() {
    let dense = vec![1.0, 0.0, 2.0, 0.0, 3.0, 0.0];
    let sp = BCOO::fromdense(&dense, [2, 3]).unwrap();
    assert_eq!(sp.nse(), 3);
    assert_eq!(sp.todense().unwrap(), dense);
    assert_eq!(sp.matvec(&[10.0, 20.0, 30.0]).unwrap(), vec![70.0, 60.0]);
    assert!(sp.matvec(&[1.0]).is_err());
    // In JAX 0.12.1 BCOO allows OOB padding indices and drops them on materialization.
    let padded = BCOO::new(vec![1.0], vec![[5, 0]], [2, 3]).unwrap();
    assert_eq!(padded.todense().unwrap(), vec![0.0; 6]);
}

#[test]
fn csr_constructor_validates_structure() {
    let valid = CSR::new(
        vec![1.0, 2.0],
        vec![0, 2],
        vec![0, 1, 2],
        [2, 3],
    )
    .unwrap();
    assert_eq!(valid.matvec(&[1.0, 2.0, 3.0]).unwrap(), vec![1.0, 6.0]);

    assert!(CSR::new(vec![1.0], vec![0], vec![0, 2], [1, 2]).is_err());
    assert!(CSR::new(vec![1.0], vec![2], vec![0, 1], [1, 2]).is_err());

    let malformed = CSR {
        data: vec![1.0],
        indices: vec![0],
        indptr: vec![0],
        shape: [1, 1],
    };
    // Unsorted / OOB coordinates are dropped/canonicalized on materialization in JAX 0.12.1.
    assert_eq!(malformed.matvec(&[1.0]).unwrap(), vec![0.0]);
    assert_eq!(malformed.todense().unwrap(), vec![0.0]);
    assert!(CSR::fromdense(&[], [usize::MAX, 2]).is_err());
}

#[test]
fn sparse_materialization_uses_validated_native_boundaries() {
    let bcoo = BCOO {
        data: vec![2.0, 3.0],
        indices: vec![[0, 1], [0, 1]],
        shape: [1, 2],
    };
    assert_eq!(bcoo.todense().unwrap(), vec![0.0, 5.0]);
    assert_eq!(bcoo.matvec(&[4.0, 5.0]).unwrap(), vec![25.0]);

    let malformed = BCOO {
        data: vec![1.0],
        indices: vec![[2, 0]],
        shape: [1, 1],
    };
    // JAX 0.12.1 drops out-of-bounds BCOO padding coordinates on materialization.
    assert_eq!(malformed.todense().unwrap(), vec![0.0]);
    assert_eq!(malformed.matvec(&[1.0]).unwrap(), vec![0.0]);
}

#[test]
fn sparse_shape_contracts_reject_unrepresentable_dense_storage() {
    use jax::_src::core::{CoreIrError, SourceErrorClass};

    fn source_error(error: CoreIrError) -> jax::_src::core::SourceError {
        match error {
            CoreIrError::Source(error) => error,
            other => panic!("expected a source error, got {other:?}"),
        }
    }

    assert_eq!(
        source_error(
            BCOO::new(vec![1.0], vec![[0, 0]], [usize::MAX, 2]).unwrap_err()
        )
        .class(),
        SourceErrorClass::OverflowError
    );
    assert_eq!(
        source_error(
            CSR::new(vec![], vec![], vec![], [usize::MAX, 0]).unwrap_err()
        )
        .class(),
        SourceErrorClass::OverflowError
    );
}

#[test]
fn numpy_error_and_vectorize_signature_parsing() {
    assert_eq!(parse_category("oob").unwrap(), Category::Oob);
    assert!(parse_category("nan").is_err());
    assert!(parse_category("divide").is_err());
    assert!(parse_category("unknown").is_err());

    let sig = parse_gufunc_signature("(m,n),(n,p)->(m,p)").unwrap();
    assert_eq!(sig.inputs, vec![vec!["m", "n"], vec!["n", "p"]]);
    assert_eq!(sig.outputs, vec![vec!["m", "p"]]);
    let scalar = parse_gufunc_signature("(n),(n)->()").unwrap();
    assert_eq!(scalar.outputs, vec![Vec::<String>::new()]);
    assert!(parse_gufunc_signature("(n)").is_err());
}
