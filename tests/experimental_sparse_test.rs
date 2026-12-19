use jax::_src::numpy::error::{Category, parse_category};
use jax::_src::numpy::vectorize::parse_gufunc_signature;
use jax::experimental::sparse::BCOO;

#[test]
fn bcoo_fromdense_todense_and_matvec() {
    let dense = vec![1.0, 0.0, 2.0, 0.0, 3.0, 0.0];
    let sp = BCOO::fromdense(&dense, [2, 3]).unwrap();
    assert_eq!(sp.nse(), 3);
    assert_eq!(sp.todense(), dense);
    assert_eq!(sp.matvec(&[10.0, 20.0, 30.0]).unwrap(), vec![70.0, 60.0]);
    assert!(sp.matvec(&[1.0]).is_err());
    assert!(BCOO::new(vec![1.0], vec![[5, 0]], [2, 3]).is_err());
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
