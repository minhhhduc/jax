//! JAX 0.12.1 Array API, vectorization and index helpers.
use jax::_src::{
    core::{
        CoreIrError,
        SourceErrorClass::{self, *},
    },
    dtypes::DType,
    numpy::{array_api_metadata as api, index_tricks as ix, ufunc_api::UfuncInfo, vectorize as v},
};
use std::collections::BTreeMap;
#[track_caller]
fn diagnostic(e: CoreIrError, class: SourceErrorClass, msg: &str) {
    let CoreIrError::Source(e) = e else {
        panic!("expected a source error")
    };
    assert_eq!(e.class, class);
    assert_eq!(e.message, msg);
}
#[test]
fn namespace_version() {
    for version in [None, Some("2025.12")] {
        api::check_api_version(version).unwrap();
    }
    diagnostic(
        api::check_api_version(Some("2024.12")).unwrap_err(),
        ValueError,
        "api_version='2024.12' is not available; available versions are: ['2025.12']",
    );
}
#[test]
fn capabilities() {
    use api::CapabilityValue::{Bool, Int};
    let ns = api::array_namespace_info();
    assert_eq!(ns.default_device(), None);
    assert_eq!(
        ns.capabilities(),
        BTreeMap::from([
            ("boolean indexing", Bool(false)),
            ("data-dependent shapes", Bool(false)),
            ("max dimensions", Int(64))
        ])
    );
}
#[test]
fn default_dtypes() {
    for (x64, i, f, c) in [
        (false, DType::Int32, DType::Float32, DType::Complex64),
        (true, DType::Int64, DType::Float64, DType::Complex128),
    ] {
        assert_eq!(
            api::array_namespace_info().default_dtypes(x64),
            BTreeMap::from([
                ("indexing", i),
                ("integral", i),
                ("real floating", f),
                ("complex floating", c)
            ])
        );
    }
}
macro_rules! kind{
 ($test:ident,$name:literal,[$($basic:literal),+],[$($wide:literal),*])=>{
 #[test]fn $test(){
 for x64 in [false,true]{
 let types=api::array_namespace_info().dtypes_by_kind(x64,Some(&[$name])).unwrap();
 let mut names=vec![$($basic),+];
 if x64{$(names.push($wide);)*}
 names.sort_unstable();
 assert_eq!(types.keys().copied().collect::<Vec<_>>(),names);
 }
 }
 };
}
kind!(
    signed,
    "signed integer",
    ["int8", "int16", "int32"],
    ["int64"]
);
kind!(
    unsigned,
    "unsigned integer",
    ["uint8", "uint16", "uint32"],
    ["uint64"]
);
kind!(
    integral,
    "integral",
    ["int8", "int16", "int32", "uint8", "uint16", "uint32"],
    ["int64", "uint64"]
);
kind!(real, "real floating", ["float32"], ["float64"]);
kind!(complex, "complex floating", ["complex64"], ["complex128"]);
#[test]
fn combined_kinds() {
    for x64 in [false, true] {
        let ns = api::array_namespace_info();
        let all = ns.dtypes_by_kind(x64, None).unwrap();
        assert_eq!(all.len(), if x64 { 13 } else { 9 });
        assert_eq!(all["bool"], DType::Bool);
        assert_eq!(
            ns.dtypes_by_kind(x64, Some(&["bool", "numeric", "numeric"]))
                .unwrap(),
            all
        );
        assert!(ns.dtypes_by_kind(x64, Some(&[])).unwrap().is_empty());
    }
}
#[test]
fn unknown_kind_reports_key() {
    diagnostic(
        api::array_namespace_info()
            .dtypes_by_kind(false, Some(&["unknown"]))
            .unwrap_err(),
        KeyError,
        "'unknown'",
    );
}
#[test]
fn ufunc_nargs_defaults_to_nin() {
    for (nin, nout) in [(1, 1), (2, 1), (2, 2)] {
        assert_eq!(UfuncInfo::new("f", nin, nout, None).nargs(), nin);
    }
}
#[test]
fn ufunc_out_before_where() {
    let u = UfuncInfo::new("add", 2, 1, Some("0"));
    u.check_call_unsupported_args(false, false).unwrap();
    for (out, where_, msg) in [
        (true, true, "out"),
        (true, false, "out"),
        (false, true, "where"),
    ] {
        diagnostic(
            u.check_call_unsupported_args(out, where_).unwrap_err(),
            NotImplementedError,
            &format!("{msg} argument of <jnp.ufunc 'add'>"),
        );
    }
}
#[test]
fn signature_unicode_word_characters() {
    let sig = v::parse_gufunc_signature("(α,β),()->(β),(α)").unwrap();
    assert_eq!(sig.inputs, [vec!["α", "β"], vec![]]);
    assert_eq!(sig.outputs, [vec!["β"], vec!["α"]]);
}
macro_rules! invalid {
    ($name:ident,$s:literal) => {
        #[test]
        fn $name() {
            diagnostic(
                v::parse_gufunc_signature($s).unwrap_err(),
                ValueError,
                concat!("not a valid gufunc signature: ", $s),
            );
        }
    };
}
invalid!(missing_arrow, "(i)");
invalid!(duplicate_arrow, "()->()->()");
invalid!(adjacent_groups, "(i)(j)->(i,j)");
invalid!(leading_separator, ",()->()");
invalid!(trailing_separator, "()->(),");
invalid!(multiple_separators, "(),,()->()");
invalid!(spaces_in_group, "(i, j)->()");
invalid!(spaces_between_groups, "() -> ()");
invalid!(punctuation, "(a-b)->()");
invalid!(nested, "((a))->()");
invalid!(unmatched, "(a)->(b");
invalid!(empty_dimension, "(a,)->()");
#[test]
fn core_dimensions_and_batch_broadcast() {
    let sig = v::parse_gufunc_signature("(m,n),(n,k),()->(m,k)").unwrap();
    let (batch, dims) =
        v::parse_input_dimensions(&[&[2, 1, 3, 4], &[5, 4, 6], &[1, 5]], &sig.inputs, "ctx")
            .unwrap();
    assert_eq!(batch, [2, 5]);
    assert_eq!(
        dims,
        BTreeMap::from([("m".into(), 3), ("n".into(), 4), ("k".into(), 6)])
    );
}
#[test]
fn input_arity() {
    diagnostic(
        v::parse_input_dimensions(&[], &[vec![]], "ctx").unwrap_err(),
        TypeError,
        "wrong number of positional arguments: expected 1, got 0 ctx",
    );
}
#[test]
fn inconsistent_repeated_dim() {
    diagnostic(
        v::update_dim_sizes(
            &mut BTreeMap::new(),
            &[2, 3],
            &["k".into(), "k".into()],
            "ctx",
            true,
        )
        .unwrap_err(),
        ValueError,
        "inconsistent size for core dimension 'k': 3 vs 2 ctx",
    );
}
#[test]
fn too_few_input_dimensions() {
    diagnostic(
        v::update_dim_sizes(
            &mut BTreeMap::new(),
            &[2],
            &["m".into(), "n".into()],
            "ctx",
            true,
        )
        .unwrap_err(),
        ValueError,
        "input with shape (2,) does not have enough dimensions for all core dimensions ('m', 'n') ctx",
    );
}
#[test]
fn too_many_output_dimensions() {
    diagnostic(
        v::update_dim_sizes(&mut BTreeMap::new(), &[2, 3], &["n".into()], "ctx", false)
            .unwrap_err(),
        ValueError,
        "output shape (2, 3) does not match core dimensions ('n',) ctx",
    );
}
#[test]
fn incompatible_batch_dimensions() {
    diagnostic(
        v::parse_input_dimensions(&[&[3, 1], &[4, 1]], &[vec![], vec![]], "ctx").unwrap_err(),
        ValueError,
        "Incompatible shapes for broadcasting: shapes=[(3, 1), (4, 1)]",
    );
}
#[test]
fn range_length_excludes_rounded_stop() {
    assert_eq!(ix::slice_range(0., 1., 0.1).unwrap().len(), 10);
}
#[test]
fn reverse_range_and_concatenation() {
    assert_eq!(ix::slice_range(4., 0., -2.).unwrap(), [4., 2.]);
    let parts: &[&[f64]] = &[&[1., 2.], &[3., 4.]];
    assert_eq!(ix::r_concat(parts), [1., 2., 3., 4.]);
    assert_eq!(ix::c_concat(parts).unwrap(), (vec![1., 3., 2., 4.], 2, 2));
}
