use std::any::Any;
use std::sync::Arc;

use num_bigint::BigInt;

use jax::_src::core::{CoreIrValue, PySliceSpec, SourceErrorClass, canonicalize_slice};
use jax::_src::indexing::{
    DimValue, DsliceResult, Slice, SliceAux, ds, dslice, ensure_slice_rusttree,
};
use jax::_src::tree_util::{self, RustTreeAuxValue, tracing_registry};

fn int(value: i64) -> BigInt {
    BigInt::from(value)
}

fn static_dim(value: i64) -> DimValue {
    DimValue::Static(int(value))
}

fn dynamic(value: CoreIrValue) -> DimValue {
    DimValue::Dynamic(value)
}

fn canonical(slice: PySliceSpec, axis: i64) -> (BigInt, BigInt, BigInt) {
    canonicalize_slice(&slice, &int(axis)).unwrap()
}

#[test]
fn canonicalize_slice_matches_the_source_formulas() {
    // s.indices-like clamping for forward slices.
    assert_eq!(
        canonical(PySliceSpec::new(None, None, None), 10),
        (int(0), int(1), int(10))
    );
    assert_eq!(
        canonical(PySliceSpec::new(Some(int(2)), Some(int(5)), None), 10),
        (int(2), int(1), int(3))
    );
    assert_eq!(
        canonical(PySliceSpec::new(Some(int(-3)), None, None), 10),
        (int(7), int(1), int(3))
    );
    assert_eq!(
        canonical(PySliceSpec::new(None, None, Some(int(-1))), 10),
        (int(9), int(-1), int(10))
    );
    assert_eq!(
        canonical(
            PySliceSpec::new(Some(int(5)), Some(int(1)), Some(int(-2))),
            10
        ),
        (int(5), int(-2), int(2))
    );
    // Out-of-range bounds clamp to the axis size and can produce an empty slice.
    assert_eq!(
        canonical(PySliceSpec::new(Some(int(20)), Some(int(30)), None), 10),
        (int(10), int(1), int(0))
    );
    assert_eq!(
        canonical(PySliceSpec::new(Some(int(-20)), Some(int(5)), None), 10),
        (int(0), int(1), int(5))
    );
    assert_eq!(
        canonical(PySliceSpec::new(Some(int(1)), Some(int(-1)), None), 10),
        (int(1), int(1), int(8))
    );
}

#[test]
fn canonicalize_slice_rejects_a_zero_step() {
    let error =
        canonicalize_slice(&PySliceSpec::new(None, None, Some(int(0))), &int(4)).unwrap_err();
    assert_eq!(error.source_class(), Some(SourceErrorClass::ValueError));
    assert_eq!(error.to_string(), "slice step cannot be zero");
}

#[test]
fn slice_validates_stride_and_reports_dynamic_fields() {
    let static_slice = Slice::new(static_dim(1), static_dim(3), int(1)).unwrap();
    assert!(!static_slice.is_dynamic_start());
    assert!(!static_slice.is_dynamic_size());

    let dynamic_slice = Slice::new(
        dynamic(Arc::new(7_i64) as CoreIrValue),
        static_dim(2),
        int(1),
    )
    .unwrap();
    assert!(dynamic_slice.is_dynamic_start());
    assert!(!dynamic_slice.is_dynamic_size());

    let error = Slice::new(static_dim(0), static_dim(1), int(-1)).unwrap_err();
    assert_eq!(error.class(), SourceErrorClass::ValueError);
    assert_eq!(error.message(), "`stride` must be >= 0.");
}

#[test]
fn from_slice_uses_canonical_start_step_and_size() {
    let slice = Slice::from_slice(
        &PySliceSpec::new(Some(int(2)), Some(int(5)), Some(int(2))),
        &int(10),
    )
    .unwrap();
    let SliceAux {
        start,
        size,
        stride,
    } = match (&slice.start, &slice.size) {
        (DimValue::Static(start), DimValue::Static(size)) => SliceAux {
            start: Some(start.clone()),
            size: Some(size.clone()),
            stride: slice.stride.clone(),
        },
        _ => panic!("expected static slice"),
    };
    assert_eq!(start, Some(int(2)));
    assert_eq!(size, Some(int(2)));
    assert_eq!(stride, int(2));

    let error =
        Slice::from_slice(&PySliceSpec::new(None, None, Some(int(-1))), &int(10)).unwrap_err();
    assert_eq!(error.class(), SourceErrorClass::ValueError);
    assert_eq!(error.message(), "slice must have a step >= 1 (found: -1)");
}

#[test]
fn dslice_mirrors_the_builtin_slice_forms() {
    match dslice(None, None, None).unwrap() {
        DsliceResult::Range(range) => {
            assert_eq!(range, PySliceSpec::new(None, None, None));
        }
        _ => panic!("dslice(None) must produce a slice"),
    }

    match dslice(None, Some(static_dim(3)), Some(2)).unwrap() {
        DsliceResult::Slice(slice) => {
            assert!(matches!(&slice.start, DimValue::Static(value) if *value == int(0)));
            assert!(matches!(&slice.size, DimValue::Static(value) if *value == int(3)));
            assert_eq!(slice.stride, int(2));
        }
        _ => panic!("expected a Slice"),
    }

    // `dslice(j)` means `:j` and `dslice(i, j)` means `i:i+j`.
    match dslice(Some(static_dim(4)), None, None).unwrap() {
        DsliceResult::Slice(slice) => {
            assert!(matches!(&slice.start, DimValue::Static(value) if *value == int(0)));
            assert!(matches!(&slice.size, DimValue::Static(value) if *value == int(4)));
        }
        _ => panic!("expected a Slice"),
    }
    match dslice(Some(static_dim(4)), Some(static_dim(2)), None).unwrap() {
        DsliceResult::Slice(slice) => {
            assert!(matches!(&slice.start, DimValue::Static(value) if *value == int(4)));
            assert!(matches!(&slice.size, DimValue::Static(value) if *value == int(2)));
            assert_eq!(slice.stride, int(1));
        }
        _ => panic!("expected a Slice"),
    }
}

#[test]
fn ds_alias_preserves_range_and_zero_stride_contracts() {
    match ds(None, None, Some(-1)).unwrap() {
        DsliceResult::Range(range) => {
            assert_eq!(range, PySliceSpec::new(None, None, Some(int(-1))));
        }
        _ => panic!("ds(None, None, stride) must produce a builtin slice"),
    }

    match ds(None, Some(static_dim(2)), Some(0)).unwrap() {
        DsliceResult::Slice(slice) => {
            assert_eq!(slice.stride, int(0));
            assert!(matches!(&slice.start, DimValue::Static(value) if *value == int(0)));
            assert!(matches!(&slice.size, DimValue::Static(value) if *value == int(2)));
        }
        _ => panic!("ds(None, size, stride) must produce a dynamic slice"),
    }
}

#[test]
fn slice_is_a_rusttree_with_dynamic_leaves_and_static_aux() {
    ensure_slice_rusttree();
    let dynamic_start: CoreIrValue = Arc::new(5_i64);
    let dynamic_size: CoreIrValue = Arc::new(6_i64);
    let slice = Slice::new(
        dynamic(dynamic_start.clone()),
        dynamic(dynamic_size.clone()),
        int(2),
    )
    .unwrap();
    let value: CoreIrValue = Arc::new(slice);
    let (leaves, treedef) = tracing_registry().flatten(&value, None).unwrap();
    assert_eq!(leaves.len(), 2);
    assert!(Arc::ptr_eq(&leaves[0], &dynamic_start));
    assert!(Arc::ptr_eq(&leaves[1], &dynamic_size));

    let rebuilt = treedef.unflatten(leaves).unwrap();
    let rebuilt = (&*rebuilt as &dyn Any).downcast_ref::<Slice>().unwrap();
    assert!(rebuilt.is_dynamic_start());
    assert!(rebuilt.is_dynamic_size());
    assert_eq!(rebuilt.stride, int(2));

    // Static fields contribute `None` placeholders, i.e. no leaves.
    let static_slice = Slice::new(static_dim(1), static_dim(3), int(1)).unwrap();
    let value: CoreIrValue = Arc::new(static_slice);
    let (leaves, treedef) = tracing_registry().flatten(&value, None).unwrap();
    assert!(leaves.is_empty());
    let rebuilt = treedef.unflatten(Vec::new()).unwrap();
    let rebuilt = (&*rebuilt as &dyn Any).downcast_ref::<Slice>().unwrap();
    assert!(matches!(&rebuilt.start, DimValue::Static(value) if *value == int(1)));
    assert!(matches!(&rebuilt.size, DimValue::Static(value) if *value == int(3)));

    // Mixed static/dynamic fields keep one leaf for the dynamic field only.
    let mixed = Slice::new(
        dynamic(Arc::new(9_i64) as CoreIrValue),
        static_dim(4),
        int(1),
    )
    .unwrap();
    let (leaves, _) = tree_util::tree_flatten(&(Arc::new(mixed) as CoreIrValue), None).unwrap();
    assert_eq!(leaves.len(), 1);
    assert_eq!(*leaves[0].downcast_ref::<i64>().unwrap(), 9);
    let aux: RustTreeAuxValue = RustTreeAuxValue::new(SliceAux {
        start: None,
        size: Some(int(4)),
        stride: int(1),
    });
    assert!(aux.downcast_ref::<SliceAux>().is_some());
}
