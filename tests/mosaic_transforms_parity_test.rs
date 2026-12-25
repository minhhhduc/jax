//! Shape, index and stride descriptors from experimental/mosaic/gpu/launch_context.py.
use jax::_src::core::{CoreIrError, SourceErrorClass};
use jax::experimental::mosaic::gpu::{
    launch_context::{Rounding, SubBytePackingTransform, TileTransform, TransposeTransform},
    utils,
};

#[test]
fn transpose_checks_uniqueness_at_construction() {
    let t = TransposeTransform::new(vec![2, 0]).unwrap();
    assert_eq!(t.transform_shape(&[3, 5, 7]).unwrap(), [7, 3]);
    assert_eq!(t.transform_index(&[1, 2, 3]).unwrap(), [3, 1]);
    assert_eq!(t.transform_strides(&[35, 7, 1]).unwrap(), [1, 35]);
}
#[test]
fn transpose_rejects_duplicates() {
    let CoreIrError::Source(e) = TransposeTransform::new(vec![0, 0]).unwrap_err() else {
        panic!("expected a source error")
    };
    assert_eq!(e.class, SourceErrorClass::ValueError);
    assert_eq!(e.message, "All elements of `permutation` must be unique");
}
#[test]
fn transpose_batch_preserves_leading_axes() {
    let t = TransposeTransform::new(vec![1, 0])
        .unwrap()
        .batch(2)
        .unwrap();
    assert_eq!(t.permutation, [0, 1, 3, 2]);
}
macro_rules! short_input {
    ($method:ident) => {
        #[test]
        fn $method() {
            let t = TransposeTransform::new(vec![1, 0]).unwrap();
            let err = t.$method(&[1]).unwrap_err();
            assert_eq!(err.source_class(), Some(SourceErrorClass::IndexError));
        }
    };
}
short_input!(transform_shape);
short_input!(transform_strides);
short_input!(transform_index);

#[test]
fn trailing_tiles_preserve_linear_offsets() {
    let tile = TileTransform {
        tiling: vec![2, 4],
        rounding: None,
    };
    assert_eq!(tile.transform_shape(&[3, 6, 8]).unwrap(), [3, 3, 2, 2, 4]);
    let strides = tile.transform_strides(&[48, 8, 1]).unwrap();
    assert_eq!(strides, [48, 16, 4, 8, 1]);
    for i in 0..144 {
        let idx = tile.transform_index(&[i / 48, i / 8 % 6, i % 8]).unwrap();
        assert_eq!(idx, [i / 48, i / 16 % 3, i / 4 % 2, i / 8 % 2, i % 4]);
        assert_eq!(
            idx.iter().zip(&strides).map(|(x, s)| x * s).sum::<usize>(),
            i
        );
    }
}
#[test]
fn round_down_partial_tile() {
    let tile = TileTransform {
        tiling: vec![2, 4],
        rounding: Some(Rounding::Down),
    };
    assert_eq!(tile.transform_shape(&[3, 5, 7]).unwrap(), [3, 2, 1, 2, 4]);
}
#[test]
fn empty_tiling_distinguishes_utility_from_transform() {
    assert_eq!(utils::tile_shape(&[3, 5], &[]).unwrap(), [3, 5]);
    // In transform_shape, shape[-0:] is the whole shape and zip is strict.
    let t = TileTransform {
        tiling: vec![],
        rounding: None,
    };
    let err = t.transform_shape(&[3, 5]).unwrap_err();
    assert_eq!(err.source_class(), Some(SourceErrorClass::ValueError));
}
#[test]
fn all_subbyte_packing_ratios() {
    for bits in [1, 2, 4] {
        let t = SubBytePackingTransform::new(bits).unwrap();
        let p = 8 / bits;
        assert_eq!(t.transform_gmem_shape(&[2, 16]).unwrap(), [2, 16 / p]);
        assert_eq!(
            t.transform_strides(&[48, 16, 1]).unwrap(),
            [48 / p, 16 / p, 1]
        );
        for i in 0..16 {
            if i % p == 0 {
                assert_eq!(t.transform_index(&[3, i]).unwrap(), [3, i / p]);
            } else {
                assert_eq!(
                    t.transform_index(&[3, i]).unwrap_err().source_class(),
                    Some(SourceErrorClass::ValueError)
                );
            }
        }
    }
}
#[test]
fn subbyte_minor_stride_checked_first() {
    let t = SubBytePackingTransform::new(2).unwrap();
    let CoreIrError::Source(e) = t.transform_strides(&[3, 2]).unwrap_err() else {
        panic!("expected a source error")
    };
    assert_eq!(
        e.message,
        "Sub-byte async copies require the last stride to be contiguous (=1).Minor-most stride is 2."
    );
}
#[test]
fn subbyte_empty_inputs() {
    let t = SubBytePackingTransform::new(1).unwrap();
    for (out, name) in [
        (t.transform_index(&[]), "index"),
        (t.transform_shape(&[]), "shape"),
        (t.transform_strides(&[]), "strides"),
    ] {
        let CoreIrError::Source(e) = out.unwrap_err() else {
            panic!("expected a source error")
        };
        assert_eq!(
            e.message,
            format!("Empty {name} unexpected for SubBytePackingTransform.")
        );
    }
}
