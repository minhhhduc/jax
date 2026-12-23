//! Source-verified tests for `mosaic/interpret/{vector_clock, utils}.py`.

use jax::_src::pallas::mosaic::interpret::utils::{
    clip_range_to_shape, get_indices, get_next_indices, is_range_out_of_bounds_for_shape, Access,
    Counter, RangeEntry, TpuLoggingInfo,
};
use jax::_src::core::{CoreIrError, SourceErrorClass};
use jax::_src::pallas::mosaic::interpret::vector_clock::NpVectorClock;

#[test]
fn vector_clock_partial_order_and_bounds() {
    let mut a = NpVectorClock::new(3);
    let mut b = NpVectorClock::new(3);
    assert!(!a.lt(&b));
    assert!(!a.ordered(&b));

    a.inc(0).unwrap();
    assert!(b.lt(&a));
    assert!(a.ordered(&b));

    b.inc(1).unwrap();
    assert!(!a.ordered(&b)); // concurrent

    a.update(&b);
    assert_eq!(a.clock, vec![1, 1, 0]);
    assert!(a.inc(3).is_err());
}

#[test]
fn interpret_utils_counter_access_and_grid_indices() {
    let c = Counter::new(10);
    assert_eq!(c.get_next(), 10);
    assert_eq!(c.get_next(), 11);

    let info = TpuLoggingInfo {
        device_id: 1,
        local_core_id: 2,
    };
    assert_eq!(info.get_location_str(), "Device 1, core 2");
    assert_eq!(info.format("hi", None), "Device 1, core 2:  hi");

    let access = Access {
        range: vec![
            RangeEntry::Slice {
                start: 0,
                stop: 4,
                step: Some(2),
            },
            RangeEntry::Index(1),
            RangeEntry::Slice {
                start: 1,
                stop: 7,
                step: None,
            },
        ],
        permutation: Some(vec![1, 0]),
    };
    assert_eq!(access.inverse_permutation(), Some(vec![1, 0]));
    assert_eq!(access.shape(), vec![6, 2]);

    assert!(!is_range_out_of_bounds_for_shape(&access.range, &[4, 2, 7]));
    assert!(is_range_out_of_bounds_for_shape(&access.range, &[4, 2, 5]));
    let clipped = clip_range_to_shape(&access.range, &[4, 2, 5]).unwrap();
    assert_eq!(
        clipped[2],
        RangeEntry::Slice {
            start: 1,
            stop: 5,
            step: None
        }
    );

    assert_eq!(get_indices(&[2, 3, 4], 14).unwrap(), vec![1, 0, 2]);
    assert_eq!(get_next_indices(&[2, 3, 4], &[0, 2, 3]), vec![1, 0, 0]);

    let error = get_indices(&[2, 0, 4], 0).unwrap_err();
    assert!(matches!(
        error,
        CoreIrError::Source(source) if source.class() == SourceErrorClass::ZeroDivisionError
    ));
}
