//! Source-verified tests for `mosaic/interpret/{params, race_detection_state}.py`.

use jax::_src::pallas::mosaic::interpret::params::{
    InterpretParams, LoggingMode, OnRace, SharedInterpretParams,
};
use jax::_src::pallas::mosaic::interpret::race_detection_state::{
    ranges_overlap, RaceDetectionState,
};
use jax::_src::pallas::mosaic::interpret::utils::RangeEntry;
use jax::_src::pallas::mosaic::interpret::vector_clock::NpVectorClock;

#[test]
fn interpret_params_validation_and_vector_clock_size() {
    let params = SharedInterpretParams::default();
    assert!(params.validate().is_ok());
    assert_eq!(params.get_vector_clock_size(4).unwrap(), 8);

    let bad = SharedInterpretParams {
        vector_clock_size: Some(2),
        num_cores_or_threads: 2,
        ..SharedInterpretParams::default()
    };
    assert!(bad.get_vector_clock_size(1).is_err());

    let mode = LoggingMode::BARRIER.union(LoggingMode::SEMAPHORE);
    assert!(mode.contains(LoggingMode::BARRIER));
    assert!(!mode.contains(LoggingMode::SHARED_MEMORY));

    let ip = InterpretParams::default();
    assert_eq!(ip.num_cores_per_device(), 1);
}

#[test]
fn interpret_params_reject_vector_clock_size_overflow() {
    let bad_total = SharedInterpretParams {
        num_cores_or_threads: 2,
        ..SharedInterpretParams::default()
    };
    assert!(bad_total.get_vector_clock_size(usize::MAX).is_err());

    let error = SharedInterpretParams::default()
        .get_vector_clock_size(usize::MAX)
        .unwrap_err();
    assert!(matches!(
        error,
        jax::_src::core::CoreIrError::Source(ref error)
            if error.message().contains("default vector clock size")
    ));
}

#[test]
fn race_detector_detects_concurrent_overlapping_write_read() {
    let r1 = [RangeEntry::Slice { start: 0, stop: 4, step: None }];
    let r2 = [RangeEntry::Slice { start: 2, stop: 6, step: None }];
    let r3 = [RangeEntry::Slice { start: 4, stop: 8, step: None }];
    assert!(ranges_overlap(&r1, &r2));
    assert!(!ranges_overlap(&r1, &r3));
    assert!(!ranges_overlap(
        &[RangeEntry::Slice { start: 0, stop: 4, step: None }],
        &[
            RangeEntry::Slice { start: 0, stop: 4, step: None },
            RangeEntry::Slice { start: 2, stop: 2, step: None },
        ],
    ));

    let state = RaceDetectionState::new(OnRace::Raise);
    let mut c0 = NpVectorClock::new(2);
    c0.inc(0).unwrap();
    let mut c1 = NpVectorClock::new(2);
    c1.inc(1).unwrap();

    // Concurrent overlapping write & read -> RACE!
    state.check_write("t0", &c0, "buf", &r1, None).unwrap();
    assert!(state.check_read("t1", &c1, "buf", &r2, None).is_err());
    assert!(state.races_found());

    // Disjoint range -> OK!
    let clean = RaceDetectionState::new(OnRace::Raise);
    clean.check_write("t0", &c0, "buf", &r1, None).unwrap();
    assert!(clean.check_read("t1", &c1, "buf", &r3, None).is_ok());
    assert!(!clean.races_found());
}
