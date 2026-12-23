//! Port of core cases from `jax/tests/key_reuse_test.py`.
use jax::experimental::key_reuse::{
    Forward, KeyReuseSignature, KeyReuseTracker, SignaturePart, Sink, Source,
};

#[test]
fn key_reuse_detects_double_consumption() {
    let mut tracker = KeyReuseTracker::new();
    assert!(tracker.consume(0).is_ok());
    assert!(tracker.consume(0).is_err());
    assert!(tracker.consume(1).is_ok());
}

#[test]
fn key_reuse_signature_partitions_flow_and_validates_sinks() {
    let signature = KeyReuseSignature::new([
        SignaturePart::from(Sink::new(1, true)),
        SignaturePart::from(Source::new(0, false)),
        SignaturePart::from(Forward::new(0, 0)),
    ]);
    assert_eq!(
        signature.sinks().map(Sink::idx).collect::<Vec<_>>(),
        vec![1]
    );
    assert_eq!(
        signature.sources().map(Source::idx).collect::<Vec<_>>(),
        vec![0]
    );
    assert_eq!(
        signature
            .forwards()
            .map(|forward| (forward.in_idx(), forward.out_idx()))
            .collect::<Vec<_>>(),
        vec![(0, 0)]
    );

    let mut tracker = KeyReuseTracker::new();
    tracker
        .check_signature(&signature, &[11, 12], "random_bits")
        .unwrap();
    assert_eq!(tracker.consumed_count(), 0);
    tracker
        .consume_signature(&signature, &[11, 12], "random_bits")
        .unwrap();
    assert!(tracker.is_consumed(12));
    assert!(!tracker.is_consumed(11));
    let error = tracker
        .consume_signature(&signature, &[11, 12], "random_bits")
        .unwrap_err();
    assert!(error.to_string().contains("argument 1 is already consumed"));
}
