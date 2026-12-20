//! Source-verified tests for `paged_attention/{quantization_utils, util}.py`.

use jax::experimental::pallas::ops::tpu::paged_attention::quantization_utils::{
    quantize_to_int8, unquantize_from_int8,
};
use jax::experimental::pallas::ops::tpu::paged_attention::util::grouped_query_attention_reference;

#[test]
fn int8_quantize_unquantize_roundtrip() {
    let x = vec![0.0_f32, 1.0, -1.0, 0.5, 2.0, -2.0, 0.0, 1.0];
    let q = quantize_to_int8(&x, &[2, 4]).unwrap();
    assert_eq!(q.scales, vec![1.0, 2.0]);
    let rt = unquantize_from_int8(&q).unwrap();
    for (a, b) in x.iter().zip(rt.iter()) {
        assert!((a - b).abs() < 0.02, "{a} vs {b}");
    }
    assert!(quantize_to_int8(&x[..7], &[2, 4]).is_err());
    let mut malformed = q;
    malformed.scales.clear();
    assert!(unquantize_from_int8(&malformed).is_err());
}

#[test]
fn grouped_query_attention_masks_beyond_seq_len() {
    // batch=1, num_q=2, num_kv=1, max_seq=3, head_dim=2, valid seq_len=1
    let q = vec![1.0_f32, 0.0, 1.0, 0.0];
    let k = vec![1.0, 0.0, 100.0, 0.0, 100.0, 0.0];
    let v = vec![3.0, 7.0, 999.0, 999.0, 999.0, 999.0];
    let out = grouped_query_attention_reference(&q, &k, &v, &[1], 1, 2, 1, 3, 2, None).unwrap();
    // Only t=0 is unmasked -> output must equal v[0] = [3.0, 7.0] for both q heads
    assert!((out[0] - 3.0).abs() < 1e-4);
    assert!((out[1] - 7.0).abs() < 1e-4);
    assert!((out[2] - 3.0).abs() < 1e-4);
    assert!((out[3] - 7.0).abs() < 1e-4);
}

#[test]
fn grouped_query_attention_rejects_invalid_shapes_without_panicking() {
    assert!(grouped_query_attention_reference(&[1.0], &[1.0], &[1.0], &[1], 1, 1, 0, 1, 1, None)
        .is_err());
    assert!(grouped_query_attention_reference(&[1.0], &[1.0], &[1.0], &[], 1, 1, 1, 1, 1, None)
        .is_err());
}
