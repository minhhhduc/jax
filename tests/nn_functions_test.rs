use std::any::Any;
use std::sync::Arc;

use jax::_src::core::CoreIrValue;
use jax::_src::ndarray_host::{NdArrayValue, NdArrayStorage};
use jax::nn;

fn arr(data: Vec<f32>) -> CoreIrValue {
    Arc::new(NdArrayValue::from_vec_f32(data)) as CoreIrValue
}

fn data(value: &CoreIrValue) -> Vec<f32> {
    let h = (&**value as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
    match h.storage() {
        NdArrayStorage::F32(v) => v.clone(),
        other => panic!("expected f32 storage, got {other:?}"),
    }
}

#[test]
fn core_nn_activations_match_expected_values() {
    let x = arr(vec![-2.0, 0.0, 2.0]);
    assert_eq!(data(&nn::relu(&x).unwrap()), vec![0.0, 0.0, 2.0]);
    assert_eq!(data(&nn::leaky_relu(&x, 0.1).unwrap()), vec![-0.2, 0.0, 2.0]);

    let sig = data(&nn::sigmoid(&x).unwrap());
    assert!((sig[1] - 0.5).abs() < 1e-6);
    assert!((sig[0] + sig[2] - 1.0).abs() < 1e-6);

    let lsig = data(&nn::log_sigmoid(&x).unwrap());
    assert!((lsig[2].exp() - sig[2]).abs() < 1e-6);

    let sp = data(&nn::softplus(&x).unwrap());
    assert!((sp[1] - std::f32::consts::LN_2).abs() < 1e-6);

    let si = data(&nn::silu(&x).unwrap());
    assert!((si[2] - 2.0 * sig[2]).abs() < 1e-6);

    let ge = data(&nn::gelu(&x, false).unwrap());
    assert!((ge[1] - 0.0).abs() < 1e-6);
    assert!(ge[2] > 1.9);

    let probs = data(&nn::softmax(&arr(vec![1.0, 2.0, 3.0])).unwrap());
    let sum: f32 = probs.iter().sum();
    assert!((sum - 1.0).abs() < 1e-6);
    assert!(probs[2] > probs[1] && probs[1] > probs[0]);

    let lprobs = data(&nn::log_softmax(&arr(vec![1.0, 2.0, 3.0])).unwrap());
    for (p, lp) in probs.iter().zip(lprobs.iter()) {
        assert!((lp.exp() - p).abs() < 1e-6);
    }

    let e = data(&nn::elu(&arr(vec![-1.0, 0.0, 1.0]), 1.0).unwrap());
    assert!((e[0] - ((-1.0f32).exp() - 1.0)).abs() < 1e-6);
    assert_eq!(e[1], 0.0);
    assert_eq!(e[2], 1.0);

    let c = data(&nn::celu(&arr(vec![0.0, 2.0]), 1.0).unwrap());
    assert_eq!(c, vec![0.0, 2.0]);
    let s = data(&nn::selu(&arr(vec![0.0, 1.0])).unwrap());
    assert_eq!(s[0], 0.0);
    assert!((s[1] - 1.050_701).abs() < 1e-5);
    let m = data(&nn::mish(&arr(vec![0.0])).unwrap());
    assert_eq!(m, vec![0.0]);
    let lse = data(&nn::logsumexp(&arr(vec![0.0, 0.0])).unwrap());
    assert!((lse[0] - std::f32::consts::LN_2).abs() < 1e-6);
    let z2x2 = Arc::new(
        NdArrayValue::from_storage(vec![2, 2], NdArrayStorage::F32(vec![0.0, 0.0, 0.0, 0.0])).unwrap(),
    ) as CoreIrValue;
    let lse_2x2 = nn::logsumexp(&z2x2).unwrap();
    let lse_2x2_h = (&*lse_2x2 as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
    assert_eq!(lse_2x2_h.shape(), &[] as &[usize]);
    assert!((data(&lse_2x2)[0] - 4.0_f32.ln()).abs() < 1e-5);
    let lme_2x2 = nn::logmeanexp(&z2x2).unwrap();
    let lme_2x2_h = (&*lme_2x2 as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
    assert_eq!(lme_2x2_h.shape(), &[] as &[usize]);
    assert!(data(&lme_2x2)[0].abs() < 1e-5);
    let scalar0 = Arc::new(NdArrayValue::from_storage(vec![], NdArrayStorage::F32(vec![2.5])).unwrap()) as CoreIrValue;
    assert_eq!(data(&nn::logsumexp(&scalar0).unwrap()), vec![2.5]);
    assert_eq!(data(&nn::logmeanexp(&scalar0).unwrap()), vec![2.5]);

    let oh = nn::one_hot(&arr(vec![0.0, 2.0, -1.0]), 3).unwrap();
    let oh_h = (&*oh as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
    assert_eq!(oh_h.shape(), &[3, 3]);
    assert_eq!(
        oh_h.storage(),
        &NdArrayStorage::F32(vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    );
}

#[test]
fn batch_extra_nn_activations() {
    use jax::_src::nn::functions as nnf;

    let x = arr(vec![-2.0, 0.0, 2.0]);
    assert_eq!(data(&nnf::identity(&x).unwrap()), vec![-2.0, 0.0, 2.0]);
    assert!((data(&nnf::squareplus(&arr(vec![0.0]), 4.0).unwrap())[0] - 1.0).abs() < 1e-6);
    assert_eq!(data(&nnf::sparse_plus(&x).unwrap()), vec![0.0, 0.25, 2.0]);
    assert!((data(&nnf::soft_sign(&x).unwrap())[2] - 2.0 / 3.0).abs() < 1e-6);
    assert_eq!(data(&nnf::sparse_sigmoid(&x).unwrap()), vec![0.0, 0.5, 1.0]);
    assert_eq!(data(&nnf::hard_tanh(&x).unwrap()), vec![-1.0, 0.0, 1.0]);
    assert_eq!(data(&nnf::relu6(&arr(vec![-1.0, 3.0, 9.0])).unwrap()), vec![0.0, 3.0, 6.0]);
    assert_eq!(data(&nnf::hard_sigmoid(&arr(vec![-4.0, 0.0, 4.0])).unwrap()), vec![0.0, 0.5, 1.0]);
    assert_eq!(data(&nnf::hard_silu(&arr(vec![-4.0, 0.0, 4.0])).unwrap()), vec![0.0, 0.0, 4.0]);
    let g = data(&nnf::glu(&arr(vec![2.0, 4.0, 0.0, 0.0])).unwrap());
    assert_eq!(g, vec![1.0, 2.0]);
    assert!((data(&nnf::logmeanexp(&arr(vec![0.0, 0.0])).unwrap())[0]).abs() < 1e-6);
    let std_v = data(&nnf::standardize(&arr(vec![1.0, 3.0]), 0.0).unwrap());
    assert!((std_v[0] + 1.0).abs() < 1e-5 && (std_v[1] - 1.0).abs() < 1e-5);
}

#[test]
fn nn_shape_and_dtype_contracts_preserve_float64_and_empty_axes() {
    use jax::_src::nn::functions as nnf;

    let input = Arc::new(NdArrayValue::from_vec_f64(vec![2.0, 4.0, 0.0, 0.0])) as CoreIrValue;
    let gated = nnf::glu(&input).unwrap();
    let gated_host = (&*gated as &dyn Any).downcast_ref::<NdArrayValue>().unwrap();
    assert_eq!(gated_host.dtype(), jax::_src::dtypes::DType::Float64);
    assert_eq!(gated_host.shape(), &[2]);

    let empty = Arc::new(
        NdArrayValue::from_storage(vec![2, 0], NdArrayStorage::F32(Vec::new())).unwrap(),
    ) as CoreIrValue;
    let standardized = nnf::standardize(&empty, 1e-5).unwrap();
    let standardized_host = (&*standardized as &dyn Any)
        .downcast_ref::<NdArrayValue>()
        .unwrap();
    assert_eq!(standardized_host.shape(), &[2, 0]);
    assert_eq!(standardized_host.storage(), &NdArrayStorage::F32(Vec::new()));
}

#[test]
fn dot_product_attention_causal_and_full() {
    use jax::_src::nn::functions::{dot_product_attention, get_causal_mask};

    assert_eq!(get_causal_mask(2, 2), vec![true, false, true, true]);
    let q = Arc::new(NdArrayValue::from_storage(vec![2, 2], NdArrayStorage::F32(vec![1.0, 0.0, 0.0, 1.0])).unwrap()) as CoreIrValue;
    let k = Arc::clone(&q);
    let v = Arc::new(NdArrayValue::from_storage(vec![2, 2], NdArrayStorage::F32(vec![10.0, 0.0, 0.0, 20.0])).unwrap()) as CoreIrValue;
    let causal = data(&dot_product_attention(&q, &k, &v, true, Some(1.0)).unwrap());
    // Row 0 sees only position 0 -> [10, 0]
    assert!((causal[0] - 10.0).abs() < 1e-5 && causal[1].abs() < 1e-5);
    // Row 1 attends more to position 1 than position 0
    assert!(causal[3] > causal[2]);
}
