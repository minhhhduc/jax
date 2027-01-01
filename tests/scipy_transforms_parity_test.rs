//! JAX 0.12.1 SciPy signal, interpolation, FFT and spatial contracts.
#[path = "common/numeric.rs"]
mod numeric;
use jax::scipy::{fft, ndimage::map_coordinates_nd, signal};
use numeric::{operand, run_result};

macro_rules! cases {
    ($run:ident; $($name:ident => $($key:literal),+;)+) => {
        $(#[test] fn $name() { $($run($key);)+ })+
    };
}

fn convolution(name: &str) {
    run_result(name, |x, s| {
        let y = operand(s, "y");
        let mode = s["mode"].as_str().unwrap();
        if name == "correlate_swap" {
            signal::correlate(x, &y, mode)
        } else {
            signal::convolve(x, &y, mode)
        }
    });
}
cases! { convolution;
    same_keeps_first_input_length_after_swap => "convolve_swap";
    correlation_reverses_second_input_before_cropping => "correlate_swap";
    direct_modes => "direct_valid","direct_same","direct_full";
    matrix_convolution => "matrix_conv";
    valid_requires_comparable_shapes => "conv_incomparable";
    rank_mismatch => "conv_rank";
    empty_signal_shapes => "conv_empty";
    mode_checked_before_empty_signal => "conv_bad_mode";
}

fn sample(name: &str) {
    run_result(name, |x, s| {
        let coords: Vec<_> = s["coordinates"]
            .as_array()
            .unwrap()
            .iter()
            .map(|k| operand(s, k.as_str().unwrap()))
            .collect();
        map_coordinates_nd(
            x,
            &coords,
            s["order"].as_i64().unwrap() as i32,
            s["mode"].as_str().unwrap(),
            s["cval"].as_f64().unwrap(),
        )
    });
}
cases! { sample;
    sample_count_precedes_mode_and_order => "sample_count";
    sample_order_diagnostic => "sample_order";
    sample_broadcasts_indices_and_weights => "sample_broadcast";
    constant_cast_before_integer_interpolation => "sample_cast";
    sample_rounds_ties_away_from_zero => "sample_ties";
    sampling_outside_both_edges => "edge_nearest","edge_constant","edge_wrap","edge_mirror","edge_reflect";
}

fn transform(name: &str) {
    run_result(name, |x, s| {
        let kind = s["type"].as_i64().unwrap() as i32;
        let norm = s["norm"].as_str();
        let axis = || s["axis"].as_i64().unwrap() as isize;
        let shape: Option<Vec<usize>> = serde_json::from_value(s["s"].clone()).unwrap();
        match name {
            "dct_type_first" | "dct_norm" => fft::dct(x, kind, None, axis(), norm),
            "idct_norm" => fft::idct(x, kind, None, axis(), norm),
            "dct_rank" | "dctn_norm" => fft::dctn(x, kind, shape.as_deref(), None, norm),
            "idctn_norm" => fft::idctn(x, kind, None, None, norm),
            _ => unreachable!(),
        }
    });
}
cases! { transform;
    dct_type_before_norm => "dct_type_first";
    dct_shape_rank => "dct_rank";
    dct_norm_repr => "dct_norm";
    idct_norm_repr => "idct_norm";
    dctn_norm_repr => "dctn_norm";
    idctn_norm_repr => "idctn_norm";
}

mod spatial {
    use super::numeric::{case, cases, check, input};
    use jax::scipy::spatial::transform::Rotation;
    use serde_json::Value;

    fn group(prefix: &str, error: bool) -> impl Iterator<Item = &'static Value> + '_ {
        let mut rows = cases()
            .iter()
            .filter(move |(k, s)| k.starts_with(prefix) && s.get("error").is_some() == error)
            .map(|(_, s)| s)
            .peekable();
        assert!(rows.peek().is_some(), "{prefix}");
        rows
    }

    fn vector(s: &Value) -> Vec<f64> {
        input(s, "x").iter().copied().collect()
    }

    #[test]
    fn zero_quaternion_normalizes_to_nan() {
        let s = case("zero_quat");
        let q = Rotation::from_quat(vector(s).try_into().unwrap())
            .unwrap()
            .quat;
        check(s, &q, &[q.len()]);
    }

    #[test]
    fn euler_errors() {
        for s in group("euler_", true) {
            let seq = s["seq"].as_str().unwrap();
            assert_eq!(
                Rotation::identity().as_euler(seq, false).unwrap_err(),
                s["error"]["message"]
            );
        }
    }

    #[test]
    fn euler_all_axis_orders() {
        for s in group("euler_", false) {
            let seq = s["seq"].as_str().unwrap();
            let degrees = s["degrees"].as_bool().unwrap();
            let r = Rotation::from_euler(seq, &vector(s), degrees).unwrap();
            let actual = r.as_euler(seq, degrees).unwrap();
            check(s, &actual, &[actual.len()]);
        }
    }

    #[test]
    fn gimbal_lock_sets_third_angle_to_zero() {
        for s in group("lock_", false) {
            let seq = s["seq"].as_str().unwrap();
            let r = Rotation::from_euler(seq, &vector(s), true).unwrap();
            let angles = r.as_euler(seq, true).unwrap();
            let restored = Rotation::from_euler(seq, &angles, true).unwrap();
            let mut actual = angles.to_vec();
            actual.push(r.inv().mul(&restored).magnitude());
            check(s, &actual, &[actual.len()]);
        }
    }

    #[test]
    fn opposite_quaternions() {
        for s in group("opposite_", false) {
            let r = Rotation::from_rotvec(vector(s).try_into().unwrap(), false);
            let neg = Rotation::from_quat(r.quat.map(|x| -x)).unwrap();
            let actual = [neg.as_rotvec(), neg.as_mrp()].concat();
            check(s, &actual, &[actual.len()]);
        }
    }
}
