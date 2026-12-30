//! Port of `jax/_src/lax/bessel.py` (modified Bessel functions over `f64` and `lax` primitives).

use crate::_src::core::{CoreIrError, CoreIrValue};
use crate::_src::dtypes::DType;
use crate::_src::lax::lax;
use crate::_src::numpy::lax_numpy::host_shape;
use crate::_src::ndarray_host::{host_error, NdArrayStorage, NdArrayValue};
use crate::_src::numpy::lax_numpy as jnp;
use std::sync::Arc;

/// Exponentially scaled modified Bessel function `I0e(x)`.
pub fn bessel_i0e(x: f64) -> f64 {
    so_special::bessel_i0e(x)
}

/// Exponentially scaled modified Bessel function `I1e(x)`.
pub fn bessel_i1e(x: f64) -> f64 {
    so_special::bessel_i1e(x)
}

/// Modified Bessel function of the first kind `I0(x)`.
pub fn bessel_i0(x: f64) -> f64 {
    let ax = x.abs();
    so_special::bessel_i0e(ax) * ax.exp()
}

/// Modified Bessel function of the first kind `I1(x)`.
pub fn bessel_i1(x: f64) -> f64 {
    let ax = x.abs();
    let v = so_special::bessel_i1e(ax) * ax.exp();
    if x < 0.0 { -v } else { v }
}

/// 4-region minimax polynomial for `bessel_i0e` over `lax` primitives
/// (`jax/_src/lax/bessel.py`; StableHLO v1.25.3 has no `chlo.bessel_i0e`).
pub(crate) fn bessel_i0e_core(x: &CoreIrValue) -> Result<CoreIrValue, CoreIrError> {
    const I0E32_C0_HI: [f32; 4] = [
        f32::from_bits(0x3f800000),
        f32::from_bits(0x3ebc2042),
        f32::from_bits(0x3e37215f),
        f32::from_bits(0x3ecc4000),
    ];
    const I0E32_0_05: [f32; 12] = [
        f32::from_bits(0xa9b00090),
        f32::from_bits(0xbf800000),
        f32::from_bits(0x3f400000),
        f32::from_bits(0xbed55555),
        f32::from_bits(0x3e3aaa96),
        f32::from_bits(0xbd866450),
        f32::from_bits(0x3ca4093d),
        f32::from_bits(0xbbaa67af),
        f32::from_bits(0x3a747bb1),
        f32::from_bits(0x397abf8c),
        f32::from_bits(0xb9cf1169),
        f32::from_bits(0x39290ba3),
    ];
    const I0E32_05_2625: [f32; 12] = [
        f32::from_bits(0x30cd11d6),
        f32::from_bits(0xbe17f4a8),
        f32::from_bits(0x3d9a6167),
        f32::from_bits(0xbd0c75ba),
        f32::from_bits(0x3c5ac5cd),
        f32::from_bits(0xbb92316f),
        f32::from_bits(0x3aa9bd40),
        f32::from_bits(0xb9ad4422),
        f32::from_bits(0x389dbc1a),
        f32::from_bits(0xb7856ca3),
        f32::from_bits(0x3650a7c0),
        f32::from_bits(0xb4cdc604),
    ];
    const I0E32_2625_8: [f32; 12] = [
        f32::from_bits(0xb20273c7),
        f32::from_bits(0xbc942711),
        f32::from_bits(0x3b35e179),
        f32::from_bits(0xb9fbbf56),
        f32::from_bits(0x38b93066),
        f32::from_bits(0xb78d1790),
        f32::from_bits(0x365d3b0b),
        f32::from_bits(0xb525a3fa),
        f32::from_bits(0x33c9f566),
        f32::from_bits(0xb296acee),
        f32::from_bits(0x31b33dfd),
        f32::from_bits(0xb04b79ca),
    ];
    const I0E32_8_INF: [f32; 12] = [
        f32::from_bits(0x378a6797),
        f32::from_bits(0x3d4c4234),
        f32::from_bits(0x3ce5bbf0),
        f32::from_bits(0x3cf3267b),
        f32::from_bits(0x3cf4e9e5),
        f32::from_bits(0x3eae16d1),
        f32::from_bits(0xbff5d88b),
        f32::from_bits(0x4108ecd4),
        f32::from_bits(0x00000000),
        f32::from_bits(0x00000000),
        f32::from_bits(0x00000000),
        f32::from_bits(0x00000000),
    ];
    const I0E64_C0_HI: [f64; 4] = [
        f64::from_bits(0x3ff0000000000000),
        f64::from_bits(0x3fd784084195afe0),
        f64::from_bits(0x3fc6e42bdf5ed0e0),
        f64::from_bits(0x3fd9884530000000),
    ];
    const I0E64_0_05: [f64; 23] = [
        f64::from_bits(0x3b0852e8f195c5ea),
        f64::from_bits(0xbff0000000000000),
        f64::from_bits(0x3fe8000000000000),
        f64::from_bits(0xbfdaaaaaaaaaaaab),
        f64::from_bits(0x3fc75555555555aa),
        f64::from_bits(0xbfb0ccccccccf1c6),
        f64::from_bits(0x3f948888889b893e),
        f64::from_bits(0xbf75ca5cac473847),
        f64::from_bits(0x3f546db86e329400),
        f64::from_bits(0xbf3126a8f93ef0f0),
        f64::from_bits(0x3f0a252c9d721898),
        f64::from_bits(0xbee433256f2f24eb),
        f64::from_bits(0x3edc406d9d8e5471),
        f64::from_bits(0xbef7f8dc4b394213),
        f64::from_bits(0x3f13f29f27bc2ea1),
        f64::from_bits(0xbf2a8690746192bb),
        f64::from_bits(0x3f3bc6b4ca18961b),
        f64::from_bits(0xbf469b153c065173),
        f64::from_bits(0x3f4bfe35429bfdd9),
        f64::from_bits(0xbf4977c76756aa5c),
        f64::from_bits(0x3f400b3ed661c0bb),
        f64::from_bits(0xbf29001d44282778),
        f64::from_bits(0x3f0224d49e804db2),
    ];
    const I0E64_05_2625: [f64; 23] = [
        f64::from_bits(0x3c20b24c8a4cb76e),
        f64::from_bits(0xbfc2fe94f46a410b),
        f64::from_bits(0x3fb34c2cdefe6d9e),
        f64::from_bits(0xbfa18eb98d35f28f),
        f64::from_bits(0x3f8b58bb61bed5ee),
        f64::from_bits(0xbf7245e14876cf8f),
        f64::from_bits(0x3f55374a876455ab),
        f64::from_bits(0xbf35b134d5176a1c),
        f64::from_bits(0x3f13c5c6cc408c5e),
        f64::from_bits(0xbef03d2ef21773d6),
        f64::from_bits(0x3ec840e39d11efd0),
        f64::from_bits(0xbea098d3d03aa8cd),
        f64::from_bits(0x3e74f488d7be07d5),
        f64::from_bits(0xbe488b9574522f37),
        f64::from_bits(0x3e1acd87490059b3),
        f64::from_bits(0xbdebc57ea4f0b0f0),
        f64::from_bits(0x3dbbe748fe18e8fb),
        f64::from_bits(0xbd71d10cb7e06f02),
        f64::from_bits(0xbd6a2f39205b7d49),
        f64::from_bits(0xbd6a0dab2947d373),
        f64::from_bits(0x3d5fcdb13b8deddd),
        f64::from_bits(0x3d41ddc11d862c1b),
        f64::from_bits(0xbd378d5ecbb86ba5),
    ];
    const I0E64_2625_8: [f64; 23] = [
        f64::from_bits(0xbc672cae0f030a24),
        f64::from_bits(0xbf9284e240be66d7),
        f64::from_bits(0x3f66bc08537f4e74),
        f64::from_bits(0xbf3f77c59bd480fa),
        f64::from_bits(0x3f172dce9c24a12a),
        f64::from_bits(0xbef1a6108bca230c),
        f64::from_bits(0x3ecb1701d8ae3b38),
        f64::from_bits(0xbea47a320abca9df),
        f64::from_bits(0x3e7ded2f88fbedec),
        f64::from_bits(0xbe54ddb704516765),
        f64::from_bits(0x3e2b8c06603d94d4),
        f64::from_bits(0xbe01256d426ff690),
        f64::from_bits(0x3dd4198902db0123),
        f64::from_bits(0xbda6319d5510756c),
        f64::from_bits(0x3d771bae6cf83a1c),
        f64::from_bits(0xbd46b82ad49d1625),
        f64::from_bits(0x3d152afb9d9e52df),
        f64::from_bits(0xbce2cd44be7c82ca),
        f64::from_bits(0x3caf5b2d17fa5922),
        f64::from_bits(0xbc77b26f9de2ecba),
        f64::from_bits(0x3c42e68cd7ae7b88),
        f64::from_bits(0xbc12bf65b1309b7f),
        f64::from_bits(0x3bd761c120832b28),
    ];
    const I0E64_8_INF: [f64; 23] = [
        f64::from_bits(0x3e2ea1b282f655fd),
        f64::from_bits(0x3fa9884533d45318),
        f64::from_bits(0x3f9cb94dd99be147),
        f64::from_bits(0x3f9debb1c05a25c9),
        f64::from_bits(0x3fa6e87979c814d4),
        f64::from_bits(0x3fb71129060b93f4),
        f64::from_bits(0x3fd59b2ad406a0cc),
        f64::from_bits(0xc028c98c0374fa5e),
        f64::from_bits(0x40903b50c1e051f2),
        f64::from_bits(0xc0ec99a047684ccb),
        f64::from_bits(0x4142c7d39ee0c2c5),
        f64::from_bits(0xc192ca31dbd7b172),
        f64::from_bits(0x41dd164749f96db4),
        f64::from_bits(0xc22190ffd30425c4),
        f64::from_bits(0x42609c03d188e400),
        f64::from_bits(0xc2988c9c78468f4f),
        f64::from_bits(0x42cc2c74f0321e39),
        f64::from_bits(0xc2f8ca74c5cfc2ac),
        f64::from_bits(0x4320611c5ac2a716),
        f64::from_bits(0xc33f69cb7ac7d98a),
        f64::from_bits(0x43549f9fca298ce8),
        f64::from_bits(0xc36093d0731a4546),
        f64::from_bits(0x43589b237d8e436a),
    ];

    let dt_in = jnp::value_dtype(x)?;
    let target = match dt_in {
        DType::Float32 | DType::Float64 | DType::Complex64 | DType::Complex128 => dt_in,
        DType::Int64 | DType::Uint64 => DType::Float64,
        _ => DType::Float32,
    };
    let x = if dt_in == target {
        Arc::clone(x)
    } else {
        jnp::astype(x, target)?
    };
    let dt = jnp::value_dtype(&x)?;
    let is_f64 = dt == DType::Float64;
    let shape = host_shape(&x)?;
    let bcast = |v: f64| -> Result<CoreIrValue, CoreIrError> {
        let storage = match dt {
            DType::Float64 => NdArrayStorage::F64(vec![v]),
            _ => NdArrayStorage::F32(vec![v as f32]),
        };
        let s = Arc::new(NdArrayValue::from_storage(vec![], storage).map_err(host_error)?)
            as CoreIrValue;
        if shape.is_empty() {
            Ok(s)
        } else {
            lax::broadcast_in_dim(&s, &shape, &[])
        }
    };

    let z = lax::abs(&x)?;
    let in_r0 = lax::le(&z, &bcast(0.5)?)?;
    let in_r1 = lax::le(&z, &bcast(2.625)?)?;
    let in_r2 = lax::le(&z, &bcast(8.0)?)?;
    let safe_z = lax::select(&in_r2, &bcast(8.0)?, &z)?;
    let u = lax::reciprocal(&safe_z)?;
    let pick = |c0: f64, c1: f64, c2: f64, c3: f64| -> Result<CoreIrValue, CoreIrError> {
        let v23 = lax::select(&in_r2, &bcast(c2)?, &bcast(c3)?)?;
        let v123 = lax::select(&in_r1, &bcast(c1)?, &v23)?;
        lax::select(&in_r0, &bcast(c0)?, &v123)
    };
    let s = lax::select(
        &in_r0,
        &z,
        &lax::select(
            &in_r1,
            &lax::sub(&z, &bcast(1.5)?)?,
            &lax::select(&in_r2, &lax::sub(&z, &bcast(5.25)?)?, &u)?,
        )?,
    )?;

    let (c0_hi, p_tail) = if is_f64 {
        let c0 = pick(I0E64_C0_HI[0], I0E64_C0_HI[1], I0E64_C0_HI[2], I0E64_C0_HI[3])?;
        let mut acc = pick(
            I0E64_0_05[22],
            I0E64_05_2625[22],
            I0E64_2625_8[22],
            I0E64_8_INF[22],
        )?;
        for i in (0..22).rev() {
            let c = pick(I0E64_0_05[i], I0E64_05_2625[i], I0E64_2625_8[i], I0E64_8_INF[i])?;
            acc = lax::add(&lax::mul(&acc, &s)?, &c)?;
        }
        (c0, acc)
    } else {
        let c0 = pick(
            I0E32_C0_HI[0] as f64,
            I0E32_C0_HI[1] as f64,
            I0E32_C0_HI[2] as f64,
            I0E32_C0_HI[3] as f64,
        )?;
        let mut acc = pick(
            I0E32_0_05[11] as f64,
            I0E32_05_2625[11] as f64,
            I0E32_2625_8[11] as f64,
            I0E32_8_INF[11] as f64,
        )?;
        for i in (0..11).rev() {
            let c = pick(
                I0E32_0_05[i] as f64,
                I0E32_05_2625[i] as f64,
                I0E32_2625_8[i] as f64,
                I0E32_8_INF[i] as f64,
            )?;
            acc = lax::add(&lax::mul(&acc, &s)?, &c)?;
        }
        (c0, acc)
    };

    // Veltkamp split of r = rsqrt(safe_z) so c0_hi * r_hi is exact without FMA.
    let r = lax::reciprocal(&lax::sqrt(&safe_z)?)?;
    let split_const = bcast(if is_f64 { 134217729.0 } else { 4097.0 })?;
    let t = lax::mul(&r, &split_const)?;
    let r_hi = lax::sub(&t, &lax::sub(&t, &r)?)?;
    let r_lo = lax::sub(&r, &r_hi)?;
    let y_r3 = lax::add(
        &lax::mul(&c0_hi, &r_hi)?,
        &lax::add(&lax::mul(&c0_hi, &r_lo)?, &lax::mul(&p_tail, &r)?)?,
    )?;
    lax::select(&in_r2, &lax::add(&c0_hi, &p_tail)?, &y_r3)
}
