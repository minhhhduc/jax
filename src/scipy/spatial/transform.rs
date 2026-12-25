//! Port of `jax/scipy/spatial/transform.py` backed by `nalgebra::UnitQuaternion`.

use nalgebra::{
    linalg::SymmetricEigen, Matrix3, Matrix4, Quaternion, UnitQuaternion, Vector3, Vector4,
};

/// Unit quaternion stored in `[x, y, z, w]` convention matching SciPy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rotation {
    pub quat: [f64; 4],
}

impl Rotation {
    fn to_nalgebra(&self) -> UnitQuaternion<f64> {
        UnitQuaternion::new_normalize(Quaternion::new(
            self.quat[3],
            self.quat[0],
            self.quat[1],
            self.quat[2],
        ))
    }

    fn from_nalgebra(uq: UnitQuaternion<f64>) -> Self {
        let q = uq.quaternion();
        Self {
            quat: [q.i, q.j, q.k, q.w],
        }
    }

    pub fn identity() -> Self {
        Self::from_nalgebra(UnitQuaternion::identity())
    }

    pub fn from_quat(q: [f64; 4]) -> Result<Self, String> {
        let raw = Quaternion::new(q[3], q[0], q[1], q[2]);
        if raw.norm() == 0.0 {
            return Ok(Self {
                quat: [f64::NAN; 4],
            });
        }
        Ok(Self::from_nalgebra(UnitQuaternion::new_normalize(raw)))
    }

    /// Initialize a single rotation from an intrinsic/extrinsic Euler sequence.
    pub fn from_euler(seq: &str, angles: &[f64], degrees: bool) -> Result<Self, String> {
        let axes: Vec<char> = seq.chars().collect();
        if axes.is_empty() || axes.len() > 3 {
            return Err(format!(
                "Expected axis specification to be a non-empty string of upto 3 characters, got {seq}"
            ));
        }
        let intrinsic = axes.iter().all(|axis| matches!(axis, 'X' | 'Y' | 'Z'));
        let extrinsic = axes.iter().all(|axis| matches!(axis, 'x' | 'y' | 'z'));
        if !intrinsic && !extrinsic {
            return Err(format!(
                "Expected axes from `seq` to be from ['x', 'y', 'z'] or ['X', 'Y', 'Z'], got {seq}"
            ));
        }
        if axes.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(format!(
                "Expected consecutive axes to be different, got {seq}"
            ));
        }
        if angles.len() != axes.len() {
            return Err(format!(
                "Expected {} angles for sequence {seq}, got {}",
                axes.len(),
                angles.len()
            ));
        }
        let mut result = Self::identity();
        for (axis, angle) in axes.iter().zip(angles) {
            let angle = if degrees { angle.to_radians() } else { *angle };
            let basis = match axis.to_ascii_lowercase() {
                'x' => Vector3::x(),
                'y' => Vector3::y(),
                'z' => Vector3::z(),
                _ => unreachable!("validated Euler axis"),
            };
            let elementary = Self::from_nalgebra(UnitQuaternion::from_scaled_axis(basis * angle));
            result = if intrinsic {
                result.mul(&elementary)
            } else {
                elementary.mul(&result)
            };
        }
        Ok(result)
    }

    /// Initialize from a 3x3 rotation matrix.
    pub fn from_matrix(matrix: [[f64; 3]; 3]) -> Self {
        let matrix = Matrix3::from_row_slice(&[
            matrix[0][0], matrix[0][1], matrix[0][2], matrix[1][0], matrix[1][1], matrix[1][2],
            matrix[2][0], matrix[2][1], matrix[2][2],
        ]);
        Self::from_nalgebra(UnitQuaternion::from_matrix(&matrix))
    }

    /// Initialize from Modified Rodrigues Parameters.
    pub fn from_mrp(mrp: [f64; 3]) -> Self {
        let squared = mrp[0] * mrp[0] + mrp[1] * mrp[1] + mrp[2] * mrp[2] + 1.0;
        Self::from_quat([
            2.0 * mrp[0] / squared,
            2.0 * mrp[1] / squared,
            2.0 * mrp[2] / squared,
            (2.0 - squared) / squared,
        ])
        .expect("MRP conversion produces a non-zero quaternion")
    }

    /// Initialize from a rotation vector, in radians unless `degrees` is true.
    pub fn from_rotvec(rotvec: [f64; 3], degrees: bool) -> Self {
        let scale = if degrees { std::f64::consts::PI / 180.0 } else { 1.0 };
        Self::from_nalgebra(UnitQuaternion::from_scaled_axis(Vector3::new(
            rotvec[0] * scale,
            rotvec[1] * scale,
            rotvec[2] * scale,
        )))
    }

    /// Applies the rotation to a 3-D vector `v` via `nalgebra::UnitQuaternion`.
    pub fn apply(&self, v: [f64; 3]) -> [f64; 3] {
        let out = self.to_nalgebra() * Vector3::new(v[0], v[1], v[2]);
        [out.x, out.y, out.z]
    }

    pub fn apply_with_inverse(&self, v: [f64; 3], inverse: bool) -> [f64; 3] {
        if inverse {
            self.inv().apply(v)
        } else {
            self.apply(v)
        }
    }

    /// Returns the inverse rotation via `nalgebra::UnitQuaternion::inverse`.
    pub fn inv(&self) -> Self {
        Self::from_nalgebra(self.to_nalgebra().inverse())
    }

    /// Composes two rotations (`self * other`, applying `other` first).
    pub fn mul(&self, other: &Self) -> Self {
        Self::from_nalgebra(self.to_nalgebra() * other.to_nalgebra())
    }

    /// Builds a rotation of `angle_rad` radians around the Z axis.
    pub fn from_euler_z(angle_rad: f64) -> Self {
        Self::from_nalgebra(UnitQuaternion::from_scaled_axis(Vector3::z() * angle_rad))
    }

    pub fn as_matrix(&self) -> [[f64; 3]; 3] {
        let matrix = self.to_nalgebra().to_rotation_matrix();
        let matrix = matrix.matrix();
        [
            [matrix[(0, 0)], matrix[(0, 1)], matrix[(0, 2)]],
            [matrix[(1, 0)], matrix[(1, 1)], matrix[(1, 2)]],
            [matrix[(2, 0)], matrix[(2, 1)], matrix[(2, 2)]],
        ]
    }

    pub fn as_mrp(&self) -> [f64; 3] {
        let q = self.quat;
        let sign = if q[3] < 0.0 { -1.0 } else { 1.0 };
        let denominator = 1.0 + sign * q[3];
        [
            sign * q[0] / denominator,
            sign * q[1] / denominator,
            sign * q[2] / denominator,
        ]
    }

    pub fn as_rotvec(&self) -> [f64; 3] {
        self.as_rotvec_with_degrees(false)
    }

    pub fn as_rotvec_with_degrees(&self, degrees: bool) -> [f64; 3] {
        let mut q = self.quat;
        if q[3] < 0.0 {
            q = q.map(|value| -value);
        }
        let vector_norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt();
        let angle = 2.0 * vector_norm.atan2(q[3]);
        let angle_squared = angle * angle;
        let small_scale = 2.0 + angle_squared / 12.0 + 7.0 * angle_squared * angle_squared / 2880.0;
        let large_scale = if vector_norm == 0.0 {
            small_scale
        } else {
            angle / (angle / 2.0).sin()
        };
        let mut scale = if angle <= 1e-3 { small_scale } else { large_scale };
        if degrees {
            scale = scale.to_degrees();
        }
        [scale * q[0], scale * q[1], scale * q[2]]
    }

    pub fn as_quat(&self, canonical: bool, scalar_first: bool) -> [f64; 4] {
        let mut quat = self.quat;
        if canonical {
            let negative = quat[3] < 0.0
                || (quat[3] == 0.0
                    && (quat[0] < 0.0
                        || (quat[0] == 0.0
                            && (quat[1] < 0.0 || (quat[1] == 0.0 && quat[2] < 0.0)))));
            if negative {
                quat = quat.map(|value| -value);
            }
        }
        if scalar_first {
            [quat[3], quat[0], quat[1], quat[2]]
        } else {
            quat
        }
    }

    pub fn as_euler(&self, seq: &str, degrees: bool) -> Result<[f64; 3], String> {
        let axes: Vec<char> = seq.chars().collect();
        if axes.len() != 3 {
            return Err(format!("Expected 3 axes, got {seq}."));
        }
        let intrinsic = axes.iter().all(|axis| matches!(axis, 'X' | 'Y' | 'Z'));
        let extrinsic = axes.iter().all(|axis| matches!(axis, 'x' | 'y' | 'z'));
        if !intrinsic && !extrinsic {
            return Err(format!(
                "Expected axes from `seq` to be from ['x', 'y', 'z'] or ['X', 'Y', 'Z'], got {seq}"
            ));
        }
        if axes.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(format!(
                "Expected consecutive axes to be different, got {seq}"
            ));
        }
        let mut axis = axes
            .iter()
            .map(|value| match value.to_ascii_lowercase() {
                'x' => Ok(0_i32),
                'y' => Ok(1_i32),
                'z' => Ok(2_i32),
                other => Err(format!("Expected axis to be from ['x', 'y', 'z'], got {other}")),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let angle_first = if extrinsic { 0 } else { 2 };
        let angle_third = if extrinsic { 2 } else { 0 };
        if !extrinsic {
            axis.reverse();
        }
        let i = axis[0];
        let j = axis[1];
        let symmetric = i == axis[2];
        let k = if symmetric { 3 - i - j } else { axis[2] };
        let sign = ((i - j) * (j - k) * (k - i) / 2) as f64;
        let q = self.quat;
        let a = if symmetric { q[3] } else { q[3] - q[j as usize] };
        let b = if symmetric {
            q[i as usize]
        } else {
            q[i as usize] + q[k as usize] * sign
        };
        let c = if symmetric {
            q[j as usize]
        } else {
            q[j as usize] + q[3]
        };
        let d = if symmetric {
            q[k as usize] * sign
        } else {
            q[k as usize] * sign - q[i as usize]
        };
        let mut angles = [0.0; 3];
        angles[1] = 2.0 * c.hypot(d).atan2(a.hypot(b));
        let case = if (angles[1] - std::f64::consts::PI).abs() <= 1e-7 {
            2
        } else if angles[1].abs() <= 1e-7 {
            1
        } else {
            0
        };
        let half_sum = b.atan2(a);
        let half_diff = d.atan2(c);
        angles[0] = if case == 1 {
            2.0 * half_sum
        } else {
            2.0 * half_diff * if extrinsic { -1.0 } else { 1.0 }
        };
        if case == 0 {
            angles[angle_first] = half_sum - half_diff;
            angles[angle_third] = half_sum + half_diff;
        }
        if !symmetric {
            angles[angle_third] *= sign;
        }
        if !symmetric {
            angles[1] -= std::f64::consts::FRAC_PI_2;
        }
        for angle in &mut angles {
            *angle = (*angle + std::f64::consts::PI).rem_euclid(2.0 * std::f64::consts::PI)
                - std::f64::consts::PI;
            if degrees {
                *angle = angle.to_degrees();
            }
        }
        Ok(angles)
    }

    pub fn magnitude(&self) -> f64 {
        2.0 * (self.quat[0] * self.quat[0] + self.quat[1] * self.quat[1] + self.quat[2] * self.quat[2])
            .sqrt()
            .atan2(self.quat[3].abs())
    }

    pub fn concatenate(rotations: &[Self]) -> RotationBatch {
        RotationBatch {
            rotations: rotations.to_vec(),
        }
    }
}

/// Rust representation of a source `Rotation` batch.
#[derive(Debug, Clone, PartialEq)]
pub struct RotationBatch {
    pub rotations: Vec<Rotation>,
}

impl RotationBatch {
    pub fn len(&self) -> usize {
        self.rotations.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rotations.is_empty()
    }

    pub fn get(&self, index: usize) -> Option<Rotation> {
        self.rotations.get(index).copied()
    }

    pub fn mean(&self, weights: Option<&[f64]>) -> Result<Rotation, String> {
        let weights = weights.map_or_else(
            || vec![1.0; self.len()],
            |weights| weights.to_vec(),
        );
        if weights.len() != self.len() {
            return Err(format!(
                "Expected `weights` to have number of values equal to number of rotations, got {} values and {} rotations.",
                weights.len(),
                self.len()
            ));
        }
        if self.is_empty() {
            return Err("Expected at least one rotation".to_string());
        }
        let mut k = Matrix4::zeros();
        for (rotation, weight) in self.rotations.iter().zip(weights) {
            let q = Vector4::from_column_slice(&rotation.quat);
            k += weight * (q * q.transpose());
        }
        let eigen = SymmetricEigen::new(k);
        let index = eigen
            .eigenvalues
            .iter()
            .enumerate()
            .max_by(|(_, left), (_, right)| left.total_cmp(right))
            .map(|(index, _)| index)
            .unwrap_or(0);
        let q = eigen.eigenvectors.column(index);
        Rotation::from_quat([q[0], q[1], q[2], q[3]])
    }
}

/// Spherical linear interpolation of a `RotationBatch`.
#[derive(Debug, Clone)]
pub struct Slerp {
    pub times: Vec<f64>,
    pub timedelta: Vec<f64>,
    pub rotations: RotationBatch,
    pub rotvecs: Vec<[f64; 3]>,
}

impl Slerp {
    pub fn init(times: &[f64], rotations: &RotationBatch) -> Result<Self, String> {
        if rotations.len() < 2 {
            return Err("`rotations` must be a sequence of at least 2 rotations.".to_string());
        }
        if times.len() != rotations.len() {
            return Err(format!(
                "Expected number of rotations to be equal to number of timestamps given, got {} rotations and {} timestamps.",
                rotations.len(),
                times.len()
            ));
        }
        let timedelta: Vec<f64> = times.windows(2).map(|pair| pair[1] - pair[0]).collect();
        let mut rotvecs = Vec::with_capacity(rotations.len() - 1);
        for pair in rotations.rotations.windows(2) {
            rotvecs.push(pair[0].inv().mul(&pair[1]).as_rotvec());
        }
        Ok(Self {
            times: times.to_vec(),
            timedelta,
            rotations: RotationBatch {
                rotations: rotations.rotations[..rotations.len() - 1].to_vec(),
            },
            rotvecs,
        })
    }

    pub fn interpolate(&self, times: &[f64]) -> Result<RotationBatch, String> {
        if times.is_empty() {
            return Ok(RotationBatch { rotations: Vec::new() });
        }
        let last_interval = self.timedelta.len() - 1;
        let mut result = Vec::with_capacity(times.len());
        for &time in times {
            let position = self.times.partition_point(|value| *value <= time);
            let index = position.saturating_sub(1).min(last_interval);
            let alpha = (time - self.times[index]) / self.timedelta[index];
            let scaled = self.rotvecs[index].map(|value| value * alpha);
            result.push(self.rotations.rotations[index].mul(&Rotation::from_rotvec(scaled, false)));
        }
        Ok(RotationBatch { rotations: result })
    }
}
