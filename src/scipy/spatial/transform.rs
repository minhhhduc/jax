//! Port of `jax/scipy/spatial/transform.py` (unit quaternion rotation helper).

/// Unit quaternion stored in `[x, y, z, w]` convention matching SciPy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rotation {
    pub quat: [f64; 4],
}

impl Rotation {
    pub fn identity() -> Self {
        Self {
            quat: [0.0, 0.0, 0.0, 1.0],
        }
    }

    pub fn from_quat(q: [f64; 4]) -> Result<Self, &'static str> {
        let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
        if norm == 0.0 {
            return Err("zero-norm quaternion");
        }
        Ok(Self {
            quat: [q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm],
        })
    }

    /// Applies the rotation to a 3-D vector `v`.
    pub fn apply(&self, v: [f64; 3]) -> [f64; 3] {
        let [qx, qy, qz, qw] = self.quat;
        let tx = 2.0 * (qy * v[2] - qz * v[1]);
        let ty = 2.0 * (qz * v[0] - qx * v[2]);
        let tz = 2.0 * (qx * v[1] - qy * v[0]);
        [
            v[0] + qw * tx + (qy * tz - qz * ty),
            v[1] + qw * ty + (qz * tx - qx * tz),
            v[2] + qw * tz + (qx * ty - qy * tx),
        ]
    }

    /// Returns the inverse rotation (conjugate of a unit quaternion).
    pub fn inv(&self) -> Self {
        let [x, y, z, w] = self.quat;
        Self {
            quat: [-x, -y, -z, w],
        }
    }

    /// Composes two rotations (`self * other`, applying `other` first).
    pub fn mul(&self, other: &Self) -> Self {
        let [ax, ay, az, aw] = self.quat;
        let [bx, by, bz, bw] = other.quat;
        Self {
            quat: [
                aw * bx + ax * bw + ay * bz - az * by,
                aw * by - ax * bz + ay * bw + az * bx,
                aw * bz + ax * by - ay * bx + az * bw,
                aw * bw - ax * bx - ay * by - az * bz,
            ],
        }
    }

    /// Builds a rotation of `angle_rad` radians around the Z axis.
    pub fn from_euler_z(angle_rad: f64) -> Self {
        let half = 0.5 * angle_rad;
        Self {
            quat: [0.0, 0.0, half.sin(), half.cos()],
        }
    }
}
