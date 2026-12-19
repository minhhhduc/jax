//! Port of `jax/scipy/spatial/transform.py` backed by `nalgebra::UnitQuaternion`.

use nalgebra::{Quaternion, UnitQuaternion, Vector3};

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

    pub fn from_quat(q: [f64; 4]) -> Result<Self, &'static str> {
        let raw = Quaternion::new(q[3], q[0], q[1], q[2]);
        if raw.norm() == 0.0 {
            return Err("zero-norm quaternion");
        }
        Ok(Self::from_nalgebra(UnitQuaternion::new_normalize(raw)))
    }

    /// Applies the rotation to a 3-D vector `v` via `nalgebra::UnitQuaternion`.
    pub fn apply(&self, v: [f64; 3]) -> [f64; 3] {
        let out = self.to_nalgebra() * Vector3::new(v[0], v[1], v[2]);
        [out.x, out.y, out.z]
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
}
