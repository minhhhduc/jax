//! Port of `jax/_src/lax/double_word.py` (double-word compensated arithmetic).

/// Unevaluated sum `hi + lo` representing extended precision (`|lo| <= 0.5 ulp(hi)`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DoubleWord {
    pub hi: f64,
    pub lo: f64,
}

impl DoubleWord {
    /// Construct a [`DoubleWord`] from high and low components.
    pub const fn new(hi: f64, lo: f64) -> Self {
        Self { hi, lo }
    }

    /// Promote a single `f64` to a [`DoubleWord`].
    pub const fn from_f64(x: f64) -> Self {
        Self { hi: x, lo: 0.0 }
    }

    /// Error-free sum of two floats (Knuth's `TwoSum`).
    pub fn two_sum(a: f64, b: f64) -> Self {
        let s = a + b;
        let bb = s - a;
        let e = (a - (s - bb)) + (b - bb);
        Self { hi: s, lo: e }
    }

    /// Fast error-free sum assuming `|a| >= |b|` (`QuickTwoSum`).
    pub fn quick_two_sum(a: f64, b: f64) -> Self {
        let s = a + b;
        let e = b - (s - a);
        Self { hi: s, lo: e }
    }

    /// Error-free product of two floats using `fma`.
    pub fn two_prod(a: f64, b: f64) -> Self {
        let p = a * b;
        let e = a.mul_add(b, -p);
        Self { hi: p, lo: e }
    }

    /// Double-word addition.
    pub fn add(self, other: Self) -> Self {
        let s = Self::two_sum(self.hi, other.hi);
        let t = Self::two_sum(self.lo, other.lo);
        let c = Self::quick_two_sum(s.hi, s.lo + t.hi);
        Self::quick_two_sum(c.hi, c.lo + t.lo)
    }

    /// Double-word subtraction.
    pub fn sub(self, other: Self) -> Self {
        self.add(Self {
            hi: -other.hi,
            lo: -other.lo,
        })
    }

    /// Double-word multiplication.
    pub fn mul(self, other: Self) -> Self {
        let p = Self::two_prod(self.hi, other.hi);
        let lo = self.hi.mul_add(other.lo, self.lo * other.hi) + p.lo;
        Self::quick_two_sum(p.hi, lo)
    }

    /// Convert back to the nearest `f64`.
    pub fn to_f64(self) -> f64 {
        self.hi + self.lo
    }
}
