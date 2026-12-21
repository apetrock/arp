use std::cmp::Ordering;
use std::ops::{Add, AddAssign, Div, DivAssign, Index, IndexMut, Mul, MulAssign, Neg, Sub, SubAssign};

/// Scalar field trait abstracting floating-point coordinates (`f32`, `f64`, or custom reals).
pub trait Scalar:
    Copy
    + Clone
    + Default
    + PartialEq
    + PartialOrd
    + std::fmt::Debug
    + Send
    + Sync
    + Add<Output = Self>
    + AddAssign
    + Sub<Output = Self>
    + SubAssign
    + Mul<Output = Self>
    + MulAssign
    + Div<Output = Self>
    + DivAssign
    + Neg<Output = Self>
    + 'static
{
    const ZERO: Self;
    const ONE: Self;
    const HALF: Self;
    const THREE: Self;
    const INFINITY: Self;
    const NEG_INFINITY: Self;
    const MAX: Self;
    const EPS: Self;
    const TINY: Self;

    fn from_f64(v: f64) -> Self;
    fn to_f64(self) -> f64;
    fn abs(self) -> Self;
    fn sqrt(self) -> Self;
    fn min(self, other: Self) -> Self;
    fn max(self, other: Self) -> Self;
    fn clamp(self, lo: Self, hi: Self) -> Self;
    fn is_finite(self) -> bool;
    fn is_nan(self) -> bool;
    fn is_sign_positive(self) -> bool;
    fn total_cmp(&self, other: &Self) -> Ordering;
}

impl Scalar for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const HALF: Self = 0.5;
    const THREE: Self = 3.0;
    const INFINITY: Self = f64::INFINITY;
    const NEG_INFINITY: Self = f64::NEG_INFINITY;
    const MAX: Self = f64::MAX;
    const EPS: Self = 1e-8;
    const TINY: Self = 1e-10;

    #[inline]
    fn from_f64(v: f64) -> Self {
        v
    }
    #[inline]
    fn to_f64(self) -> f64 {
        self
    }
    #[inline]
    fn abs(self) -> Self {
        f64::abs(self)
    }
    #[inline]
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }
    #[inline]
    fn min(self, other: Self) -> Self {
        f64::min(self, other)
    }
    #[inline]
    fn max(self, other: Self) -> Self {
        f64::max(self, other)
    }
    #[inline]
    fn clamp(self, lo: Self, hi: Self) -> Self {
        f64::clamp(self, lo, hi)
    }
    #[inline]
    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }
    #[inline]
    fn is_nan(self) -> bool {
        f64::is_nan(self)
    }
    #[inline]
    fn is_sign_positive(self) -> bool {
        f64::is_sign_positive(self)
    }
    #[inline]
    fn total_cmp(&self, other: &Self) -> Ordering {
        f64::total_cmp(self, other)
    }
}

impl Scalar for f32 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const HALF: Self = 0.5;
    const THREE: Self = 3.0;
    const INFINITY: Self = f32::INFINITY;
    const NEG_INFINITY: Self = f32::NEG_INFINITY;
    const MAX: Self = f32::MAX;
    const EPS: Self = 1e-5;
    const TINY: Self = 1e-6;

    #[inline]
    fn from_f64(v: f64) -> Self {
        v as f32
    }
    #[inline]
    fn to_f64(self) -> f64 {
        self as f64
    }
    #[inline]
    fn abs(self) -> Self {
        f32::abs(self)
    }
    #[inline]
    fn sqrt(self) -> Self {
        f32::sqrt(self)
    }
    #[inline]
    fn min(self, other: Self) -> Self {
        f32::min(self, other)
    }
    #[inline]
    fn max(self, other: Self) -> Self {
        f32::max(self, other)
    }
    #[inline]
    fn clamp(self, lo: Self, hi: Self) -> Self {
        f32::clamp(self, lo, hi)
    }
    #[inline]
    fn is_finite(self) -> bool {
        f32::is_finite(self)
    }
    #[inline]
    fn is_nan(self) -> bool {
        f32::is_nan(self)
    }
    #[inline]
    fn is_sign_positive(self) -> bool {
        f32::is_sign_positive(self)
    }
    #[inline]
    fn total_cmp(&self, other: &Self) -> Ordering {
        f32::total_cmp(self, other)
    }
}

/// 2D vector over scalar field `S` (`[S; 2]` layout).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec2<S: Scalar = f64>(pub [S; 2]);

impl<S: Scalar> Vec2<S> {
    pub const ZERO: Self = Self([S::ZERO, S::ZERO]);

    #[inline]
    pub const fn new(x: S, y: S) -> Self {
        Self([x, y])
    }

    #[inline]
    pub fn x(self) -> S {
        self.0[0]
    }

    #[inline]
    pub fn y(self) -> S {
        self.0[1]
    }

    #[inline]
    pub fn dot(self, rhs: Self) -> S {
        self.0[0] * rhs.0[0] + self.0[1] * rhs.0[1]
    }

    #[inline]
    pub fn norm_sq(self) -> S {
        self.dot(self)
    }

    #[inline]
    pub fn norm(self) -> S {
        self.norm_sq().sqrt()
    }
}

impl<S: Scalar> From<[S; 2]> for Vec2<S> {
    #[inline]
    fn from(v: [S; 2]) -> Self {
        Self(v)
    }
}

impl<S: Scalar> From<Vec2<S>> for [S; 2] {
    #[inline]
    fn from(v: Vec2<S>) -> Self {
        v.0
    }
}

impl<S: Scalar> AsRef<[S; 2]> for Vec2<S> {
    #[inline]
    fn as_ref(&self) -> &[S; 2] {
        &self.0
    }
}

impl<S: Scalar> AsMut<[S; 2]> for Vec2<S> {
    #[inline]
    fn as_mut(&mut self) -> &mut [S; 2] {
        &mut self.0
    }
}

impl<S: Scalar> Index<usize> for Vec2<S> {
    type Output = S;
    #[inline]
    fn index(&self, i: usize) -> &S {
        &self.0[i]
    }
}

impl<S: Scalar> IndexMut<usize> for Vec2<S> {
    #[inline]
    fn index_mut(&mut self, i: usize) -> &mut S {
        &mut self.0[i]
    }
}

impl<S: Scalar> Add for Vec2<S> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self([self.0[0] + rhs.0[0], self.0[1] + rhs.0[1]])
    }
}

impl<S: Scalar> Sub for Vec2<S> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self([self.0[0] - rhs.0[0], self.0[1] - rhs.0[1]])
    }
}

impl<S: Scalar> Mul<S> for Vec2<S> {
    type Output = Self;
    #[inline]
    fn mul(self, s: S) -> Self {
        Self([self.0[0] * s, self.0[1] * s])
    }
}

impl Mul<Vec2<f64>> for f64 {
    type Output = Vec2<f64>;
    #[inline]
    fn mul(self, v: Vec2<f64>) -> Vec2<f64> {
        Vec2([self * v.0[0], self * v.0[1]])
    }
}

impl Mul<Vec2<f32>> for f32 {
    type Output = Vec2<f32>;
    #[inline]
    fn mul(self, v: Vec2<f32>) -> Vec2<f32> {
        Vec2([self * v.0[0], self * v.0[1]])
    }
}

/// 3D vector over scalar field `S` (`[S; 3]` layout).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3<S: Scalar = f64>(pub [S; 3]);

impl<S: Scalar> Vec3<S> {
    pub const ZERO: Self = Self([S::ZERO, S::ZERO, S::ZERO]);
    pub const UNIT_X: Self = Self([S::ONE, S::ZERO, S::ZERO]);
    pub const UNIT_Y: Self = Self([S::ZERO, S::ONE, S::ZERO]);
    pub const UNIT_Z: Self = Self([S::ZERO, S::ZERO, S::ONE]);

    #[inline]
    pub const fn new(x: S, y: S, z: S) -> Self {
        Self([x, y, z])
    }

    #[inline]
    pub fn x(self) -> S {
        self.0[0]
    }

    #[inline]
    pub fn y(self) -> S {
        self.0[1]
    }

    #[inline]
    pub fn z(self) -> S {
        self.0[2]
    }

    #[inline]
    pub fn dot(self, rhs: Self) -> S {
        self.0[0] * rhs.0[0] + self.0[1] * rhs.0[1] + self.0[2] * rhs.0[2]
    }

    #[inline]
    pub fn cross(self, rhs: Self) -> Self {
        Self([
            self.0[1] * rhs.0[2] - self.0[2] * rhs.0[1],
            self.0[2] * rhs.0[0] - self.0[0] * rhs.0[2],
            self.0[0] * rhs.0[1] - self.0[1] * rhs.0[0],
        ])
    }

    #[inline]
    pub fn norm_sq(self) -> S {
        self.dot(self)
    }

    #[inline]
    pub fn norm(self) -> S {
        self.norm_sq().sqrt()
    }

    #[inline]
    pub fn normalized(self) -> Self {
        let n = self.norm();
        if n > S::ZERO && n.is_finite() {
            self / n
        } else {
            Self::ZERO
        }
    }

    #[inline]
    pub fn min(self, rhs: Self) -> Self {
        Self([
            self.0[0].min(rhs.0[0]),
            self.0[1].min(rhs.0[1]),
            self.0[2].min(rhs.0[2]),
        ])
    }

    #[inline]
    pub fn max(self, rhs: Self) -> Self {
        Self([
            self.0[0].max(rhs.0[0]),
            self.0[1].max(rhs.0[1]),
            self.0[2].max(rhs.0[2]),
        ])
    }

    #[inline]
    pub fn mix(t: S, a: Self, b: Self) -> Self {
        a * (S::ONE - t) + b * t
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.0[0].is_finite() && self.0[1].is_finite() && self.0[2].is_finite()
    }
}

impl<S: Scalar> From<[S; 3]> for Vec3<S> {
    #[inline]
    fn from(v: [S; 3]) -> Self {
        Self(v)
    }
}

impl<S: Scalar> From<Vec3<S>> for [S; 3] {
    #[inline]
    fn from(v: Vec3<S>) -> Self {
        v.0
    }
}

impl<S: Scalar> AsRef<[S; 3]> for Vec3<S> {
    #[inline]
    fn as_ref(&self) -> &[S; 3] {
        &self.0
    }
}

impl<S: Scalar> AsMut<[S; 3]> for Vec3<S> {
    #[inline]
    fn as_mut(&mut self) -> &mut [S; 3] {
        &mut self.0
    }
}

impl<S: Scalar> Index<usize> for Vec3<S> {
    type Output = S;
    #[inline]
    fn index(&self, i: usize) -> &S {
        &self.0[i]
    }
}

impl<S: Scalar> IndexMut<usize> for Vec3<S> {
    #[inline]
    fn index_mut(&mut self, i: usize) -> &mut S {
        &mut self.0[i]
    }
}

impl<S: Scalar> Add for Vec3<S> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self([self.0[0] + rhs.0[0], self.0[1] + rhs.0[1], self.0[2] + rhs.0[2]])
    }
}

impl<S: Scalar> AddAssign for Vec3<S> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.0[0] += rhs.0[0];
        self.0[1] += rhs.0[1];
        self.0[2] += rhs.0[2];
    }
}

impl<S: Scalar> Sub for Vec3<S> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self([self.0[0] - rhs.0[0], self.0[1] - rhs.0[1], self.0[2] - rhs.0[2]])
    }
}

impl<S: Scalar> SubAssign for Vec3<S> {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.0[0] -= rhs.0[0];
        self.0[1] -= rhs.0[1];
        self.0[2] -= rhs.0[2];
    }
}

impl<S: Scalar> Neg for Vec3<S> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self([-self.0[0], -self.0[1], -self.0[2]])
    }
}

impl<S: Scalar> Mul<S> for Vec3<S> {
    type Output = Self;
    #[inline]
    fn mul(self, s: S) -> Self {
        Self([self.0[0] * s, self.0[1] * s, self.0[2] * s])
    }
}

impl Mul<Vec3<f64>> for f64 {
    type Output = Vec3<f64>;
    #[inline]
    fn mul(self, v: Vec3<f64>) -> Vec3<f64> {
        Vec3([self * v.0[0], self * v.0[1], self * v.0[2]])
    }
}

impl Mul<Vec3<f32>> for f32 {
    type Output = Vec3<f32>;
    #[inline]
    fn mul(self, v: Vec3<f32>) -> Vec3<f32> {
        Vec3([self * v.0[0], self * v.0[1], self * v.0[2]])
    }
}

impl<S: Scalar> MulAssign<S> for Vec3<S> {
    #[inline]
    fn mul_assign(&mut self, s: S) {
        self.0[0] *= s;
        self.0[1] *= s;
        self.0[2] *= s;
    }
}

impl<S: Scalar> Div<S> for Vec3<S> {
    type Output = Self;
    #[inline]
    fn div(self, s: S) -> Self {
        Self([self.0[0] / s, self.0[1] / s, self.0[2] / s])
    }
}

impl<S: Scalar> DivAssign<S> for Vec3<S> {
    #[inline]
    fn div_assign(&mut self, s: S) {
        self.0[0] /= s;
        self.0[1] /= s;
        self.0[2] /= s;
    }
}

/// Axis-aligned bounding box represented as `(min, max)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Extents<S: Scalar = f64> {
    pub min: Vec3<S>,
    pub max: Vec3<S>,
}

impl<S: Scalar> Default for Extents<S> {
    fn default() -> Self {
        Self::empty()
    }
}

impl<S: Scalar> Extents<S> {
    #[inline]
    pub fn empty() -> Self {
        Self {
            min: Vec3::new(S::INFINITY, S::INFINITY, S::INFINITY),
            max: Vec3::new(S::NEG_INFINITY, S::NEG_INFINITY, S::NEG_INFINITY),
        }
    }

    #[inline]
    pub fn new(min: Vec3<S>, max: Vec3<S>) -> Self {
        Self { min, max }
    }

    #[inline]
    pub fn expand_point(self, p: Vec3<S>) -> Self {
        Self {
            min: self.min.min(p),
            max: self.max.max(p),
        }
    }

    #[inline]
    pub fn expand_extents(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    #[inline]
    pub fn inflate(self, tol: S) -> Self {
        if !tol.is_finite() {
            if tol.is_sign_positive() {
                return Self {
                    min: Vec3::new(S::NEG_INFINITY, S::NEG_INFINITY, S::NEG_INFINITY),
                    max: Vec3::new(S::INFINITY, S::INFINITY, S::INFINITY),
                };
            }
            return Self::empty();
        }
        let d = Vec3::new(tol, tol, tol);
        Self {
            min: self.min - d,
            max: self.max + d,
        }
    }

    #[inline]
    pub fn overlap(self, other: Self) -> bool {
        self.min[0] <= other.max[0]
            && other.min[0] <= self.max[0]
            && self.min[1] <= other.max[1]
            && other.min[1] <= self.max[1]
            && self.min[2] <= other.max[2]
            && other.min[2] <= self.max[2]
    }

    #[inline]
    pub fn center(self) -> Vec3<S> {
        (self.min + self.max) * S::HALF
    }

    #[inline]
    pub fn mag(self) -> S {
        (self.max - self.min).norm() * S::HALF
    }

    #[inline]
    pub fn closest_point(self, p: Vec3<S>) -> Vec3<S> {
        Vec3::new(
            p[0].clamp(self.min[0], self.max[0]),
            p[1].clamp(self.min[1], self.max[1]),
            p[2].clamp(self.min[2], self.max[2]),
        )
    }

    #[inline]
    pub fn min_distance_to_point(self, p: Vec3<S>) -> S {
        let clamped = self.closest_point(p);
        (p - clamped).norm()
    }

    #[inline]
    pub fn max_distance_to_point(self, p: Vec3<S>) -> S {
        let dx = (p[0] - self.min[0]).abs().max((self.max[0] - p[0]).abs());
        let dy = (p[1] - self.min[1]).abs().max((self.max[1] - p[1]).abs());
        let dz = (p[2] - self.min[2]).abs().max((self.max[2] - p[2]).abs());
        (dx * dx + dy * dy + dz * dz).sqrt()
    }

    #[inline]
    pub fn min_distance_to_extents(self, other: Self) -> S {
        let gx = (self.min[0] - other.max[0])
            .max(other.min[0] - self.max[0])
            .max(S::ZERO);
        let gy = (self.min[1] - other.max[1])
            .max(other.min[1] - self.max[1])
            .max(S::ZERO);
        let gz = (self.min[2] - other.max[2])
            .max(other.min[2] - self.max[2])
            .max(S::ZERO);
        (gx * gx + gy * gy + gz * gz).sqrt()
    }
}
