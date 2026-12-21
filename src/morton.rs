use crate::math::{Scalar, Vec3};
use std::ops::{Index, IndexMut};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MortonAxis {
    X,
    Y,
    Z,
}

/// Bitwise radix-tree key, independent of the coordinate scalar type.
pub trait MortonKey: Copy + Clone + Eq + Ord + Default + std::fmt::Debug + Send + Sync {
    const TOTAL_BITS: usize;
    fn bump_next(&self) -> Self;
    fn checked_bump_next(&self) -> Option<Self>;
    fn checked_bump_prev(&self) -> Option<Self>;
    fn xor(&self, rhs: &Self) -> Self;
    fn is_zero(&self) -> bool;
    fn clz(&self) -> u32;
}

/// Scalar-to-Morton hash mapping for unit-cube `[0, 1]^3` quantization.
/// Any custom scalar or key width can plug in by implementing `MortonEncode<S>`.
pub trait MortonEncode<S: Scalar>: MortonKey {
    fn encode_unit(p: Vec3<S>) -> Self;
    fn decode_unit(&self) -> Vec3<S>;
}

/// Pluggable point-cloud-to-Morton-key strategy (e.g. unit-cube vs direct IEEE-754 bit interleave).
pub trait MortonHasher<S: Scalar, M: MortonKey> {
    fn hash_points(&self, data: &[Vec3<S>]) -> (Vec<M>, Vec<usize>);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct MortonCode<const NUM_WORDS: usize> {
    pub words: [u32; NUM_WORDS],
}

impl<const NUM_WORDS: usize> Default for MortonCode<NUM_WORDS> {
    fn default() -> Self {
        Self {
            words: [0; NUM_WORDS],
        }
    }
}

impl<const NUM_WORDS: usize> Index<usize> for MortonCode<NUM_WORDS> {
    type Output = u32;
    #[inline]
    fn index(&self, i: usize) -> &u32 {
        &self.words[i]
    }
}

impl<const NUM_WORDS: usize> IndexMut<usize> for MortonCode<NUM_WORDS> {
    #[inline]
    fn index_mut(&mut self, i: usize) -> &mut u32 {
        &mut self.words[i]
    }
}

impl<const NUM_WORDS: usize> MortonCode<NUM_WORDS> {
    pub const TOTAL_BITS: usize = NUM_WORDS * 32;
    pub const BITS_PER_AXIS: usize = Self::TOTAL_BITS / 3;
    pub const SCALE_RANGE_U64: u64 = if Self::BITS_PER_AXIS < 63 {
        1u64 << Self::BITS_PER_AXIS
    } else {
        0
    };

    #[inline]
    fn get_lsb_bit(&self, bit_index: usize) -> bool {
        let lsw_word = NUM_WORDS - 1 - (bit_index / 32);
        let in_word = bit_index % 32;
        ((self.words[lsw_word] >> in_word) & 1) != 0
    }

    #[inline]
    fn set_lsb_bit(&mut self, bit_index: usize) {
        let lsw_word = NUM_WORDS - 1 - (bit_index / 32);
        let in_word = bit_index % 32;
        self.words[lsw_word] |= 1u32 << in_word;
    }

    pub fn from_u64(v: u64) -> Self {
        let mut out = Self::default();
        if NUM_WORDS >= 2 {
            out.words[NUM_WORDS - 1] = (v & 0xFFFF_FFFF) as u32;
            out.words[NUM_WORDS - 2] = ((v >> 32) & 0xFFFF_FFFF) as u32;
        } else if NUM_WORDS == 1 {
            out.words[0] = (v & 0xFFFF_FFFF) as u32;
        }
        out
    }

    pub fn to_u64(&self) -> u64 {
        if NUM_WORDS == 1 {
            self.words[0] as u64
        } else {
            ((self.words[NUM_WORDS - 2] as u64) << 32) | (self.words[NUM_WORDS - 1] as u64)
        }
    }

    pub fn from_quantized(x: u64, y: u64, z: u64) -> Self {
        let mut out = Self::default();
        let bits = Self::BITS_PER_AXIS.min(64);
        for bit in 0..bits {
            let xb = (x >> bit) & 1;
            let yb = (y >> bit) & 1;
            let zb = (z >> bit) & 1;
            let z_pos = 3 * bit;
            let y_pos = z_pos + 1;
            let x_pos = z_pos + 2;
            if z_pos < Self::TOTAL_BITS && zb != 0 {
                out.set_lsb_bit(z_pos);
            }
            if y_pos < Self::TOTAL_BITS && yb != 0 {
                out.set_lsb_bit(y_pos);
            }
            if x_pos < Self::TOTAL_BITS && xb != 0 {
                out.set_lsb_bit(x_pos);
            }
        }
        out
    }

    pub fn from_unit_vec3<S: Scalar>(p: Vec3<S>) -> Self {
        if Self::BITS_PER_AXIS <= 53 {
            let range = 1u64 << Self::BITS_PER_AXIS;
            let quantize = |in_val: S| -> u64 {
                let x = in_val.to_f64().clamp(0.0, 1.0);
                let scaled = (x * (range as f64) + 0.5).clamp(0.0, (range - 1) as f64);
                scaled as u64
            };
            return Self::from_quantized(quantize(p[0]), quantize(p[1]), quantize(p[2]));
        }

        // General arbitrary-width path (> 53 bits/axis, e.g. 192-bit / 256-bit keys):
        // expand [0, 1] dyadic binary digits MSB-first directly into the interleaved word array.
        let mut out = Self::default();
        let shifts = [2usize, 1usize, 0usize];
        for (axis, &shift) in shifts.iter().enumerate() {
            let x = p[axis].to_f64().clamp(0.0, 1.0);
            if x >= 1.0 {
                for bit in 0..Self::BITS_PER_AXIS {
                    out.set_lsb_bit(3 * bit + shift);
                }
                continue;
            }
            let mut frac = x;
            for bit in (0..Self::BITS_PER_AXIS).rev() {
                frac *= 2.0;
                if frac >= 1.0 {
                    out.set_lsb_bit(3 * bit + shift);
                    frac -= 1.0;
                }
            }
        }
        out
    }

    pub fn deinterleave(&self, axis: MortonAxis) -> u64 {
        let mut out = 0u64;
        let axis_shift = match axis {
            MortonAxis::X => 2,
            MortonAxis::Y => 1,
            MortonAxis::Z => 0,
        };
        let bits = Self::BITS_PER_AXIS.min(64);
        for bit in 0..bits {
            let pos = 3 * bit + axis_shift;
            if pos < Self::TOTAL_BITS && self.get_lsb_bit(pos) {
                out |= 1u64 << bit;
            }
        }
        out
    }

    pub fn to_unit_vec3<S: Scalar>(&self) -> Vec3<S> {
        if Self::BITS_PER_AXIS <= 53 {
            let range = (1u64 << Self::BITS_PER_AXIS) as f64;
            let decode = |q: u64| -> S { S::from_f64(((q as f64) + 0.5) / range) };
            return Vec3::new(
                decode(self.deinterleave(MortonAxis::X)),
                decode(self.deinterleave(MortonAxis::Y)),
                decode(self.deinterleave(MortonAxis::Z)),
            );
        }

        let decode_axis = |shift: usize| -> S {
            let top = Self::BITS_PER_AXIS.min(53);
            let start_bit = Self::BITS_PER_AXIS - top;
            let mut val = 0.0f64;
            let mut weight = 0.5f64;
            for bit in (start_bit..Self::BITS_PER_AXIS).rev() {
                let pos = 3 * bit + shift;
                if pos < Self::TOTAL_BITS && self.get_lsb_bit(pos) {
                    val += weight;
                }
                weight *= 0.5;
            }
            S::from_f64(val)
        };
        Vec3::new(decode_axis(2), decode_axis(1), decode_axis(0))
    }

    pub fn bump(&self, axis: MortonAxis, delta: i32) -> Self {
        let shift = match axis {
            MortonAxis::X => 2,
            MortonAxis::Y => 1,
            MortonAxis::Z => 0,
        };
        let delta_scaled = (delta as i64) << shift;
        let mut out = *self;

        if delta_scaled >= 0 {
            let mut carry = delta_scaled as u64;
            for i in (0..NUM_WORDS).rev() {
                let wi = out.words[i] as u64;
                let add = carry & 0xFFFF_FFFF;
                let sum = wi + add;
                out.words[i] = (sum & 0xFFFF_FFFF) as u32;
                carry = (carry >> 32) + (sum >> 32);
            }
        } else {
            let mut sub = (-delta_scaled) as u64;
            let mut borrow = 0u64;
            for i in (0..NUM_WORDS).rev() {
                let wi = out.words[i] as u64;
                let to_sub = (sub & 0xFFFF_FFFF) + borrow;
                let diff = wi.wrapping_sub(to_sub);
                out.words[i] = (diff & 0xFFFF_FFFF) as u32;
                borrow = if wi < to_sub { 1 } else { 0 };
                sub >>= 32;
            }
        }
        out
    }

    #[inline]
    pub fn bump_next(&self) -> Self {
        self.bump(MortonAxis::Z, 1)
    }

    #[inline]
    pub fn checked_bump_next(&self) -> Option<Self> {
        let mut out = *self;
        let mut carry = 1u64;
        for i in (0..NUM_WORDS).rev() {
            let sum = (out.words[i] as u64) + carry;
            out.words[i] = (sum & 0xFFFF_FFFF) as u32;
            carry = sum >> 32;
            if carry == 0 {
                return Some(out);
            }
        }
        None
    }

    #[inline]
    pub fn checked_bump_prev(&self) -> Option<Self> {
        let mut out = *self;
        let mut borrow = 1u64;
        for i in (0..NUM_WORDS).rev() {
            let wi = out.words[i] as u64;
            if wi >= borrow {
                out.words[i] = (wi - borrow) as u32;
                return Some(out);
            }
            out.words[i] = wi.wrapping_add(1u64 << 32).wrapping_sub(borrow) as u32;
            borrow = 1;
        }
        None
    }

    #[inline]
    pub fn xor(&self, rhs: &Self) -> Self {
        let mut out = Self::default();
        for i in 0..NUM_WORDS {
            out.words[i] = self.words[i] ^ rhs.words[i];
        }
        out
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        self.words.iter().all(|&w| w == 0)
    }

    #[inline]
    pub fn clz(&self) -> u32 {
        for (i, &w) in self.words.iter().enumerate() {
            if w != 0 {
                return (i as u32) * 32 + w.leading_zeros();
            }
        }
        (NUM_WORDS * 32) as u32
    }

    pub fn dump_binary(&self) -> String {
        let mut s = String::with_capacity(NUM_WORDS * 32);
        for &w in &self.words {
            s.push_str(&format!("{w:032b}"));
        }
        s
    }
}

impl<const NUM_WORDS: usize> MortonKey for MortonCode<NUM_WORDS> {
    const TOTAL_BITS: usize = Self::TOTAL_BITS;

    #[inline]
    fn bump_next(&self) -> Self {
        Self::bump_next(self)
    }

    #[inline]
    fn checked_bump_next(&self) -> Option<Self> {
        Self::checked_bump_next(self)
    }

    #[inline]
    fn checked_bump_prev(&self) -> Option<Self> {
        Self::checked_bump_prev(self)
    }

    #[inline]
    fn xor(&self, rhs: &Self) -> Self {
        Self::xor(self, rhs)
    }

    #[inline]
    fn is_zero(&self) -> bool {
        Self::is_zero(self)
    }

    #[inline]
    fn clz(&self) -> u32 {
        Self::clz(self)
    }
}

impl<const NUM_WORDS: usize> MortonEncode<f64> for MortonCode<NUM_WORDS> {
    #[inline]
    fn encode_unit(p: Vec3<f64>) -> Self {
        Self::from_unit_vec3(p)
    }

    #[inline]
    fn decode_unit(&self) -> Vec3<f64> {
        self.to_unit_vec3()
    }
}

impl<const NUM_WORDS: usize> MortonEncode<f32> for MortonCode<NUM_WORDS> {
    #[inline]
    fn encode_unit(p: Vec3<f32>) -> Self {
        Self::from_unit_vec3(p)
    }

    #[inline]
    fn decode_unit(&self) -> Vec3<f32> {
        self.to_unit_vec3()
    }
}

pub type Morton32 = MortonCode<1>;
pub type Morton64 = MortonCode<2>;
/// 96-bit Morton key (`[u32; 3]`, matches GPU `vec3<u32>`, 32 bits per axis).
pub type Morton96 = MortonCode<3>;
/// 128-bit Morton key (`[u32; 4]`, matches GPU `vec4<u32>`).
pub type Morton128 = MortonCode<4>;
pub type Morton = Morton64;

pub mod morton32 {
    pub const MASK0: u32 = 0x0000_03FF;
    pub const MUL1: u32 = 0x0001_0001;
    pub const MASK1: u32 = 0xFF00_00FF;
    pub const MUL2: u32 = 0x0000_0101;
    pub const MASK2: u32 = 0x0F00_F00F;
    pub const MUL3: u32 = 0x0000_0011;
    pub const MASK3: u32 = 0xC30C_30C3;
    pub const MUL4: u32 = 0x0000_0005;
    pub const MASK4: u32 = 0x4924_9249;
    pub const SCALE_RANGE: f64 = 1024.0;
}

pub mod morton64 {
    pub const MASK0: u64 = 0x1f_ffff;
    pub const MASK1: u64 = 0x001f_0000_0000_ffff;
    pub const MASK2: u64 = 0x001f_0000_ff00_00ff;
    pub const MASK3: u64 = 0x100f_00f0_0f00_f00f;
    pub const MASK4: u64 = 0x10c3_0c30_c30c_30c3;
    pub const MASK5: u64 = 0x1249_2492_4924_9249;
    pub const SCALE_RANGE: f64 = 2_097_152.0;
}

pub mod morton128 {
    pub const AXIS_BITS_MASK: u64 = 0x1f_ffff;
    pub const MASK0_WORDS: [u32; 4] = [0x0000_0000, 0x0000_03FF, 0xFFFF_FFFF, 0xFFFF_FFFF];
    pub const SCALE_RANGE: f64 = 4_398_046_511_104.0;
}

#[inline]
pub fn expand_bits_32(mut v: u32) -> u32 {
    v &= morton32::MASK0;
    v = v.wrapping_mul(morton32::MUL1) & morton32::MASK1;
    v = v.wrapping_mul(morton32::MUL2) & morton32::MASK2;
    v = v.wrapping_mul(morton32::MUL3) & morton32::MASK3;
    v = v.wrapping_mul(morton32::MUL4) & morton32::MASK4;
    v
}

#[inline]
pub fn expand_bits_64(mut v: u64) -> u64 {
    v &= morton64::MASK0;
    v = (v | (v << 32)) & morton64::MASK1;
    v = (v | (v << 16)) & morton64::MASK2;
    v = (v | (v << 8)) & morton64::MASK3;
    v = (v | (v << 4)) & morton64::MASK4;
    v = (v | (v << 2)) & morton64::MASK5;
    v
}

#[inline]
pub fn expand_bits_96(v32: u32) -> u128 {
    let lo16 = (v32 & 0xFFFF) as u64;
    let hi16 = ((v32 >> 16) & 0xFFFF) as u64;
    (expand_bits_64(lo16) as u128) | ((expand_bits_64(hi16) as u128) << 48)
}

#[inline]
pub fn expand_bits_128_masked(v42: u64) -> u128 {
    let low21 = v42 & morton128::AXIS_BITS_MASK;
    let high21 = (v42 >> 21) & morton128::AXIS_BITS_MASK;
    let low = expand_bits_64(low21) as u128;
    let high = (expand_bits_64(high21) as u128) << 63;
    low | high
}

#[inline]
pub fn interleave_u32_to_96(x: u32, y: u32, z: u32) -> Morton96 {
    let xx = expand_bits_96(x) << 2;
    let yy = expand_bits_96(y) << 1;
    let zz = expand_bits_96(z);
    let code = xx | yy | zz;
    Morton96 {
        words: [
            ((code >> 64) & 0xFFFF_FFFF) as u32,
            ((code >> 32) & 0xFFFF_FFFF) as u32,
            (code & 0xFFFF_FFFF) as u32,
        ],
    }
}

/// Order-preserving IEEE-754 `f32 -> u32` bijection (handles `-0.0 == +0.0`).
#[inline]
pub fn float_to_sortable_u32(f: f32) -> u32 {
    let bits = if f == 0.0 { 0.0f32.to_bits() } else { f.to_bits() };
    if (bits & 0x8000_0000) != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    }
}

/// Exact inverse of `float_to_sortable_u32`.
#[inline]
pub fn sortable_u32_to_float(u: u32) -> f32 {
    let bits = if (u & 0x8000_0000) != 0 {
        u ^ 0x8000_0000
    } else {
        !u
    };
    f32::from_bits(bits)
}

#[inline]
fn from_u128(v: u128) -> Morton128 {
    Morton128 {
        words: [
            ((v >> 96) & 0xFFFF_FFFF) as u32,
            ((v >> 64) & 0xFFFF_FFFF) as u32,
            ((v >> 32) & 0xFFFF_FFFF) as u32,
            (v & 0xFFFF_FFFF) as u32,
        ],
    }
}

#[inline]
fn quantize_axis<const BITS: usize>(in_val: f64) -> u64 {
    let range = 1u64 << BITS;
    let x = in_val.clamp(0.0, 1.0);
    let scaled = (x * (range as f64) + 0.5).clamp(0.0, (range - 1) as f64);
    scaled as u64
}

#[inline]
pub fn morton_3d(x: f64, y: f64, z: f64) -> u32 {
    let qx = quantize_axis::<10>(x) as u32;
    let qy = quantize_axis::<10>(y) as u32;
    let qz = quantize_axis::<10>(z) as u32;
    let xx = expand_bits_32(qx);
    let yy = expand_bits_32(qy);
    let zz = expand_bits_32(qz);
    (xx << 2) | (yy << 1) | zz
}

#[inline]
pub fn morton_3d_64_fast(x: f64, y: f64, z: f64) -> Morton64 {
    let qx = quantize_axis::<21>(x);
    let qy = quantize_axis::<21>(y);
    let qz = quantize_axis::<21>(z);
    let xx = expand_bits_64(qx);
    let yy = expand_bits_64(qy);
    let zz = expand_bits_64(qz);
    Morton64::from_u64((xx << 2) | (yy << 1) | zz)
}

#[inline]
pub fn morton_3d_64_ref(x: f64, y: f64, z: f64) -> Morton64 {
    Morton64::from_unit_vec3(Vec3::new(x, y, z))
}

#[inline]
pub fn morton_3d_64(x: f64, y: f64, z: f64) -> Morton64 {
    morton_3d_64_fast(x, y, z)
}

#[inline]
pub fn morton_3d_96_fast(x: f64, y: f64, z: f64) -> Morton96 {
    let qx = quantize_axis::<32>(x) as u32;
    let qy = quantize_axis::<32>(y) as u32;
    let qz = quantize_axis::<32>(z) as u32;
    interleave_u32_to_96(qx, qy, qz)
}

#[inline]
pub fn morton_3d_96(x: f64, y: f64, z: f64) -> Morton96 {
    morton_3d_96_fast(x, y, z)
}

#[inline]
pub fn morton_3d_128_fast(x: f64, y: f64, z: f64) -> Morton128 {
    let qx = quantize_axis::<42>(x);
    let qy = quantize_axis::<42>(y);
    let qz = quantize_axis::<42>(z);
    let xx = expand_bits_128_masked(qx) << 2;
    let yy = expand_bits_128_masked(qy) << 1;
    let zz = expand_bits_128_masked(qz);
    from_u128(xx | yy | zz)
}

#[inline]
pub fn morton_3d_128_ref(x: f64, y: f64, z: f64) -> Morton128 {
    Morton128::from_unit_vec3(Vec3::new(x, y, z))
}

#[inline]
pub fn morton_3d_128(x: f64, y: f64, z: f64) -> Morton128 {
    morton_3d_128_fast(x, y, z)
}

/// Direct order-preserving 96-bit IEEE-754 Morton hash over `Vec3<f32>` (32 bits/axis).
#[inline]
pub fn morton_3d_96_ieee_f32(p: Vec3<f32>) -> Morton96 {
    interleave_u32_to_96(
        float_to_sortable_u32(p[0]),
        float_to_sortable_u32(p[1]),
        float_to_sortable_u32(p[2]),
    )
}

/// 128-bit GPU `vec4<u32>` layout: `[m0, m1, m2, idx]` where `m0..m2` is `morton_3d_96_ieee_f32`.
#[inline]
pub fn morton_3d_128_ieee_f32_indexed(p: Vec3<f32>, idx: u32) -> Morton128 {
    let m96 = morton_3d_96_ieee_f32(p);
    Morton128 {
        words: [m96.words[0], m96.words[1], m96.words[2], idx],
    }
}

pub fn normalize_data<S: Scalar>(data: &[Vec3<S>]) -> Vec<Vec3<S>> {
    if data.is_empty() {
        return Vec::new();
    }
    let mut min_val = data[0];
    let mut max_val = data[0];
    for &p in data {
        min_val = min_val.min(p);
        max_val = max_val.max(p);
    }
    let span = max_val - min_val;

    let mut out = Vec::with_capacity(data.len());
    for &p in data {
        let mut norm = [S::ZERO; 3];
        for k in 0..3 {
            if span[k] > S::ZERO && span[k].is_finite() {
                let v = (p[k] - min_val[k]) / span[k];
                norm[k] = if v.is_finite() {
                    v.clamp(S::ZERO, S::ONE)
                } else {
                    S::ZERO
                };
            }
        }
        out.push(Vec3(norm));
    }
    out
}

pub fn enforce_strict_monotonicity<M: MortonKey>(sorted_hashes: &mut [M]) {
    if sorted_hashes.len() <= 1 {
        return;
    }
    let mut saturated_from = None;
    for i in 1..sorted_hashes.len() {
        if sorted_hashes[i] <= sorted_hashes[i - 1] {
            if let Some(next) = sorted_hashes[i - 1].checked_bump_next() {
                sorted_hashes[i] = next;
            } else {
                saturated_from = Some(i - 1);
                break;
            }
        }
    }
    if let Some(sat_idx) = saturated_from {
        let n = sorted_hashes.len();
        sorted_hashes[n - 1] = sorted_hashes[sat_idx];
        for i in (0..(n - 1)).rev() {
            if sorted_hashes[i] >= sorted_hashes[i + 1] {
                if let Some(prev) = sorted_hashes[i + 1].checked_bump_prev() {
                    sorted_hashes[i] = prev;
                }
            } else {
                break;
            }
        }
    }
}

/// Default unit-cube normalizing hasher for any `(S: Scalar, M: MortonEncode<S>)`.
#[derive(Clone, Copy, Debug, Default)]
pub struct UnitCubeHasher;

impl<S: Scalar, M: MortonEncode<S>> MortonHasher<S, M> for UnitCubeHasher {
    fn hash_points(&self, data: &[Vec3<S>]) -> (Vec<M>, Vec<usize>) {
        make_hash_3d_t::<S, M>(data)
    }
}

/// Direct IEEE-754 order-preserving 96-bit hasher for `Vec3<f32>` (`[u32; 3]`, no AABB pass).
#[derive(Clone, Copy, Debug, Default)]
pub struct IeeeF32Morton96Hasher;

impl MortonHasher<f32, Morton96> for IeeeF32Morton96Hasher {
    fn hash_points(&self, data: &[Vec3<f32>]) -> (Vec<Morton96>, Vec<usize>) {
        if data.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let hashes: Vec<Morton96> = data.iter().map(|&p| morton_3d_96_ieee_f32(p)).collect();
        let mut indices: Vec<usize> = (0..data.len()).collect();
        indices.sort_by(|&a, &b| hashes[a].cmp(&hashes[b]).then_with(|| a.cmp(&b)));
        let mut sorted_hashes: Vec<Morton96> = indices.iter().map(|&idx| hashes[idx]).collect();
        enforce_strict_monotonicity(&mut sorted_hashes);
        (sorted_hashes, indices)
    }
}

/// 128-bit `vec4<u32>` hasher storing `[m0, m1, m2, orig_idx]` directly — strictly unique without bumping.
#[derive(Clone, Copy, Debug, Default)]
pub struct IeeeF32Morton128IndexedHasher;

impl MortonHasher<f32, Morton128> for IeeeF32Morton128IndexedHasher {
    fn hash_points(&self, data: &[Vec3<f32>]) -> (Vec<Morton128>, Vec<usize>) {
        if data.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let hashes: Vec<Morton128> = data
            .iter()
            .enumerate()
            .map(|(i, &p)| morton_3d_128_ieee_f32_indexed(p, i as u32))
            .collect();
        let mut indices: Vec<usize> = (0..data.len()).collect();
        indices.sort_by(|&a, &b| hashes[a].cmp(&hashes[b]));
        let sorted_hashes: Vec<Morton128> = indices.iter().map(|&idx| hashes[idx]).collect();
        (sorted_hashes, indices)
    }
}

pub fn make_hash_3d<S: Scalar>(data: &[Vec3<S>]) -> (Vec<u32>, Vec<usize>) {
    if data.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let normalized = normalize_data(data);
    let hashes: Vec<u32> = normalized
        .iter()
        .map(|p| morton_3d(p[0].to_f64(), p[1].to_f64(), p[2].to_f64()))
        .collect();
    let mut indices: Vec<usize> = (0..data.len()).collect();
    indices.sort_by(|&a, &b| hashes[a].cmp(&hashes[b]).then_with(|| a.cmp(&b)));

    let mut sorted_hashes: Vec<u32> = indices.iter().map(|&idx| hashes[idx]).collect();
    for i in 1..sorted_hashes.len() {
        if sorted_hashes[i] <= sorted_hashes[i - 1] {
            sorted_hashes[i] = sorted_hashes[i - 1].saturating_add(1);
        }
    }
    (sorted_hashes, indices)
}

pub fn make_hash_3d_t<S: Scalar, M: MortonEncode<S>>(data: &[Vec3<S>]) -> (Vec<M>, Vec<usize>) {
    if data.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let normalized = normalize_data(data);
    let hashes: Vec<M> = normalized.iter().map(|&p| M::encode_unit(p)).collect();
    let mut indices: Vec<usize> = (0..data.len()).collect();
    indices.sort_by(|&a, &b| hashes[a].cmp(&hashes[b]).then_with(|| a.cmp(&b)));

    let mut sorted_hashes: Vec<M> = indices.iter().map(|&idx| hashes[idx]).collect();
    enforce_strict_monotonicity(&mut sorted_hashes);
    (sorted_hashes, indices)
}

pub fn make_hash_3d_with<S: Scalar, M: MortonKey, H: MortonHasher<S, M>>(
    data: &[Vec3<S>],
    hasher: &H,
) -> (Vec<M>, Vec<usize>) {
    hasher.hash_points(data)
}

pub fn make_hash_3d_64<S: Scalar>(data: &[Vec3<S>]) -> (Vec<Morton64>, Vec<usize>)
where
    Morton64: MortonEncode<S>,
{
    make_hash_3d_t::<S, Morton64>(data)
}

pub fn make_hash_3d_96<S: Scalar>(data: &[Vec3<S>]) -> (Vec<Morton96>, Vec<usize>)
where
    Morton96: MortonEncode<S>,
{
    make_hash_3d_t::<S, Morton96>(data)
}

pub fn make_hash_3d_128<S: Scalar>(data: &[Vec3<S>]) -> (Vec<Morton128>, Vec<usize>)
where
    Morton128: MortonEncode<S>,
{
    make_hash_3d_t::<S, Morton128>(data)
}
