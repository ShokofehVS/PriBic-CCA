//! Rings Z_2^64 and Z_2^128, DCF payload vectors over them, and the two protocol variants.

use std::ops::{Add, Mul, Sub};

use num_traits::{
    ConstOne, ConstZero, FromBytes, One, WrappingAdd, WrappingMul, WrappingNeg, WrappingSub, Zero,
};
use subtle::{Choice, ConditionallySelectable};

use crate::algebra::group::Group;

/// A ring Z_2^k with k = 8 * BYTES.
pub trait Ring: Group + WrappingMul + Default + Eq + Send + Sync + 'static {
    const BYTES: usize;
    fn from_i64(x: i64) -> Self;
    fn from_u64(x: u64) -> Self;
    /// The value modulo 2^64.
    fn low(self) -> u64;
    fn write(self, out: &mut Vec<u8>);
    fn read(b: &[u8]) -> Self;
}

macro_rules! ring {
    ($t:ty) => {
        impl Ring for $t {
            const BYTES: usize = size_of::<$t>();
            fn from_i64(x: i64) -> Self {
                x as $t
            }
            fn from_u64(x: u64) -> Self {
                x as $t
            }
            fn low(self) -> u64 {
                self as u64
            }
            fn write(self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_le_bytes());
            }
            fn read(b: &[u8]) -> Self {
                <$t>::from_le_bytes(b.try_into().unwrap())
            }
        }
    };
}
ring!(u64);
ring!(u128);

/// A DCF payload: D ring elements, added componentwise.
pub trait Payload<R: Ring>: Group + Send + 'static {
    const D: usize;
    fn from_slice(x: &[R]) -> Self;
    fn get(&self, i: usize) -> R;
}

impl Payload<u64> for u64 {
    const D: usize = 1;
    fn from_slice(x: &[u64]) -> Self {
        x[0]
    }
    fn get(&self, _: usize) -> u64 {
        *self
    }
}

macro_rules! payload {
    ($name:ident, $r:ty, $d:expr) => {
        #[derive(Clone, Copy, Debug, PartialEq, Default)]
        pub struct $name(pub [$r; $d]);

        impl Add for $name {
            type Output = Self;
            fn add(self, o: Self) -> Self {
                Self(std::array::from_fn(|i| self.0[i].wrapping_add(o.0[i])))
            }
        }
        impl Sub for $name {
            type Output = Self;
            fn sub(self, o: Self) -> Self {
                Self(std::array::from_fn(|i| self.0[i].wrapping_sub(o.0[i])))
            }
        }
        impl Mul for $name {
            type Output = Self;
            fn mul(self, o: Self) -> Self {
                Self(std::array::from_fn(|i| self.0[i].wrapping_mul(o.0[i])))
            }
        }
        impl WrappingAdd for $name {
            fn wrapping_add(&self, o: &Self) -> Self {
                *self + *o
            }
        }
        impl WrappingSub for $name {
            fn wrapping_sub(&self, o: &Self) -> Self {
                *self - *o
            }
        }
        impl WrappingNeg for $name {
            fn wrapping_neg(&self) -> Self {
                Self(self.0.map(|x| x.wrapping_neg()))
            }
        }
        impl Zero for $name {
            fn zero() -> Self {
                Self::ZERO
            }
            fn is_zero(&self) -> bool {
                *self == Self::ZERO
            }
        }
        impl ConstZero for $name {
            const ZERO: Self = Self([0; $d]);
        }
        impl One for $name {
            fn one() -> Self {
                Self::ONE
            }
        }
        impl ConstOne for $name {
            const ONE: Self = Self([1; $d]);
        }
        impl FromBytes for $name {
            type Bytes = [u8; $d * size_of::<$r>()];
            fn from_le_bytes(b: &Self::Bytes) -> Self {
                const W: usize = size_of::<$r>();
                Self(std::array::from_fn(|i| {
                    <$r>::from_le_bytes(b[i * W..(i + 1) * W].try_into().unwrap())
                }))
            }
            fn from_be_bytes(b: &Self::Bytes) -> Self {
                let mut le = *b;
                le.reverse();
                let mut x = Self::from_le_bytes(&le);
                x.0.reverse();
                x
            }
        }
        impl ConditionallySelectable for $name {
            fn conditional_select(a: &Self, b: &Self, c: Choice) -> Self {
                Self(std::array::from_fn(|i| {
                    <$r>::conditional_select(&a.0[i], &b.0[i], c)
                }))
            }
        }
        impl Payload<$r> for $name {
            const D: usize = $d;
            fn from_slice(x: &[$r]) -> Self {
                Self(std::array::from_fn(|i| x[i]))
            }
            fn get(&self, i: usize) -> $r {
                self.0[i]
            }
        }
    };
}
payload!(P2x64, u64, 2);
payload!(P2x128, u128, 2);
payload!(P4x128, u128, 4);

/// A protocol variant: the ring and the DCF payloads of comparison and select gates.
///
/// Malicious payloads append the tags: (β, αβ) and (β, βr, αβ, αβr).
pub trait Mode: Send + 'static {
    type R: Ring;
    type Cmp: Payload<Self::R>;
    type Sel: Payload<Self::R>;
    const MAL: bool;
}

/// Semi-honest variant over Z_2^64.
pub struct Semi;
impl Mode for Semi {
    type R = u64;
    type Cmp = u64;
    type Sel = P2x64;
    const MAL: bool = false;
}

/// Malicious variant over Z_2^128 (ℓ = s = 64) with SPDZ2k-style tags.
pub struct Mal;
impl Mode for Mal {
    type R = u128;
    type Cmp = P2x128;
    type Sel = P4x128;
    const MAL: bool = true;
}

/// Bytes of one party's DCF key on n input bits with payload of `g` bytes.
pub fn key_bytes(n: usize, g: usize) -> usize {
    16 + 16 * (n - 1) + 17 + (n + 1) * g
}
