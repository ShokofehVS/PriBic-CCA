use std::{
    fmt::Debug,
    ops::{BitXor, BitXorAssign},
};

use derive_more::{AsMut, AsRef, Deref, Index, IndexMut};
use itertools::izip;
use rand09::{CryptoRng, RngCore};
use subtle::ConditionallySelectable;

use crate::LAMBDA_BYTES;

/// A 128-bit block, represented as a 16-byte array. This is the basic unit of
/// data for the algebraic operations in the protocol.
#[derive(Clone, Copy, Default, PartialEq, Eq, AsRef, AsMut, Deref, Index, IndexMut)]
#[repr(transparent)]
pub struct Block(pub [u8; LAMBDA_BYTES]);

impl Debug for Block {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let hex_str = hex::encode(self.0);
        write!(
            f,
            "Block({}...{})",
            &hex_str[..6],
            &hex_str[hex_str.len() - 6..]
        )
    }
}

impl Block {
    pub fn random<R: RngCore + CryptoRng>(rng: &mut R) -> Self {
        let mut block = [0u8; LAMBDA_BYTES];
        rng.fill_bytes(&mut block);
        Block(block)
    }

    #[inline]
    /// Returns the least significant bit of the block, interpreted as a little-endian u128.
    pub fn lsb(&self) -> u8 {
        // LE layout: byte[0] is the least significant byte of the block,
        // so bit 0 of byte[0] == LSB of the u128 representation.
        self.0[0] & 1
    }

    /// Splits the block into 127 high bits and 1 low bit (the LSB).
    pub fn into_high_low(mut self) -> (Block, u8) {
        let low = self.lsb(); // Get the LSB from byte[0]
        self.0[0] &= 0xFE; // Clear the LSB of byte[0]
        (self, low)
    }

    pub fn from_high_low(mut high: Block, low: u8) -> Self {
        high.0[0] = (high.0[0] & 0xFE) | (low & 1); // Set the LSB of the block
        high
    }
}

impl BitXor<&Block> for Block {
    type Output = Block;

    fn bitxor(mut self, rhs: &Block) -> Self::Output {
        for (a, b) in izip!(&mut self.0, &rhs.0) {
            *a ^= *b;
        }
        self
    }
}

impl BitXorAssign<&Block> for Block {
    fn bitxor_assign(&mut self, rhs: &Block) {
        for (a, b) in izip!(&mut self.0, &rhs.0) {
            *a ^= *b;
        }
    }
}

impl From<u128> for Block {
    fn from(val: u128) -> Self {
        // LE layout: byte[0] = LSB of val, so last_bit() == val & 1 on any platform.
        Block(val.to_le_bytes())
    }
}

impl From<Block> for u128 {
    fn from(block: Block) -> Self {
        u128::from_le_bytes(block.0)
    }
}

impl subtle::ConditionallySelectable for Block {
    fn conditional_select(a: &Self, b: &Self, choice: subtle::Choice) -> Self {
        let (a, b) = (u128::from(*a), u128::from(*b));
        ConditionallySelectable::conditional_select(&a, &b, choice).into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Memory layout (little-endian u128):
    //   last_bit()   = byte[0] & 1  =  bit 0 of the u128  =  LSB of the low u64

    #[test]
    fn u128_round_trip() {
        let values: &[u128] = &[0, 1, u128::MAX, 0xDEAD_BEEF_CAFE_1234_5678_9ABC_DEF0_1234];
        for &v in values {
            assert_eq!(
                u128::from(Block::from(v)),
                v,
                "round-trip failed for {v:#x}"
            );
        }
    }

    #[test]
    fn high_low_round_trip() {
        let block = Block::from(0xDEAD_BEEF_CAFE_1234_5678_9ABC_DEF0_1234);
        let (high, low) = block.into_high_low();
        assert_eq!(
            Block::from_high_low(high, low),
            block,
            "high-low round-trip failed"
        );
    }

    #[test]
    fn last_bit_from_u128() {
        // last_bit() == LSB of the u128 value (LE layout: byte[0] = least significant byte)
        assert_eq!(Block::from(0u128).lsb(), 0);
        assert_eq!(Block::from(1u128).lsb(), 1); // LSB set
        assert_eq!(Block::from(2u128).lsb(), 0); // LSB clear
        assert_eq!(Block::from(u128::MAX).lsb(), 1);
    }

    #[test]
    fn delta_invariant() {
        // Setting byte[0] |= 1 must make last_bit() == 1, as used in keygen
        let mut block = Block::default();
        block[0] |= 1;
        assert_eq!(block.lsb(), 1);
    }
}
