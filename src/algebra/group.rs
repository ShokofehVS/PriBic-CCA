use std::sync::OnceLock;

use itertools::izip;
use subtle::ConditionallySelectable;

use crate::{
    LAMBDA_BYTES,
    algebra::{block::Block, hasher::AesHash},
};

pub trait Group:
    Copy
    + Clone
    + std::fmt::Debug
    + PartialEq
    + num_traits::ops::wrapping::WrappingAdd
    + num_traits::ops::wrapping::WrappingSub
    + num_traits::ops::wrapping::WrappingNeg
    + num_traits::ops::bytes::FromBytes
    + ConditionallySelectable
    + num_traits::identities::ConstZero
    + num_traits::identities::ConstOne
{
    /// Takes an arbitrary byte slice and produces a group element according to its length:
    /// - If bytes.len() == <Self as FromBytes>::BYTES, it just casts it.
    /// - If bytes.len() < <Self as FromBytes>::BYTES, it expands the bytes (zero-padded to one
    ///   block) with the fixed-key hash H_ccr(x ⊕ j) for blocks j = 0, 1, ...
    /// - If bytes.len() > <Self as FromBytes>::BYTES, it XORs the bytes together
    ///   in chunks of the required length until it gets a single chunk of the required length.
    fn from_uniform_bytes(bytes: &[u8]) -> Self;
}

impl<const N: usize, T> Group for T
where
    T: Copy
        + Clone
        + std::fmt::Debug
        + PartialEq
        + num_traits::ops::wrapping::WrappingAdd
        + num_traits::ops::wrapping::WrappingSub
        + num_traits::ops::wrapping::WrappingNeg
        + num_traits::ops::bytes::FromBytes<Bytes = [u8; N]>
        + ConditionallySelectable
        + num_traits::identities::ConstZero
        + num_traits::identities::ConstOne,
{
    fn from_uniform_bytes(bytes: &[u8]) -> Self {
        let bytes = match bytes.len().cmp(&N) {
            std::cmp::Ordering::Equal => bytes.try_into().unwrap(),
            std::cmp::Ordering::Less => {
                let prg = prg();
                let mut seed = Block::default();
                seed[..bytes.len().min(LAMBDA_BYTES)]
                    .copy_from_slice(&bytes[..bytes.len().min(LAMBDA_BYTES)]);
                let mut expanded = [0u8; N];
                for (j, chunk) in expanded.chunks_mut(LAMBDA_BYTES).enumerate() {
                    let block = prg.h_ccr(seed ^ &Block::from(j as u128));
                    chunk.copy_from_slice(&block[..chunk.len()]);
                }
                expanded
            }
            std::cmp::Ordering::Greater => {
                let mut result = [0u8; N];
                for chunk in bytes.chunks(N) {
                    for (r, &b) in izip!(result.iter_mut(), chunk) {
                        *r ^= b;
                    }
                }
                result
            }
        };
        Self::from_le_bytes(&bytes)
    }
}

/// The fixed-key hash that expands short inputs.
fn prg() -> &'static AesHash {
    static PRG: OnceLock<AesHash> = OnceLock::new();
    PRG.get_or_init(|| AesHash::new(&[0u8; LAMBDA_BYTES]))
}

/// [`Group::from_uniform_bytes`] of every block, expanding all of them with one batch of AES calls.
pub fn uniform_many<G: Group>(xs: &[Block]) -> Vec<G> {
    let n = size_of::<G>();
    if n <= LAMBDA_BYTES {
        return xs.iter().map(|x| G::from_uniform_bytes(x.as_ref())).collect();
    }
    let c = n.div_ceil(LAMBDA_BYTES);
    let mut buf: Vec<Block> = xs
        .iter()
        .flat_map(|x| (0..c).map(move |j| *x ^ &Block::from(j as u128)))
        .collect();
    prg().h_ccr_many(&mut buf);
    buf.chunks(c)
        .map(|ch| G::from_uniform_bytes(&ch.iter().flat_map(|b| b.0).take(n).collect::<Vec<_>>()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_input_is_expanded_not_padded() {
        let x = <u128 as Group>::from_uniform_bytes(&[7u8; 8]);
        assert_ne!(x >> 64, 0, "upper bytes must not be zero padding");
        assert_eq!(x, <u128 as Group>::from_uniform_bytes(&[7u8; 8]));
        assert_ne!(x, <u128 as Group>::from_uniform_bytes(&[8u8; 8]));
    }

    #[test]
    fn batched_expansion_matches() {
        type P = crate::ring::P4x128;
        let xs: Vec<Block> = (0..5u128).map(|i| Block::from(i * 0x1234_5678_9abc)).collect();
        let one: Vec<P> = xs.iter().map(|x| P::from_uniform_bytes(x.as_ref())).collect();
        assert_eq!(uniform_many::<P>(&xs), one);
    }
}
