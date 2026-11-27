use aes::{
    Aes128Enc,
    cipher::{BlockEncrypt, KeyInit},
};
use itertools::izip;

use crate::{LAMBDA_BYTES, algebra::block::Block};

pub struct AesHash {
    permutation: Aes128Enc,
}

impl AesHash {
    pub fn new(key: &[u8; LAMBDA_BYTES]) -> Self {
        Self {
            permutation: Aes128Enc::new(key.into()),
        }
    }

    /// A linear orthomorphism for 2^128 elements defined in "Minimizing the
    /// Two-Round Even-Mansour Cipher" by Chen et al.
    ///
    /// σ(x) = (x_0 ⊕ x_{n-1}, x_1 ⊕ x_{n-2}, ..., x_{n/2-1} ⊕ x_{n/2+1}, x_{x_0}, x_{1}, ..., x_{n/2-1})
    pub fn linear_orthomorphism(x: impl AsRef<[u8; LAMBDA_BYTES]>) -> Block {
        let x = x.as_ref();
        let mut res = Block::default();
        for i in 0..LAMBDA_BYTES / 2 {
            res[i] = x[i] ^ x[LAMBDA_BYTES - i - 1];
            res[LAMBDA_BYTES - i - 1] = x[i];
        }
        res
    }

    /// Compute a Circular Correlation Robust hash from
    /// Guo et al. "Efficient and Secure Multiparty Computation
    /// from Fixed-Key Ciphers"
    ///
    ///   H_ccr(x) =π(σ(x)) ^ σ(x)
    pub fn h_ccr(&self, x: impl AsRef<[u8; LAMBDA_BYTES]>) -> Block {
        let orth: Block = Self::linear_orthomorphism(x);
        let mut res = orth;
        self.permutation.encrypt_block(res.as_mut().into());
        res ^= &orth;
        res
    }

    /// [`Self::h_ccr`] of every block, in place, with pipelined AES.
    pub fn h_ccr_many(&self, xs: &mut [Block]) {
        for x in xs {
            *x = self.h_ccr(*x);
        }
    }

    /// Compute a Tweakable Circular Correlation Robust hash from
    /// Guo et al. "Efficient and Secure Multiparty Computation
    /// from Fixed-Key Ciphers"
    ///
    ///  H_tccr(x, i) = π(π(x) ^ i) ^ π(x)
    pub fn h_tccr(&self, x: impl AsRef<[u8; LAMBDA_BYTES]>, i: &[u8]) -> [u8; LAMBDA_BYTES] {
        let mut x = *x.as_ref();
        self.permutation.encrypt_block(&mut x.into());
        izip!(&mut x, i).for_each(|(x_j, i_j)| {
            *x_j ^= *i_j;
        });

        let mut res = x;
        self.permutation.encrypt_block(&mut res.into());
        izip!(&mut res, &x).for_each(|(d, x_j)| {
            *d ^= *x_j;
        });
        res
    }
}

#[cfg(test)]
mod tests {
    use rand09::{RngCore, SeedableRng, rngs::StdRng};

    use super::*;

    #[test]
    fn test_aes_hash() {
        let mut key = [0u8; LAMBDA_BYTES];
        let mut rng = StdRng::from_seed(*b"To test or to test, no question.");
        rng.fill_bytes(&mut key);

        let hasher = AesHash::new(&key);
        let input = Block::default();
        let hash = hasher.h_ccr(input);
        assert_ne!(
            hash,
            Block::default(),
            "Hash of zero input should not be zero"
        );

        let input2 = Block::from(42u128);
        let hash2 = hasher.h_ccr(input2);
        assert_ne!(hash, hash2, "Hash should differ for different inputs");
        let hash2_bis = hasher.h_ccr(input2);
        assert_eq!(hash2, hash2_bis, "Hash should be deterministic");
    }
}
