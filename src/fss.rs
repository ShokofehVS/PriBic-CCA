use bitvec::{order::Msb0, view::BitViewSized};
use itertools::izip;
use log::debug;
use rand09::{CryptoRng, RngCore, SeedableRng, rngs::StdRng};
use subtle::{Choice, ConditionallySelectable};

use crate::{
    algebra::{block::Block, group::Group, hasher::AesHash},
    utils::Result,
};

/// Common trait for Function Secret Sharing (FSS) schemes.
///
/// An FSS scheme allows two parties to hold keys such that evaluating on any input produces
/// additive shares of a structured function's output.
pub trait Fss<G: Group> {
    type Key: Clone;

    /// Generate a pair of evaluation keys for the function specified by `(alpha, beta)`.
    fn keygen(&self, alpha: impl BitViewSized, beta: G) -> Result<(Self::Key, Self::Key)>;

    /// Evaluate the function at `x` using party-`b`'s key, returning their output share.
    fn eval(&self, b: u8, key: Self::Key, x: impl BitViewSized) -> Result<G>;
}

#[derive(Clone, Copy, Debug)]
pub struct CwLast {
    pub hcw: Block,
    pub lcw0: u8,
    pub lcw1: u8,
}

pub type DpfKeys<G> = (DpfKey<G>, DpfKey<G>);

#[derive(Clone, Debug)]
pub struct DpfKey<G: Group> {
    pub st_0: Block,
    pub cws: Vec<Block>,
    pub cw_n: CwLast,
    pub cw_last: G,
}

#[derive(Clone, Debug)]
pub struct DcfKey<G: Group> {
    pub dpf_key: DpfKey<G>,
    pub vcws: Vec<G>,
}

/// A distributed comparison function (DCF) implementation based on the DPF construction.
/// This allows two parties to hold keys that can be evaluated on a common input x, such
/// that the sum of their outputs is 0 if x <= α and β otherwise.
///
/// Composed of two algorithms:
/// - Gen(1^λ, (α, β, n, G)) → (k₀, k₁): takes a comparison function specification and produces two keys.
/// - Eval(b, k_b, x) → y_b: takes a party bit b, a key k_b, and an input x, and produces a share of the output y_b.
///
#[derive(Clone, Copy, Debug)]
pub struct Dcf {
    pub dpf: Dpf,
}

impl Dcf {
    pub fn new(session_id: Block) -> Self {
        let dpf = Dpf::new(session_id);
        Self { dpf }
    }

    pub fn random<R: RngCore + CryptoRng>(rng: &mut R) -> Self {
        let dpf = Dpf::random(rng);
        Self { dpf }
    }
}

impl<G: Group> Fss<G> for Dcf {
    type Key = DcfKey<G>;

    /// Gen(1^λ, (α, β, n, G)) → (k₀, k₁) --- Generate a pair of evaluation keys for the function
    /// specified by (α, β): the function is f(x) = β if x < α and f(x) = 0 if x ≥ α.
    fn keygen(&self, alpha: impl BitViewSized, beta: G) -> Result<(DcfKey<G>, DcfKey<G>)> {
        self.keygen_from(alpha, beta, &mut StdRng::from_os_rng())
    }

    /// Eval(b, k_b, x) → y_b --- Evaluate the function at x using party-b's key, returning their
    /// output share y_b. The output shares y₀ and y₁ satisfy y₀ + y₁ = β if x < α and
    /// y₀ + y₁ = 0 if x ≥ α.
    fn eval(&self, b: u8, k_b: DcfKey<G>, x: impl BitViewSized) -> Result<G> {
        // 1. Parse k_b = (k_b′ , {VCWᵢ}ᵢ∈[1,n]).  Let V_b⁰ := 0 ∈ G.
        let DcfKey { dpf_key, vcws } = k_b;

        // Validate early: the key must contain exactly n VCWs (one per DPF eval step).
        let n_steps = dpf_key.cws.len() + 1;
        if vcws.len() != n_steps {
            return Err(format!(
                "DCF VCW count: expected {n_steps}, got {}",
                vcws.len()
            ));
        }
        let mut vcws = vcws.into_iter();

        let two = &Block::from(2u128);
        // 3. For i ∈ [1, n] do:
        let mut v_i_b_prev: G = G::zero(); // Tracks Vᵢ₋₁_b across the loop; initialised to V_b⁰ = 0
        let dcf_eval_iter_fn = |st_in1_b: Block, hasher: &AesHash| -> Result<()> {
            // 4. vᵢ,b := H_s(sᵢ₋₁ ∥ tᵢ₋₁,b ⊕ 2)
            let mut v_i_b = G::from_uniform_bytes(hasher.h_ccr(st_in1_b ^ two).as_ref());
            // 5. Vᵢ,b := Vᵢ,b₋₁ + (−1)ᵇ · (Convert_G(vᵢ,b) + <tᵢ₋₁>_b · VCWᵢ)
            let vcw_i = vcws.next().expect("VCW count validated above");
            v_i_b.conditional_assign(&(v_i_b.wrapping_add(&vcw_i)), Choice::from(st_in1_b.lsb()));
            v_i_b.conditional_assign(&(v_i_b.wrapping_neg()), Choice::from(b));
            let v_i_b = v_i_b.wrapping_add(&v_i_b_prev);
            v_i_b_prev = v_i_b;
            Ok(())
        };

        // 2. Run y_b′ := DPF.Eval(b, k_b′, x)
        let y_b = self.dpf.eval_with(b, dpf_key, x, dcf_eval_iter_fn)?;

        // 6. Return y_b := y_b′ + V_bₙ.
        Ok(y_b.wrapping_add(&v_i_b_prev))
    }
}

impl Dcf {
    /// Like [`Fss::keygen`], drawing the key randomness from `rng`.
    pub fn keygen_from<G: Group>(
        &self,
        alpha: impl BitViewSized,
        beta: G,
        rng: &mut (impl RngCore + CryptoRng),
    ) -> Result<(DcfKey<G>, DcfKey<G>)> {
        // 1. Parse α = α₁…αₙ ∈ {0,1}ⁿ and β ∈ G.
        let alpha_bits = alpha.view_bits::<Msb0>();
        let alpha_n: Choice = (*alpha_bits
            .last()
            .ok_or_else(|| "alpha cannot be empty".to_string())?
            as u8)
            .into();

        // 3. For i ∈ [1, n] do:
        let two = &Block::from(2u128);
        let mut alpha_in1 = 0u8; // Tracks αᵢ₋₁ across the loop; initialised to α₀ = 0
        let mut keygen_error: Option<String> = None;
        let dcf_keygen_iter_fn = |st0_in1: Block, st1_in1: Block, alpha_i: u8, h: &AesHash| {
            // 4. <vᵢ>₀ := H_s(<sᵢ₋₁∥tᵢ₋₁>₀ ⊕ 2)
            let v_i_0 = G::from_uniform_bytes(h.h_ccr(st0_in1 ^ two).as_ref());
            // 5. <vᵢ>₁ := H_s(<sᵢ₋₁∥tᵢ₋₁>₁ ⊕ 2)
            let v_i_1 = G::from_uniform_bytes(h.h_ccr(st1_in1 ^ two).as_ref());
            // 6. VCWᵢ := (<tᵢ₋₁>₀ − <tᵢ₋₁>₁) · (Convert_G(<vᵢ>₁) − Convert_G(<vᵢ>₀) + (αᵢ − αᵢ₋₁) · β)
            //   βᵢ = |  0 if αᵢ=αᵢ₋₁
            //        |  β if αᵢ=1 ∧ αᵢ₋₁=0
            //        | −β if αᵢ=0 ∧ αᵢ₋₁=1
            let pos = alpha_i & (alpha_in1 ^ 1);
            let neg = (alpha_i ^ 1) & alpha_in1;
            let mut beta_i = G::conditional_select(&G::zero(), &beta, Choice::from(pos));
            beta_i = G::conditional_select(&beta_i, &beta.wrapping_neg(), Choice::from(neg));
            let mut vcw_i = v_i_1.wrapping_sub(&v_i_0).wrapping_add(&beta_i);

            let (t_i_0, t_i_1) = (st0_in1.lsb(), st1_in1.lsb());
            if t_i_0 == t_i_1 {
                keygen_error = Some("DCF state: control bits t_i_0 == t_i_1".to_string());
            }
            vcw_i.conditional_assign(&(vcw_i.wrapping_neg()), Choice::from(t_i_1));
            alpha_in1 = alpha_i;
            vcw_i
        };

        // 2. Run (k₀′, k₁′) ← DPF.Gen(1^λ, (α, −αₙ·β, n, G))
        let beta_dpf = G::conditional_select(&G::zero(), &(beta.wrapping_neg()), alpha_n);
        let ((k0_dpf, k1_dpf), vcws) =
            self.dpf
                .keygen_with(alpha, beta_dpf, dcf_keygen_iter_fn, rng)?;
        if let Some(e) = keygen_error {
            return Err(e);
        }

        let k0 = DcfKey {
            dpf_key: k0_dpf,
            vcws: vcws.clone(),
        };
        let k1 = DcfKey {
            dpf_key: k1_dpf,
            vcws,
        };
        Ok((k0, k1))
    }
}

impl<G: Group> Fss<G> for Dpf {
    type Key = DpfKey<G>;

    fn keygen(&self, alpha: impl BitViewSized, beta: G) -> Result<(Self::Key, Self::Key)> {
        self.keygen_from(alpha, beta, &mut StdRng::from_os_rng())
    }

    fn eval(&self, b: u8, key: Self::Key, x: impl BitViewSized) -> Result<G> {
        self.eval_with(b, key, x, |_, _| Ok(()))
    }
}

/// A distributed point function (DPF) implementation. This allows two parties to
///  hold keys that can be evaluated on a common input x, such that the sum of
/// their outputs is β if x == α and 0 otherwise. Composed of two algorithms:
/// - Gen(1^λ, (α, β, n, G)) → (k₀, k₁): takes a point function specification and produces two keys.
/// - Eval(b, k_b, x) → y_b: takes a party bit b, a key k_b, and an input x, and produces a share of the output y_b.
#[derive(Clone, Copy, Debug)]
pub struct Dpf {
    pub session_id: Block,
}

impl Dpf {
    pub fn new(session_id: Block) -> Self {
        Self { session_id }
    }

    pub fn random<R: RngCore + CryptoRng>(rng: &mut R) -> Self {
        let session_id = Block::random(rng);
        Self { session_id }
    }

    /// Like [`Fss::keygen`], drawing the key randomness from `rng`.
    pub fn keygen_from<G: Group>(
        &self,
        alpha: impl BitViewSized,
        beta: G,
        rng: &mut (impl RngCore + CryptoRng),
    ) -> Result<DpfKeys<G>> {
        let (keys, _) = self.keygen_with(alpha, beta, |_, _, _, _| G::zero(), rng)?;
        Ok(keys)
    }

    pub(crate) fn keygen_with<G: Group>(
        &self,
        alpha: impl BitViewSized,
        beta: G,
        mut dcf_keygen_iter_fn: impl FnMut(Block, Block, u8, &AesHash) -> G,
        rng: &mut (impl RngCore + CryptoRng),
    ) -> Result<(DpfKeys<G>, Vec<G>)> {
        // H_s : 𝔽₂^λ → 𝔽₂^λ
        let hasher = AesHash::new(&self.session_id.0);

        // 1. Parse α = α₁…αₙ ∈ {0,1}ⁿ and β ∈ G
        let mut alpha_bits = alpha.view_bits::<Msb0>().into_iter();
        let n = alpha_bits.len();

        // 2. Sample Δ ← {0,1}^λ such that lsb(Δ) = 1
        let mut delta = Block::random(rng);
        delta[0] |= 1u8; // LE layout: byte[0] = LSB, ensures last_bit() == 1

        // 3. Sample <s₀∥t₀>₀  ← {0,1}^λ and set <s₀∥t₀>₁ = <s₀∥t₀>₀ ⊕ Δ
        let mut st_0 = Block::random(rng);
        let mut st_1 = st_0 ^ &delta;
        let (st0_0, st0_1) = (st_0, st_1);

        // 4. For i ∈ [1, n−1] do:
        let mut alpha_last = 0u8; // Tracks αᵢ₋₁ across the loop; initialised to α₀ = 0
        let (cws, mut vcws): (Vec<Block>, Vec<G>) = izip!(&mut alpha_bits)
            .take(n - 1)
            .map(|alpha_i| {
                let alpha_i = *alpha_i as u8;

                // DCF: call dcf_keygen_iter_fn to compute VCWᵢ
                let vcw_i = dcf_keygen_iter_fn(st_0, st_1, alpha_i, &hasher);

                // 5. CWᵢ ← H_s(<sᵢ₋₁∥tᵢ₋₁>₀) ⊕ H_s(<sᵢ₋₁∥tᵢ₋₁>₁) ⊕ ~αᵢ · Δ
                let h_i_0 = hasher.h_ccr(st_0);
                let h_i_1 = hasher.h_ccr(st_1);
                let mut cw_i = h_i_0 ^ &h_i_1;
                cw_i.conditional_assign(&(cw_i ^ &delta), Choice::from(1 - alpha_i));

                // 6. <sᵢ∥tᵢ>₀ ← H_s(<sᵢ₋₁∥tᵢ₋₁>₀) ⊕ αᵢ · (<sᵢ₋₁∥tᵢ₋₁>₀) ⊕ (<tᵢ₋₁>₀ · CWᵢ)
                let (t_in1_0, t_in1_1) = (st_0.lsb(), st_1.lsb());
                st_0 = Block::conditional_select(&h_i_0, &(h_i_0 ^ &st_0), Choice::from(alpha_i));
                st_0.conditional_assign(&(st_0 ^ &cw_i), Choice::from(t_in1_0));

                // 7. <sᵢ∥tᵢ>₁ ← H_s(<sᵢ₋₁∥tᵢ₋₁>₁) ⊕ αᵢ · (<sᵢ₋₁∥tᵢ₋₁>₁) ⊕ (<tᵢ₋₁>₁ · CWᵢ)
                st_1 = Block::conditional_select(&h_i_1, &(h_i_1 ^ &st_1), Choice::from(alpha_i));
                st_1.conditional_assign(&(st_1 ^ &cw_i), Choice::from(t_in1_1));
                let (t_0, t_1) = (st_0.lsb(), st_1.lsb());
                debug!("keygen loop: α_i={alpha_i:?} t0={t_0} t1={t_1} st0={st_0:?} st1={st_1:?}");

                alpha_last = alpha_i; // Capture the last αᵢ processed (= αₙ₋₁ after the loop)
                (cw_i, vcw_i)
            })
            .unzip();

        // 8. <high^σ∥low^σ>₀ ← H_s(<sₙ₋₁∥tₙ₋₁>₀ ⊕ σ) for σ ∈ {0,1}
        let one = &Block::from(1u128);
        let (h0_0, l0_0): (Block, u8) = hasher.h_ccr(st_0).into_high_low();
        let (h1_0, l1_0): (Block, u8) = hasher.h_ccr(st_0 ^ one).into_high_low();
        debug!("keygen step8: st_0 t={} st_1 t={}", st_0.lsb(), st_1.lsb());
        debug!("keygen step8: (h|l)_0={h0_0:?}|{l0_0:#x} | (h|l)_1={h1_0:?}|{l1_0:#x}");
        // 9. <high^σ∥low^σ>₁ ← H_s(<sₙ₋₁∥tₙ₋₁>₁ ⊕ σ) for σ ∈ {0,1}
        let (h0_1, l0_1): (Block, u8) = hasher.h_ccr(st_1).into_high_low();
        let (h1_1, l1_1): (Block, u8) = hasher.h_ccr(st_1 ^ one).into_high_low();
        debug!("keygen step9: (h0_1={h0_1:?} l0_1={l0_1:#x} | h1_1={h1_1:?} l1_1={l1_1:#x})");

        // 10. HCW ← high^(~αₙ)₀ ⊕ high^(~αₙ)₁
        let alpha_n = *alpha_bits.next().unwrap() as u8;
        // DCF: compute VCWₙ — the nth correction word, using stₙ₋₁ = (st_0, st_1) and αₙ₋₁, αₙ
        vcws.push(dcf_keygen_iter_fn(st_0, st_1, alpha_n, &hasher));
        let hcw =
            Block::conditional_select(&(h1_0 ^ &h1_1), &(h0_0 ^ &h0_1), Choice::from(alpha_n));

        // 11. LCW⁰ ← low⁰₀ ⊕ low⁰₁ ⊕ ~αₙ
        //     LCW¹ ← low¹₀ ⊕ low¹₁ ⊕ αₙ
        let lcw0 = l0_0 ^ l0_1 ^ (1 - alpha_n);
        let lcw1 = l1_0 ^ l1_1 ^ alpha_n;

        debug!("keygen step10-11: alpha_n={alpha_n} (hcw|lcw0|lcw1)={hcw:?}|{lcw0:#x}|{lcw1:#x}");

        // 12. CWₙ ← (HCW ∥ LCW⁰ ∥ LCW¹)
        let cw_n = CwLast { hcw, lcw0, lcw1 };

        // 13.  <sₙ∥tₙ>₀ ← <high^{αₙ}∥low^{αₙ}>₀ ⊕ (<tₙ₋₁>₀ · <HCW ∥ LCW^{αₙ}>)
        let lcw = u8::conditional_select(&lcw0, &lcw1, Choice::from(alpha_n));
        let hcw_lcw = Block::from_high_low(hcw, lcw);
        let (t_n_minus_1_0, t_n_minus_1_1) = (st_0.lsb(), st_1.lsb());
        st_0 = Block::conditional_select(
            &Block::from_high_low(h0_0, l0_0),
            &Block::from_high_low(h1_0, l1_0),
            Choice::from(alpha_n),
        );
        st_0.conditional_assign(&(st_0 ^ &hcw_lcw), Choice::from(t_n_minus_1_0));

        // 14. <sₙ∥tₙ>₁ ← <high^{αₙ}∥low^{αₙ}>₁ ⊕ (<tₙ₋₁>₁ · <HCW ∥ LCW^{αₙ}>)
        st_1 = Block::conditional_select(
            &Block::from_high_low(h0_1, l0_1),
            &Block::from_high_low(h1_1, l1_1),
            Choice::from(alpha_n),
        );
        st_1.conditional_assign(&(st_1 ^ &hcw_lcw), Choice::from(t_n_minus_1_1));
        let (t_n_0, t_n_1) = (st_0.lsb(), st_1.lsb());
        debug!("keygen step13-14: st_0={st_0:?} t={t_n_0}  | st_1={st_1:?} t={t_n_1}",);

        // 15. CWₙ₊₁ ← (<tₙ>₀ − <tₙ>₁) · (Convert_G(<sₙ>₁) − Convert_G(<sₙ>₀) + β)
        if t_n_0 == t_n_1 {
            return Err("DPF state: control bits t_n_0 == t_n_1".to_string());
        }
        let g_s_n_0 = G::from_uniform_bytes(st_0.as_ref());
        let g_s_n_1 = G::from_uniform_bytes(st_1.as_ref());
        let mut cw_last = g_s_n_1.wrapping_sub(&g_s_n_0).wrapping_add(&beta);
        cw_last.conditional_assign(&cw_last.wrapping_neg(), Choice::from(t_n_1));

        // 16. k_b ← (<s₀∥t₀>_b , {CWᵢ}ᵢ∈[1,n+1]) for b ∈ {0,1}
        let k0 = DpfKey {
            st_0: st0_0,
            cws: cws.clone(),
            cw_n,
            cw_last,
        };
        let k1 = DpfKey {
            st_0: st0_1,
            cws,
            cw_n,
            cw_last,
        };

        Ok(((k0, k1), vcws))
    }

    fn eval_with<G: Group>(
        &self,
        b: u8,
        k_b: DpfKey<G>,
        x: impl BitViewSized,
        mut dcf_eval_iter_fn: impl FnMut(Block, &AesHash) -> Result<()>,
    ) -> Result<G> {
        if b > 1 {
            return Err("party bit must be 0 or 1".to_string());
        }
        // H_s : 𝔽₂^λ → 𝔽₂^λ
        let hasher = AesHash::new(&self.session_id.0);

        // 1. Parse k_b = (<s₀∥t₀>_b , {CWᵢ}ᵢ∈[1,n+1]),
        //          CWₙ = (HCW ∥ LCW⁰ ∥ LCW¹),
        //          x = x₁…xₙ ∈ {0,1}ⁿ.
        let DpfKey {
            st_0: mut st_b,
            cws,
            cw_n: CwLast { hcw, lcw0, lcw1 },
            cw_last,
        } = k_b;
        let mut x_bits = x.view_bits::<Msb0>().into_iter();
        let (n, dpf_key_len) = (x_bits.len(), cws.len() + 1);
        if n != dpf_key_len {
            return Err(format!("input length ({n}) != key length ({dpf_key_len})"));
        }

        // 2. For i ∈ [1, n] do:
        izip!((&mut x_bits), &cws)
            .take(n - 1)
            .try_for_each(|(x_i, cw_i)| {
                // DCF.eval 3-4: dcf_eval_iter_fn to compute V_bᵢ and update state accordingly.
                dcf_eval_iter_fn(st_b, &hasher)?;

                // 3. <sᵢ∥tᵢ>_b ← H_s(<sᵢ₋₁∥tᵢ₋₁>_b) ⊕ xᵢ · <sᵢ₋₁∥tᵢ₋₁>_b ⊕ <tᵢ₋₁>b · CWᵢ
                let (x_i, t_in1) = (*x_i as u8, st_b.lsb());
                let h_s_in1 = hasher.h_ccr(st_b);
                st_b = Block::conditional_select(&h_s_in1, &(h_s_in1 ^ &st_b), Choice::from(x_i));
                st_b.conditional_assign(&(st_b ^ cw_i), Choice::from(t_in1));
                let t_i = st_b.lsb();
                debug!("eval(b={b}) loop: x_i={x_i:?} t_in1={t_in1} -> st_b={st_b:?} t_i={t_i}",);
                Ok::<(), String>(())
            })?;

        // DCF: compute V_bₙ — the nth accumulation step, using stₙ₋₁ = st_b
        dcf_eval_iter_fn(st_b, &hasher)?;

        // 4. <high ∥ low> ← H_s(<sₙ₋₁ ∥ tₙ₋₁>_b ⊕ xₙ)
        let (x_n, t_n_minus_1) = (*x_bits.next().unwrap() as u128, st_b.lsb());
        let (high, low): (Block, u8) = hasher.h_ccr(st_b ^ &Block::from(x_n)).into_high_low();
        debug!("eval(b={b}) step4: st_b={st_b:?} t_n-1={t_n_minus_1} x_n={x_n:?}",);
        debug!("eval(b={b}) step4: hash into_high_low -> high={high:?} low={low}");

        // 5. <sₙ∥tₙ>_b ← <high ∥ low> ⊕ (<tₙ₋₁>_b · <HCW ∥ LCW^{xₙ}>)
        let lcw_xn = u8::conditional_select(&lcw0, &lcw1, Choice::from(x_n as u8));
        let hcw_lcw = Block::from_high_low(hcw, lcw_xn);
        let mut st_n = Block::from_high_low(high, low);
        st_n.conditional_assign(&(st_n ^ &hcw_lcw), Choice::from(t_n_minus_1));
        debug!("eval(b={b}) step5: t_n-1={t_n_minus_1} cw_n.hcw={hcw:?} lcw_xn={lcw_xn}",);

        // 6. y_b := (−1)ᵇ · (Convert_G(sₙ) + <tₙ>b · CWₙ₊₁)
        let t_n = st_n.lsb();
        let mut y_b = G::from_uniform_bytes(st_n.as_ref());
        y_b.conditional_assign(&(y_b.wrapping_add(&cw_last)), Choice::from(t_n));
        y_b.conditional_assign(&(y_b.wrapping_neg()), Choice::from(b));
        debug!("eval(b={b}) step6: st_n={st_n:?} t_n={t_n} cw_last={cw_last:?}");
        debug!("eval(b={b}) step6 result: y_b={y_b:?}");
        Ok(y_b)
    }
}

#[cfg(test)]
mod tests {
    use core::panic;

    use super::*;

    #[test]
    fn dcf_basic_i32() {
        let mut rng = StdRng::from_seed(*b"The grey rain-curtain of this wo");
        for i in 0..1 {
            let alpha = rng.next_u32();
            let beta = rng.next_u32();

            let dcf = Dcf::random(&mut rng);

            let (k0, k1) = match dcf.keygen(alpha, beta) {
                Ok(keys) => keys,
                Err(e) => {
                    panic!("DCF {i} keygen failed: {e}");
                }
            };

            // x < α ---> y == β
            for _ in 0..10 {
                let x = rng.next_u32() % alpha.max(1); // x in [0, alpha)
                let y0 = dcf.eval(0, k0.clone(), x).expect("DCF eval0 failed");
                let y1 = dcf.eval(1, k1.clone(), x).expect("DCF eval1 failed");
                let y = y0.wrapping_add(y1);
                println!("DCF {i}: x={x} <= α={alpha}: y0+y1={y:?} β={beta:?}",);
                assert_eq!(y, beta, "DCF {i}: x={x} < α={alpha}: y={y:?} != β={beta:?}",);
            }

            // x == α ---> y == 0
            let y0 = dcf.eval(0, k0.clone(), alpha).expect("DCF eval0 failed");
            let y1 = dcf.eval(1, k1.clone(), alpha).expect("DCF eval1 failed");
            let y = y0.wrapping_add(y1);
            println!("DCF {i}: x={alpha} == α={alpha}: y0+y1={y:?} β={beta:?}",);
            assert_eq!(y, 0, "DCF {i}: x={alpha} == α={alpha}: y={y:?} != 0",);

            // x > α ---> y == 0
            for _ in 0..10 {
                let x = alpha.saturating_add(rng.next_u32() % (u32::MAX - alpha).max(1));
                let y0 = dcf.eval(0, k0.clone(), x).expect("DCF eval0 failed");
                let y1 = dcf.eval(1, k1.clone(), x).expect("DCF eval1 failed");
                let y = y0.wrapping_add(y1);
                println!("DCF {i}: x={x} > α={alpha}: y0+y1={y:?} β={beta:?}",);
                assert_eq!(y, 0, "DCF {i}: x={x} > α={alpha}: y={y:?} != 0",);
            }
        }
    }

    #[test]
    fn dpf_basic_i32() {
        // // set log to debug with an en variable
        // unsafe {
        //     std::env::set_var("RUST_LOG", "debug");
        // }

        // initialize logging
        let _ = env_logger::try_init();
        let mut rng = StdRng::from_seed(*b"Today is not that day. For Frodo");
        for i in 0..100 {
            let alpha = rng.next_u32();
            let beta = rng.next_u32();

            let dpf = Dpf::random(&mut rng);

            let (k0, k1) = match dpf.keygen(alpha, beta) {
                Ok(keys) => keys,
                Err(e) => {
                    panic!("DPF {i} keygen failed: {e}");
                }
            };

            // Test with the correct alpha. The result should reconstruct to β.
            let y0 = dpf.eval(0, k0.clone(), alpha).expect("DPF eval0 failed");
            let y1 = dpf.eval(1, k1.clone(), alpha).expect("DPF eval1 failed");
            let y = y0.wrapping_add(y1);
            assert_eq!(
                y, beta,
                "DPF {i} failed: y={y:?} != β={beta:?} for correct alpha={alpha}",
            );

            // Test with any other value. The result should reconstruct to 0.
            for _ in 0..10 {
                let x = rng.next_u32();
                if x == alpha {
                    continue; // Skip the correct alpha
                }
                let y0 = dpf.eval(0, k0.clone(), x).expect("DPF eval0 failed");
                let y1 = dpf.eval(1, k1.clone(), x).expect("DPF eval1 failed");
                let y = y0.wrapping_add(y1);
                assert_eq!(
                    y, 0,
                    "DPF {i} failed: y={y:?} != 0 for incorrect x={x} != alpha={alpha}",
                );
            }
        }
    }
}
