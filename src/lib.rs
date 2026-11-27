//! PriBic-CCA: the Cheng and Church biclustering algorithm over three-party replicated secret
//! sharing, with DCF-based comparisons and an optional malicious variant with MAC tags.

pub mod algebra {
    pub mod block;
    pub mod group;
    pub mod hasher;
}
pub mod cca;
pub mod dealer;
pub mod fss;
pub mod mpc;
pub mod net;
pub mod ring;

pub mod utils {
    pub type Result<T> = std::result::Result<T, String>;
}

const LAMBDA_BYTES: usize = 16;
