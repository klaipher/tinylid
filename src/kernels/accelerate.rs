//! Matrix multiplies on Accelerate (`accelerate` feature, Apple targets): `cblas_sgemm`, which Apple runs on the CPU's
//! matrix unit (AMX from A13 / M1, SME on M4 / A18 class) where there is one, and on NEON elsewhere. The same
//! `Packed` / `gemm` as the panel kernel in `kernels.rs`, ~15x faster per multiply single-threaded on an M4
//! (98 -> ~1500 GFLOP/s at tinylid's shapes), so a whole pass ~4x. Sums run in a different order than the panel
//! kernel's, so results agree to float rounding, not bit for bit. The host links Accelerate.framework.
#![allow(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    // cblas.h: C = alpha op(A) op(B) + beta C
    fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

const ROW_MAJOR: i32 = 101;
const NO_TRANS: i32 = 111;
const TRANS: i32 = 112;

/// The right-hand matrix as given (no repacking): n x k rows (`from_rows`, PyTorch Linear layout) or k x n
/// (`from_cols`).
pub struct Packed {
    pub n: usize,
    pub k: usize,
    data: Vec<f32>,
    rows: bool, // data is n x k (multiply by its transpose); else k x n
}

impl Packed {
    /// From b (n x k): row j holds the weights of output column j (PyTorch Linear layout).
    pub fn from_rows(b: &[f32], n: usize, k: usize) -> Packed {
        Packed { n, k, data: b[..n * k].to_vec(), rows: true }
    }

    /// From b (k x n), row-major.
    pub fn from_cols(b: &[f32], k: usize, n: usize) -> Packed {
        Packed { n, k, data: b[..k * n].to_vec(), rows: false }
    }
}

/// A matrix dimension as cblas takes it. tinylid's are bounded by the model header (d <= 8192, ffn <= 65536,
/// languages <= 4096) and 30 s of audio (3000 frames); a larger one is a bug.
fn dim(v: usize) -> i32 {
    i32::try_from(v).expect("tinylid: matrix dimension out of range")
}

/// out (m x n) = a (m x k) * B (+ bias per column).
pub fn gemm(a: &[f32], m: usize, b: &Packed, bias: Option<&[f32]>) -> Vec<f32> {
    let (n, k) = (b.n, b.k);
    assert!(a.len() >= m * k);
    let mut out = match bias {
        Some(bias) => {
            let bias = &bias[..n];
            let mut out = Vec::with_capacity(m * n);
            for _ in 0..m {
                out.extend_from_slice(bias);
            }
            out
        }
        None => vec![0.0; m * n],
    };
    if m == 0 || n == 0 || k == 0 {
        return out;
    }
    let (trans_b, ldb) = if b.rows { (TRANS, k) } else { (NO_TRANS, n) };
    let beta = if bias.is_some() { 1.0 } else { 0.0 };
    // SAFETY: a holds m x k values (asserted), b.data n x k or k x n (its constructors), out m x n; cblas reads and
    // writes only those (lda = k, ldb as the layout, ldc = n), and every dimension is at least 1.
    unsafe {
        cblas_sgemm(ROW_MAJOR, NO_TRANS, trans_b, dim(m), dim(n), dim(k), 1.0, a.as_ptr(), dim(k), b.data.as_ptr(), dim(ldb), beta, out.as_mut_ptr(), dim(n));
    }
    out
}
