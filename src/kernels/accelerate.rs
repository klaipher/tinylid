//! Matrix multiplies on Accelerate (`accelerate` feature, Apple targets): `cblas_sgemm`, which Apple runs on the CPU's
//! matrix unit (AMX from A13 / M1, SME on M4 / A18 class) where there is one, and on NEON elsewhere. 4-bit weights are
//! widened to f32 for each product, into a buffer the next one reuses. Sums run in a different order than the panel
//! kernel's (`float.rs`), so results agree to float rounding, not bit for bit. The host links Accelerate.framework.
#![allow(unsafe_code)]

use super::{Codes, part_of, softmax_inplace};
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

/// A matrix dimension as cblas takes it. tinylid's are bounded by the model header (d <= 8192, ffn <= 65536,
/// languages <= 4096) and 30 s of audio (3000 frames); a larger one is a bug.
fn dim(v: usize) -> i32 {
    i32::try_from(v).expect("tinylid: matrix dimension out of range")
}

/// The right-hand matrix of a product, as it lies in memory.
#[derive(Clone, Copy)]
struct Right<'a> {
    data: &'a [f32],
    stride: usize,
    /// n x k (multiplied by its transpose), else k x n.
    rows: bool,
}

/// A product is split into calls of at most this many multiply-adds: a bigger one (a pass over 30 s has them) wakes
/// Accelerate's own threads, which costs a third more cycles than it saves time.
const MAX_WORK: usize = 400_000_000;

/// Rows of `out` (`stride_out` apart, n values each) = the m rows of `a` (`stride_a` apart, k values) * b (+ bias per
/// column).
#[allow(clippy::too_many_arguments)]
fn product(a: &[f32], stride_a: usize, m: usize, b: Right, n: usize, k: usize, bias: Option<&[f32]>, out: &mut [f32], stride_out: usize) {
    if m == 0 || n == 0 {
        return;
    }
    let need = |rows: usize, cols: usize, stride: usize| (rows - 1).checked_mul(stride).and_then(|v| v.checked_add(cols)).expect("tinylid: matrix too large");
    assert!(stride_out >= n && out.len() >= need(m, n, stride_out));
    for r in out.chunks_mut(stride_out).take(m) {
        match bias {
            Some(bias) => r[..n].copy_from_slice(&bias[..n]),
            None => r[..n].fill(0.0),
        }
    }
    if k == 0 {
        return;
    }
    let (rows_b, cols_b) = if b.rows { (n, k) } else { (k, n) };
    assert!(stride_a >= k && a.len() >= need(m, k, stride_a) && b.stride >= cols_b && b.data.len() >= need(rows_b, cols_b, b.stride));
    let beta = if bias.is_some() { 1.0 } else { 0.0 };
    let block = (MAX_WORK / (n * k)).max(1);
    for i in (0..m).step_by(block) {
        let rows = block.min(m - i);
        // these rows to the ends of the matrices: at least as much as asserted, less the i rows before them
        let (a, out) = (&a[i * stride_a..], &mut out[i * stride_out..]);
        // SAFETY: the matrices are as large as asserted; cblas reads m x k values of a and n x k of b and writes m x n
        // of out, rows their strides apart, and every dimension is at least 1.
        unsafe {
            cblas_sgemm(
                ROW_MAJOR,
                NO_TRANS,
                if b.rows { TRANS } else { NO_TRANS },
                dim(rows),
                dim(n),
                dim(k),
                1.0,
                a.as_ptr(),
                dim(stride_a),
                b.data.as_ptr(),
                dim(b.stride),
                beta,
                out.as_mut_ptr(),
                dim(stride_out),
            );
        }
    }
}

/// The right-hand matrix as given (no repacking): n x k rows, PyTorch Linear layout.
pub struct Packed {
    pub n: usize,
    pub k: usize,
    data: Vec<f32>,
}

impl Packed {
    /// From b (n x k): row j holds the weights of output column j.
    pub fn from_rows(b: &[f32], n: usize, k: usize) -> Packed {
        Packed { n, k, data: b[..n * k].to_vec() }
    }
}

/// out (m x n) = a (m x k) * B (+ bias per column).
pub fn gemm(a: &[f32], m: usize, b: &Packed, bias: Option<&[f32]>) -> Vec<f32> {
    let mut out = vec![0.0; m * b.n];
    product(a, b.k, m, Right { data: &b.data, stride: b.k, rows: true }, b.n, b.k, bias, &mut out, b.n);
    out
}

/// Outputs a widening step takes.
const W: usize = 32;

/// Weights as 4-bit integers with one f32 scale per `group` weights of an output, stored the way they are widened: k
/// rows of n outputs, W of them in 16 bytes (the first 16 in the low nibbles, the next 16 in the high ones, two's
/// complement). n is padded to a multiple of W.
pub struct Int4 {
    n: usize,
    k: usize,
    group: usize,
    w: Vec<u8>,  // k x padded n / 2
    s: Vec<f32>, // k / group x padded n
}

/// Buffers kept from one product of a pass to the next.
#[derive(Default)]
pub struct Scratch {
    w: Vec<f32>,
    att: Vec<f32>,
}

/// `v` with at least n values (old contents or zeros).
fn at_least(v: &mut Vec<f32>, n: usize) -> &mut [f32] {
    if v.len() < n {
        *v = vec![0.0; n];
    }
    &mut v[..n]
}

impl Int4 {
    /// The rows of `parts` one after another; all have the same columns and groups. None if they don't, a group isn't a
    /// whole part of a row, or a row isn't whole bytes.
    pub fn new(parts: &[Codes]) -> Option<Int4> {
        let (k, group) = (parts[0].cols, parts[0].group);
        if group == 0 || k % 2 != 0 || k % group != 0 || parts.iter().any(|p| p.cols != k || p.group != group) {
            return None;
        }
        let n: usize = parts.iter().map(|p| p.rows).sum();
        let np = n.next_multiple_of(W);
        let mut w = vec![0u8; k * np / 2];
        let mut s = vec![0f32; k / group * np];
        for j in 0..n {
            let (part, row) = part_of(parts, j);
            let (at, high) = (j / W * 16 + j % 16, j % W >= 16);
            // two weights of this output a byte, for two rows of w
            for (w, codes) in w.chunks_exact_mut(np).zip(part.row(row)) {
                let v = codes ^ 0x88;
                w[at] |= if high { v << 4 } else { v & 15 };
                w[np / 2 + at] |= if high { v & 0xf0 } else { v >> 4 };
            }
            for c in 0..k / group {
                s[c * np + j] = part.scale(row, c);
            }
        }
        Some(Int4 { n, k, group, w, s })
    }

    /// The weights as f32, k rows of padded n.
    fn widen(&self, out: &mut [f32]) {
        let np = self.n.next_multiple_of(W);
        assert!(out.len() == self.k * np && self.w.len() == self.k * np / 2 && self.s.len() == self.k / self.group * np);
        for ((kk, w), out) in self.w.chunks_exact(np / 2).enumerate().zip(out.chunks_exact_mut(np)) {
            let s = &self.s[kk / self.group * np..][..np];
            for ((w, s), out) in w.chunks_exact(16).zip(s.chunks_exact(W)).zip(out.chunks_exact_mut(W)) {
                widen_step(w.try_into().unwrap(), s.try_into().unwrap(), out.try_into().unwrap());
            }
        }
    }

    /// out (m x n) = a (m x k) * W^T (+ bias).
    pub fn gemm(&self, a: &[f32], m: usize, bias: Option<&[f32]>, scratch: &mut Scratch) -> Vec<f32> {
        let np = self.n.next_multiple_of(W);
        let w = at_least(&mut scratch.w, self.k * np);
        self.widen(w);
        let mut out = vec![0.0; m * self.n];
        product(a, self.k, m, Right { data: w, stride: np, rows: false }, self.n, self.k, bias, &mut out, self.n);
        out
    }
}

/// out[i] = weight i * s[i].
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn widen_step(w: &[u8; 16], s: &[f32; W], out: &mut [f32; W]) {
    use super::reg::{f32x4, put_f32x4, u8x16};
    use core::arch::aarch64::*;
    // The high byte of -8..=7 as f16 (the low one is 0), by nibble
    const F16: [u8; 16] = [0, 0x3c, 0x40, 0x42, 0x44, 0x45, 0x46, 0x47, 0xc8, 0xc7, 0xc6, 0xc5, 0xc4, 0xc2, 0xc0, 0xbc];
    #[inline]
    #[target_feature(enable = "neon")]
    fn run(w: &[u8; 16], s: &[f32; W], out: &mut [f32; W]) {
        let (t, v) = (u8x16(&F16), u8x16(w));
        let (lo, hi) = (vqtbl1q_u8(t, vandq_u8(v, vdupq_n_u8(15))), vqtbl1q_u8(t, vshrq_n_u8::<4>(v)));
        let x = [vshll_n_u8::<8>(vget_low_u8(lo)), vshll_high_n_u8::<8>(lo), vshll_n_u8::<8>(vget_low_u8(hi)), vshll_high_n_u8::<8>(hi)];
        for ((x, s), out) in x.into_iter().zip(s.as_chunks::<4>().0.as_chunks::<2>().0).zip(out.as_chunks_mut::<4>().0.as_chunks_mut::<2>().0) {
            let (a, b): (float32x4_t, float32x4_t);
            // SAFETY: two NEON instructions (fcvtl from f16 belongs to it) on the registers named; no memory.
            unsafe { core::arch::asm!("fcvtl {a:v}.4s, {x:v}.4h", "fcvtl2 {b:v}.4s, {x:v}.8h", a = out(vreg) a, b = out(vreg) b, x = in(vreg) x, options(pure, nomem, nostack)) }
            put_f32x4(&mut out[0], vmulq_f32(a, f32x4(&s[0])));
            put_f32x4(&mut out[1], vmulq_f32(b, f32x4(&s[1])));
        }
    }
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { run(w, s, out) }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn widen_step(w: &[u8; 16], s: &[f32; W], out: &mut [f32; W]) {
    for i in 0..16 {
        out[i] = ((w[i] << 4) as i8 >> 4) as f32 * s[i];
        out[16 + i] = (w[i] as i8 >> 4) as f32 * s[16 + i];
    }
}

/// Rows of attention weights computed at a time.
const ATT_ROWS: usize = 512;

/// One attention head: out[r] = softmax(q[r] K^T) V for the first `rows` of the t frames. `qkv` has a row every
/// `stride` values with the head's q, k and v (`dh` values each) at the columns `at`; the result goes to columns
/// `at_out`.. of the rows of `out`, `stride_out` apart.
#[allow(clippy::too_many_arguments)]
pub fn attend(qkv: &[f32], stride: usize, at: [usize; 3], t: usize, rows: usize, dh: usize, out: &mut [f32], stride_out: usize, at_out: usize, scratch: &mut Scratch) {
    // a block of rows at a time, so its weights stay in the cache from one step to the next
    for r in (0..rows).step_by(ATT_ROWS) {
        let m = ATT_ROWS.min(rows - r);
        let att = at_least(&mut scratch.att, m * t);
        product(&qkv[r * stride + at[0]..], stride, m, Right { data: &qkv[at[1]..], stride, rows: true }, t, dh, None, att, t);
        att.chunks_exact_mut(t).for_each(softmax_inplace);
        product(att, t, m, Right { data: &qkv[at[2]..], stride, rows: false }, dh, t, None, &mut out[r * stride_out + at_out..], stride_out);
    }
}
