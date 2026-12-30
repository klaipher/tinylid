//! Products with integer weights on aarch64: a block of rows is quantized to int8, then goes through every panel.

#![forbid(unsafe_code)]

use super::int4::Kernel;
use super::neon::{absmax, panel, quantize16};
use super::par;
use alloc::vec;
use alloc::vec::Vec;

/// n outputs of k weights each in panels of 8 (`Kernel`), one scale per `group` weights of an output.
#[derive(Clone, Copy)]
pub struct Weights<'a> {
    pub n: usize,
    pub k: usize,
    pub group: usize,
    pub w: &'a [u8],
    pub s: &'a [f32],
}

/// Activations in int8, one scale per row and `group` values: x ~ q * s, |q| <= 127.
pub struct Rows {
    pub rows: usize,
    pub k: usize,
    pub group: usize,
    pub q: Vec<i8>,
    pub s: Vec<f32>,
}

impl Rows {
    /// The rows of `a`. For `Kernel::Mmla` two rows at a time are interleaved, 8 values of one and 8 of the other; an
    /// odd last one gets a row of zeros.
    pub fn new(a: &[f32], k: usize, group: usize, kernel: Kernel) -> Rows {
        let pairs = kernel == Kernel::Mmla;
        let (m, ng) = (a.len() / k, k / group);
        let rows = if pairs { m.next_multiple_of(2) } else { m };
        let (mut q, mut s) = (vec![0i8; rows * k], vec![0f32; rows * ng]);
        for (r, a) in a.chunks_exact(k).enumerate() {
            for (c, x) in a.chunks_exact(group).enumerate() {
                let max = absmax(x);
                let inv = if max > 0.0 { 127.0 / max } else { 0.0 };
                s[r * ng + c] = max / 127.0;
                for (i, x) in x.as_chunks::<16>().0.iter().enumerate() {
                    let v = quantize16(x, inv);
                    let kk = c * group + i * 16;
                    if pairs {
                        let o = r / 2 * 2 * k + 2 * kk + r % 2 * 8;
                        q[o..o + 8].copy_from_slice(&v[..8]);
                        q[o + 16..o + 24].copy_from_slice(&v[8..]);
                    } else {
                        q[r * k + kk..][..16].copy_from_slice(&v);
                    }
                }
            }
        }
        Rows { rows, k, group, q, s }
    }
}

/// f32 values quantized to int8 to be the right-hand side of a product (the keys and values of attention).
pub struct Int8 {
    kernel: Kernel,
    n: usize,
    k: usize,
    w: Vec<u8>,
    s: Vec<f32>,
}

impl Int8 {
    pub const GROUP: usize = 64;

    /// Whether an attention head with `rows` rows of q gains from int8: the plain NEON kernel has no int8 form, and with
    /// fewer rows it saves no more than 3 % of a pass.
    pub fn pays(kernel: Kernel, rows: usize, dh: usize) -> bool {
        matches!(kernel, Kernel::Dot | Kernel::Mmla) && dh % Self::GROUP == 0 && rows >= 128
    }

    /// `fill(j, c, x)` puts weights c.. of output j into the zeros of x; n is a multiple of 8, k of `GROUP`.
    pub fn new(kernel: Kernel, n: usize, k: usize, fill: impl Fn(usize, usize, &mut [f32; Self::GROUP])) -> Int8 {
        assert!(n % 8 == 0 && k % Self::GROUP == 0);
        let (mut w, mut s) = (vec![0u8; n * k], vec![0f32; n * (k / Self::GROUP)]);
        // a panel of 8 outputs, a group: 64 values of each
        for (b, (w, s)) in w.chunks_exact_mut(8 * Self::GROUP).zip(s.chunks_exact_mut(8)).enumerate() {
            let (jp, c) = (b / (k / Self::GROUP), b % (k / Self::GROUP));
            for (o, s) in s.iter_mut().enumerate() {
                let mut x = [0f32; Self::GROUP];
                fill(jp * 8 + o, c * Self::GROUP, &mut x);
                let max = absmax(&x);
                let inv = if max > 0.0 { 127.0 / max } else { 0.0 };
                *s = max / 127.0;
                for (x, w) in x.as_chunks::<16>().0.iter().zip(w.chunks_exact_mut(128)) {
                    let v = quantize16(x, inv).map(|v| v as u8);
                    if kernel == Kernel::Mmla {
                        w[o * 8..][..8].copy_from_slice(&v[..8]);
                        w[64 + o * 8..][..8].copy_from_slice(&v[8..]);
                    } else {
                        w.chunks_exact_mut(32).zip(v.chunks_exact(4)).for_each(|(w, v)| w[o * 4..][..4].copy_from_slice(v));
                    }
                }
            }
        }
        Int8 { kernel, n, k, w, s }
    }

    /// out (m x n) = a (m x k) * W^T.
    pub fn gemm(&self, a: &[f32], m: usize) -> Vec<f32> {
        gemm::<false>(self.kernel, a, m, Weights { n: self.n, k: self.k, group: Self::GROUP, w: &self.w, s: &self.s }, None)
    }
}

const MB: usize = 32; // rows per cache block

/// out (m x n) = a (m x k) * W^T (+ bias).
pub fn gemm<const B4: bool>(kernel: Kernel, a: &[f32], m: usize, w: Weights, bias: Option<&[f32]>) -> Vec<f32> {
    let (n, k, ng) = (w.n, w.k, w.k / w.group);
    assert!(a.len() >= m * k);
    let bytes = k * if B4 { 4 } else { 8 };
    let mut out = vec![0.0; m * n];
    par::chunks_mut(&mut out, MB * n, m * n * k, |blk, out| {
        let m = out.len() / n;
        let x = Rows::new(&a[blk * MB * k..][..m * k], k, w.group, kernel);
        for (jp, (w, s)) in w.w.chunks_exact(bytes).zip(w.s.chunks_exact(ng * 8)).enumerate() {
            let j0 = jp * 8;
            let cols = 8.min(n - j0);
            let mut b = [0f32; 8];
            if let Some(bias) = bias {
                b[..cols].copy_from_slice(&bias[j0..j0 + cols]);
            }
            if cols == 8 && x.rows == m {
                panel::<B4>(kernel, &x, w, s, &b, &mut out[j0..], n);
            } else {
                // a narrower panel, or a row that was added
                let mut t = [0f32; MB * 8];
                panel::<B4>(kernel, &x, w, s, &b, &mut t, 8);
                out.chunks_exact_mut(n).zip(t.chunks_exact(8)).for_each(|(o, t)| o[j0..j0 + cols].copy_from_slice(&t[..cols]));
            }
        }
    });
    out
}
