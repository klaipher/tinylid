//! Products with integer weights on aarch64: a block of rows is quantized to int8, then goes through every panel.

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
