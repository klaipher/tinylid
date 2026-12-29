//! 4-bit weights on the CPU's vector unit.

use super::float::{NR, Packed, Panels, gemm};
use super::{Codes, part_of, softmax_inplace};
use alloc::vec;
use alloc::vec::Vec;

/// Weights as 4-bit integers with one f32 scale per `group` weights of a row, packed at load into panels of 8 output
/// rows: for every 16 k, 4 vectors of 16 bytes, one per pair of outputs (2p, 2p + 1): [output 2p: k..k+8 | output 2p+1:
/// k..k+8] in the low nibbles, k+8..k+16 in the high ones (two's complement). `v << 4` and `v & 0xf0` are then the
/// weights times 16, so the scales are stored / 16; per panel, per group, one for each of the 8 outputs.
pub struct Int4 {
    n: usize,
    k: usize,
    group: usize,
    w: Vec<u8>,  // ceil(n / 8) panels x k * 4 bytes
    s: Vec<f32>, // ceil(n / 8) panels x k / group groups x 8
}

/// Buffers kept from one product of a pass to the next.
#[derive(Default)]
pub struct Scratch;

impl Int4 {
    /// The rows of `parts` one after another; all have the same columns and groups. None if this layout can't hold
    /// them (groups that don't divide a row, or aren't whole vectors).
    pub fn new(parts: &[Codes]) -> Option<Int4> {
        let (k, group) = (parts[0].cols, parts[0].group);
        if group % 16 != 0 || k % group != 0 || parts.iter().any(|p| p.cols != k || p.group != group) {
            return None;
        }
        let n: usize = parts.iter().map(|p| p.rows).sum();
        let ng = k / group;
        let mut w = vec![0u8; n.div_ceil(8) * k * 4];
        let mut s = vec![0f32; n.div_ceil(8) * ng * 8];
        for j in 0..n {
            let (part, row) = part_of(parts, j);
            let (jp, o) = (j / 8, j % 8);
            // 16 weights: the first 8 in the low nibbles of 8 bytes, the next 8 in their high ones
            for (w, codes) in w[jp * k * 4..(jp + 1) * k * 4].chunks_exact_mut(64).zip(part.row(row).chunks_exact(8)) {
                let w = &mut w[(o / 2) * 16 + (o % 2) * 8..][..8];
                for i in 0..4 {
                    let (a, b) = (codes[i] ^ 0x88, codes[4 + i] ^ 0x88);
                    w[2 * i] = (a & 15) | (b << 4);
                    w[2 * i + 1] = (a >> 4) | (b & 0xf0);
                }
            }
            for c in 0..ng {
                s[(jp * ng + c) * 8 + o] = part.scale(row, c) / 16.0;
            }
        }
        Some(Int4 { n, k, group, w, s })
    }

    /// out (m x n) = a (m x k) * W^T (+ bias).
    pub fn gemm(&self, a: &[f32], m: usize, bias: Option<&[f32]>, _: &mut Scratch) -> Vec<f32> {
        gemm(a, m, self, bias)
    }
}

impl Panels for Int4 {
    fn n(&self) -> usize {
        self.n
    }
    fn k(&self) -> usize {
        self.k
    }
    fn panel<'s>(&'s self, jp: usize, scratch: &'s mut Vec<f32>) -> &'s [f32] {
        const { assert!(NR == 16) };
        let (k, ng, np) = (self.k, self.k / self.group, self.n.div_ceil(8));
        scratch.resize(k * NR, 0.0);
        // f32 panel jp (16 columns) = integer panels 2jp, 2jp + 1; a missing second one is zeros
        for h in 0..2 {
            let jq = 2 * jp + h;
            if jq >= np {
                scratch.chunks_exact_mut(NR).for_each(|r| r[8..].fill(0.0));
                continue;
            }
            widen8(&self.w[jq * k * 4..(jq + 1) * k * 4], &self.s[jq * ng * 8..(jq + 1) * ng * 8], self.group, scratch, 8 * h);
        }
        scratch
    }
}

/// One integer panel (8 outputs) widened to f32 into columns c0..c0 + 8 of a k x NR panel.
#[inline(always)]
fn widen8(w: &[u8], s: &[f32], g: usize, out: &mut [f32], c0: usize) {
    for ((b, blk), out) in w.chunks_exact(64).enumerate().zip(out.chunks_exact_mut(16 * NR)) {
        let c = b * 16 / g;
        let sc: &[f32; 8] = s[c * 8..c * 8 + 8].try_into().unwrap();
        let (lo, hi) = out.split_at_mut(8 * NR);
        for (i, (lo, hi)) in lo.chunks_exact_mut(NR).zip(hi.chunks_exact_mut(NR)).enumerate() {
            let byte = |o: usize| blk[(o / 2) * 16 + (o % 2) * 8 + i];
            for (o, v) in lo[c0..c0 + 8].iter_mut().enumerate() {
                *v = (byte(o) << 4) as i8 as f32 * sc[o];
            }
            for (o, v) in hi[c0..c0 + 8].iter_mut().enumerate() {
                *v = (byte(o) & 0xf0) as i8 as f32 * sc[o];
            }
        }
    }
}

/// One attention head: out[r] = softmax(q[r] K^T) V for the first `rows` of the t frames. `qkv` has a row every
/// `stride` values with the head's q, k and v (`dh` values each) at the columns `at`; the result goes to columns
/// `at_out`.. of the rows of `out`, `stride_out` apart.
#[allow(clippy::too_many_arguments)]
pub fn attend(qkv: &[f32], stride: usize, at: [usize; 3], t: usize, rows: usize, dh: usize, out: &mut [f32], stride_out: usize, at_out: usize, _: &mut Scratch) {
    let mut q = Vec::with_capacity(rows * dh);
    qkv.chunks_exact(stride).take(rows).for_each(|r| q.extend_from_slice(&r[at[0]..at[0] + dh]));
    let mut att = gemm(&q, rows, &Packed::from_strided_rows(&qkv[at[1]..], t, dh, stride), None);
    att.chunks_exact_mut(t).for_each(softmax_inplace);
    let sum = gemm(&att, rows, &Packed::from_strided_cols(&qkv[at[2]..], t, dh, stride), None);
    for (o, s) in out.chunks_exact_mut(stride_out).zip(sum.chunks_exact(dh)) {
        o[at_out..at_out + dh].copy_from_slice(s);
    }
}
