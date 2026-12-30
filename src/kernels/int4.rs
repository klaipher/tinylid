//! 4-bit weights on the CPU's vector unit: multiplied as integers on aarch64 (activations quantized to int8 per row and
//! group), widened to f32 elsewhere.

#![forbid(unsafe_code)]

use super::float::{NR, Packed, Panels, gemm};
#[cfg(target_arch = "aarch64")]
use super::integer::{self, Int8, Weights};
use super::{Codes, part_of, softmax_inplace};
use alloc::vec;
use alloc::vec::Vec;

/// How a product with 4-bit weights is computed, picked once from the CPU; the weights are laid out for it at load, in
/// panels of 8 outputs, two weights a byte (two's complement). `v << 4` and `v & 0xf0` are then the weights times 16.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kernel {
    /// Weights widened to f32 a panel at a time, f32 multiply. For every 16 k, 4 vectors of 16 bytes, one per pair of
    /// outputs (2p, 2p + 1): [output 2p: k..k+8 | output 2p+1: k..k+8] in the low nibbles, k+8..k+16 in the high ones.
    Float,
    /// aarch64 without the extensions below. For every 4 k, a byte of each output with k (low) and k+1, then one with
    /// k+2 and k+3.
    #[cfg(target_arch = "aarch64")]
    Neon,
    /// aarch64 `sdot` (dotprod). For every 8 k, two vectors of 4 outputs x 4 k: k..k+4 low, k+4..k+8 high.
    #[cfg(target_arch = "aarch64")]
    Dot,
    /// aarch64 `smmla` (i8mm). Laid out as for `Float`.
    #[cfg(target_arch = "aarch64")]
    Mmla,
}

impl Kernel {
    /// Slowest first.
    #[cfg(target_arch = "aarch64")]
    pub const ALL: [Kernel; 4] = [Kernel::Float, Kernel::Neon, Kernel::Dot, Kernel::Mmla];
    #[cfg(not(target_arch = "aarch64"))]
    pub const ALL: [Kernel; 1] = [Kernel::Float];

    /// Whether this CPU has the instructions (without `std`: whether the build targets them).
    pub fn runs_here(self) -> bool {
        #[cfg(target_arch = "aarch64")]
        macro_rules! has {
            ($f:tt) => {{
                #[cfg(feature = "std")]
                let has = std::arch::is_aarch64_feature_detected!($f);
                #[cfg(not(feature = "std"))]
                let has = cfg!(target_feature = $f);
                has
            }};
        }
        match self {
            Kernel::Float => true,
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => true,
            #[cfg(target_arch = "aarch64")]
            Kernel::Dot => has!("dotprod"),
            #[cfg(target_arch = "aarch64")]
            Kernel::Mmla => has!("i8mm"),
        }
    }

    /// The fastest one of this CPU. TINYLID_KERNEL=float|neon|dot|mmla asks for another (to measure; ignored where it
    /// can't run).
    fn best() -> Kernel {
        let best = || Kernel::ALL.into_iter().rfind(|k| k.runs_here()).unwrap_or(Kernel::Float);
        #[cfg(feature = "std")]
        {
            static K: std::sync::OnceLock<Kernel> = std::sync::OnceLock::new();
            *K.get_or_init(|| {
                let asked = std::env::var("TINYLID_KERNEL").unwrap_or_default().to_lowercase();
                let asked = Kernel::ALL.into_iter().find(|k| alloc::format!("{k:?}").to_lowercase() == asked);
                asked.filter(|k| k.runs_here()).unwrap_or_else(best)
            })
        }
        #[cfg(not(feature = "std"))]
        best()
    }
}

/// Weights as 4-bit integers with one f32 scale per `group` weights of a row, in panels of 8 output rows laid out for
/// `kernel`. The scales are stored / 16; per panel, per group, one for each of the 8 outputs.
pub struct Int4 {
    kernel: Kernel,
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
        Self::for_kernel(Kernel::best(), parts)
    }

    pub fn for_kernel(kernel: Kernel, parts: &[Codes]) -> Option<Int4> {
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
            let (codes, panel) = (part.row(row), &mut w[jp * k * 4..(jp + 1) * k * 4]);
            match kernel {
                Kernel::Float => pack::<4>(codes, panel, o * 8),
                #[cfg(target_arch = "aarch64")]
                Kernel::Mmla => pack::<4>(codes, panel, o * 8),
                #[cfg(target_arch = "aarch64")]
                Kernel::Dot => pack::<2>(codes, panel, o * 4),
                #[cfg(target_arch = "aarch64")]
                Kernel::Neon => panel.chunks_exact_mut(8).zip(codes).for_each(|(w, c)| w[o] = c ^ 0x88),
            }
            for c in 0..ng {
                s[(jp * ng + c) * 8 + o] = part.scale(row, c) / 16.0;
            }
        }
        Some(Int4 { kernel, n, k, group, w, s })
    }

    /// out (m x n) = a (m x k) * W^T (+ bias).
    pub fn gemm(&self, a: &[f32], m: usize, bias: Option<&[f32]>, _: &mut Scratch) -> Vec<f32> {
        match self.kernel {
            Kernel::Float => gemm(a, m, self, bias),
            #[cfg(target_arch = "aarch64")]
            kernel => integer::gemm::<true>(kernel, a, m, Weights { n: self.n, k: self.k, group: self.group, w: &self.w, s: &self.s }, bias),
        }
    }
}

/// One output's weights into its places of a panel: for every 4 H of them, 2 H bytes at `at` with the first half in the
/// low nibbles and the second in the high ones.
#[inline(always)]
fn pack<const H: usize>(codes: &[u8], panel: &mut [u8], at: usize) {
    for (w, codes) in panel.chunks_exact_mut(16 * H).zip(codes.chunks_exact(2 * H)) {
        let w = &mut w[at..at + 2 * H];
        for i in 0..H {
            let (a, b) = (codes[i] ^ 0x88, codes[H + i] ^ 0x88);
            w[2 * i] = (a & 15) | (b << 4);
            w[2 * i + 1] = (a >> 4) | (b & 0xf0);
        }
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

/// Rows of attention weights computed at a time, so they stay in the cache from one step to the next.
const ATT_ROWS: usize = 256;

/// One attention head: out[r] = softmax(q[r] K^T) V for the first `rows` of the t frames. `qkv` has a row every
/// `stride` values with the head's q, k and v (`dh` values each) at the columns `at`; the result goes to columns
/// `at_out`.. of the rows of `out`, `stride_out` apart.
#[allow(clippy::too_many_arguments)]
pub fn attend(qkv: &[f32], stride: usize, at: [usize; 3], t: usize, rows: usize, dh: usize, out: &mut [f32], stride_out: usize, at_out: usize, _: &mut Scratch) {
    attend_for_kernel(Kernel::best(), qkv, stride, at, t, rows, dh, out, stride_out, at_out);
}

#[allow(clippy::too_many_arguments)]
pub fn attend_for_kernel(kernel: Kernel, qkv: &[f32], stride: usize, at: [usize; 3], t: usize, rows: usize, dh: usize, out: &mut [f32], stride_out: usize, at_out: usize) {
    let mut q = Vec::with_capacity(rows * dh);
    qkv.chunks_exact(stride).take(rows).for_each(|r| q.extend_from_slice(&r[at[0]..at[0] + dh]));
    let (k, v) = (&qkv[at[1]..], &qkv[at[2]..]);
    // scores(q, m) gives m rows of `width` >= t values, sums(weights, m) takes them
    let mut go = |width: usize, scores: &dyn Fn(&[f32], usize) -> Vec<f32>, sums: &dyn Fn(&[f32], usize) -> Vec<f32>| {
        for (q, out) in q.chunks(ATT_ROWS * dh).zip(out.chunks_mut(ATT_ROWS * stride_out)) {
            let m = q.len() / dh;
            let mut att = scores(q, m);
            for a in att.chunks_exact_mut(width) {
                softmax_inplace(&mut a[..t]);
                a[t..].fill(0.0);
            }
            for (o, s) in out.chunks_mut(stride_out).zip(sums(&att, m).chunks_exact(dh)) {
                o[at_out..at_out + dh].copy_from_slice(s);
            }
        }
    };
    #[cfg(target_arch = "aarch64")]
    if Int8::pays(kernel, rows, dh) {
        let width = t.next_multiple_of(Int8::GROUP);
        let k = Int8::new(kernel, width, dh, |j, c, x| if j < t { x.copy_from_slice(&k[j * stride + c..][..Int8::GROUP]) });
        let v = Int8::new(kernel, dh, width, |j, c, x| x.iter_mut().zip(c..t).for_each(|(x, t)| *x = v[t * stride + j]));
        return go(width, &|q, m| k.gemm(q, m), &|a, m| v.gemm(a, m));
    }
    let _ = kernel;
    let k = Packed::from_strided_rows(k, t, dh, stride);
    let v = Packed::from_strided_cols(v, t, dh, stride);
    go(t, &|q, m| gemm(q, m, &k, None), &|a, m| gemm(a, m, &v, None))
}
