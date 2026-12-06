//! Float kernels. The matrix-multiply micro-kernel is explicit NEON on aarch64; elsewhere it is
//! written so LLVM auto-vectorizes it (SIMD128 on wasm, SSE on x86-64). With the `accelerate` feature on Apple targets,
//! matrix multiplies go to Accelerate instead (`accelerate.rs`, the same `Packed` / `gemm`).

#[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
use alloc::vec;
#[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
use alloc::vec::Vec;

#[cfg(all(feature = "accelerate", target_vendor = "apple"))]
mod accelerate;
#[cfg(all(feature = "accelerate", target_vendor = "apple"))]
pub use accelerate::{Packed, gemm};

#[cfg(not(feature = "std"))]
use crate::compat::F32Ext;

#[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
// Micro-kernel tile: MR rows x NR columns of accumulators. aarch64 has 32 vector registers
// (4x16 = 16 accumulators); wasm SIMD / x86-64 SSE have 16 (2x16 = 8). Measured, see README.
const NR: usize = 16; // output columns per panel
#[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
#[cfg(target_arch = "aarch64")]
const MR: usize = 4; // output rows per micro-kernel call
#[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
#[cfg(not(target_arch = "aarch64"))]
const MR: usize = 2;
#[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
const MB: usize = 64; // rows per cache block

#[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
/// Right-hand matrix packed into panels of NR output columns, k-major inside a panel, so the
/// micro-kernel reads NR contiguous weights per k step (outer-product form, no reductions).
pub struct Packed {
    pub n: usize,
    pub k: usize,
    data: Vec<f32>, // ceil(n / NR) panels x k x NR, zero-padded
}

#[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
impl Packed {
    /// From b (n x k): row j holds the weights of output column j (PyTorch Linear layout).
    pub fn from_rows(b: &[f32], n: usize, k: usize) -> Packed {
        let mut data = vec![0.0; n.div_ceil(NR) * k * NR];
        for j in 0..n {
            let (panel, l) = (j / NR, j % NR);
            for (p, v) in b[j * k..(j + 1) * k].iter().enumerate() {
                data[(panel * k + p) * NR + l] = *v;
            }
        }
        Packed { n, k, data }
    }

    /// From b (k x n), row-major.
    pub fn from_cols(b: &[f32], k: usize, n: usize) -> Packed {
        let mut data = vec![0.0; n.div_ceil(NR) * k * NR];
        for (p, row) in b.chunks_exact(n).enumerate() {
            for (j, v) in row.iter().enumerate() {
                data[((j / NR) * k + p) * NR + j % NR] = *v;
            }
        }
        Packed { n, k, data }
    }

    fn panel(&self, i: usize) -> &[f32] {
        &self.data[i * self.k * NR..(i + 1) * self.k * NR]
    }
}

#[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
/// out (m x n) = a (m x k) * B (+ bias per column).
pub fn gemm(a: &[f32], m: usize, b: &Packed, bias: Option<&[f32]>) -> Vec<f32> {
    let (n, k) = (b.n, b.k);
    assert!(a.len() >= m * k);
    let mut out = vec![0.0; m * n];
    #[cfg(all(feature = "threads", not(target_arch = "wasm32")))]
    {
        let threads = threads_for(m * n * k);
        if threads > 1 && m >= 2 * MB {
            let per = m.div_ceil(threads).next_multiple_of(MR);
            std::thread::scope(|s| {
                for (a, out) in a[..m * k].chunks(per * k).zip(out.chunks_mut(per * n)) {
                    s.spawn(move || gemm_rows(a, b, bias, out));
                }
            });
            return out;
        }
    }
    gemm_rows(&a[..m * k], b, bias, &mut out);
    out
}

#[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
fn gemm_rows(a: &[f32], b: &Packed, bias: Option<&[f32]>, out: &mut [f32]) {
    let (n, k) = (b.n, b.k);
    let m = a.len() / k;
    let mut tile = [[0f32; NR]; MR];
    for i0 in (0..m).step_by(MB) {
        let i1 = (i0 + MB).min(m);
        for jp in 0..n.div_ceil(NR) {
            let panel = b.panel(jp);
            let j0 = jp * NR;
            let cols = NR.min(n - j0);
            let mut init = [0f32; NR];
            if let Some(bias) = bias {
                init[..cols].copy_from_slice(&bias[j0..j0 + cols]);
            }
            let mut i = i0;
            while i < i1 {
                let rows = MR.min(i1 - i);
                if rows == MR {
                    kernel::<MR>(&a[i * k..(i + MR) * k], k, panel, &init, &mut tile);
                } else {
                    for r in 0..rows {
                        let mut one = [[0f32; NR]; 1];
                        kernel::<1>(&a[(i + r) * k..(i + r + 1) * k], k, panel, &init, &mut one);
                        tile[r] = one[0];
                    }
                }
                for r in 0..rows {
                    out[(i + r) * n + j0..(i + r) * n + j0 + cols].copy_from_slice(&tile[r][..cols]);
                }
                i += rows;
            }
        }
    }
}

/// out = init + rows(a) x panel, for R rows of `a` (each k long) and one panel of NR columns.
#[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
#[cfg(not(any(target_arch = "aarch64", all(target_arch = "arm", any(target_os = "android", target_os = "linux")))))]
#[inline(always)]
fn kernel<const R: usize>(a: &[f32], k: usize, panel: &[f32], init: &[f32; NR], out: &mut [[f32; NR]; R]) {
    let rows: [&[f32]; R] = core::array::from_fn(|r| &a[r * k..(r + 1) * k]);
    let mut acc = [*init; R];
    for (p, b) in panel[..k * NR].chunks_exact(NR).enumerate() {
        for r in 0..R {
            let x = rows[r][p];
            for l in 0..NR {
                acc[r][l] += x * b[l];
            }
        }
    }
    *out = acc;
}

/// ARMv7 NEON version: R x 16 accumulators in q registers (R <= 2: 8 accumulators + 4 panel vectors + 2 broadcasts = 14 of 16 q registers).
#[cfg(all(target_arch = "arm", any(target_os = "android", target_os = "linux")))]
#[inline(always)]
#[allow(unsafe_code)]
fn kernel<const R: usize>(a: &[f32], k: usize, panel: &[f32], init: &[f32; NR], out: &mut [[f32; NR]; R]) {
    const { assert!(NR == 16 && (R == 1 || R == 2)) };
    assert!(a.len() >= R * k && panel.len() >= k * NR);
    if k == 0 {
        *out = [*init; R];
        return;
    }
    // SAFETY: ARMv7 NEON is enabled; pointers stay inside the asserted slices (k steps of 16 floats in panel, k floats per row in a).
    unsafe {
        if R == 2 {
            core::arch::asm!(
                "vld1.32 {{d0, d1, d2, d3}}, [{ip}]!",
                "vld1.32 {{d4, d5, d6, d7}}, [{ip}]",
                "vmov q4, q0",
                "vmov q5, q1",
                "vmov q6, q2",
                "vmov q7, q3",
                "2:",
                "vld1.32 {{d16, d17, d18, d19}}, [{bp}]!",
                "vld1.32 {{d20, d21, d22, d23}}, [{bp}]!",
                "vld1.32 {{d24[], d25[]}}, [{ap0}]!",
                "vld1.32 {{d26[], d27[]}}, [{ap1}]!",
                "vmla.f32 q0, q8, q12",
                "vmla.f32 q1, q9, q12",
                "vmla.f32 q2, q10, q12",
                "vmla.f32 q3, q11, q12",
                "vmla.f32 q4, q8, q13",
                "vmla.f32 q5, q9, q13",
                "vmla.f32 q6, q10, q13",
                "vmla.f32 q7, q11, q13",
                "subs {rem}, {rem}, #1",
                "bne 2b",
                "vst1.32 {{d0, d1, d2, d3}}, [{op0}]!",
                "vst1.32 {{d4, d5, d6, d7}}, [{op0}]",
                "vst1.32 {{d8, d9, d10, d11}}, [{op1}]!",
                "vst1.32 {{d12, d13, d14, d15}}, [{op1}]",
                ip = inout(reg) init.as_ptr() => _,
                bp = inout(reg) panel.as_ptr() => _,
                ap0 = inout(reg) a.as_ptr() => _,
                ap1 = inout(reg) a.as_ptr().add(k) => _,
                op0 = inout(reg) out[0].as_mut_ptr() => _,
                op1 = inout(reg) out[1].as_mut_ptr() => _,
                rem = inout(reg) k => _,
                out("q0") _, out("q1") _, out("q2") _, out("q3") _,
                out("q4") _, out("q5") _, out("q6") _, out("q7") _,
                out("q8") _, out("q9") _, out("q10") _, out("q11") _,
                out("q12") _, out("q13") _,
                options(nostack),
            );
        } else {
            core::arch::asm!(
                "vld1.32 {{d0, d1, d2, d3}}, [{ip}]!",
                "vld1.32 {{d4, d5, d6, d7}}, [{ip}]",
                "2:",
                "vld1.32 {{d16, d17, d18, d19}}, [{bp}]!",
                "vld1.32 {{d20, d21, d22, d23}}, [{bp}]!",
                "vld1.32 {{d24[], d25[]}}, [{ap0}]!",
                "vmla.f32 q0, q8, q12",
                "vmla.f32 q1, q9, q12",
                "vmla.f32 q2, q10, q12",
                "vmla.f32 q3, q11, q12",
                "subs {rem}, {rem}, #1",
                "bne 2b",
                "vst1.32 {{d0, d1, d2, d3}}, [{op0}]!",
                "vst1.32 {{d4, d5, d6, d7}}, [{op0}]",
                ip = inout(reg) init.as_ptr() => _,
                bp = inout(reg) panel.as_ptr() => _,
                ap0 = inout(reg) a.as_ptr() => _,
                op0 = inout(reg) out[0].as_mut_ptr() => _,
                rem = inout(reg) k => _,
                out("q0") _, out("q1") _, out("q2") _, out("q3") _,
                out("q8") _, out("q9") _, out("q10") _, out("q11") _,
                out("q12") _,
                options(nostack),
            );
        }
    }
}

/// NEON version: R x 16 accumulators in q registers, fused multiply-add (fmla by element).
#[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[allow(unsafe_code)]
fn kernel<const R: usize>(a: &[f32], k: usize, panel: &[f32], init: &[f32; NR], out: &mut [[f32; NR]; R]) {
    use core::arch::aarch64::{float32x4_t, vdupq_n_f32, vfmaq_f32, vld1q_f32, vst1q_f32};
    const { assert!(NR == 16) };
    assert!(a.len() >= R * k && panel.len() >= k * NR);
    // SAFETY: NEON is mandatory on aarch64; every load/store stays inside the slices checked above
    // (row r reads a[r*k + p], p < k; panel reads panel[p*16 .. p*16+16], p < k).
    unsafe {
        let ip = init.as_ptr();
        let start: [float32x4_t; 4] = [vld1q_f32(ip), vld1q_f32(ip.add(4)), vld1q_f32(ip.add(8)), vld1q_f32(ip.add(12))];
        let mut acc = [start; R];
        let (ap, bp) = (a.as_ptr(), panel.as_ptr());
        for p in 0..k {
            let b = bp.add(p * NR);
            let (b0, b1, b2, b3) = (vld1q_f32(b), vld1q_f32(b.add(4)), vld1q_f32(b.add(8)), vld1q_f32(b.add(12)));
            for (r, acc) in acc.iter_mut().enumerate() {
                let x = vdupq_n_f32(*ap.add(r * k + p));
                acc[0] = vfmaq_f32(acc[0], b0, x);
                acc[1] = vfmaq_f32(acc[1], b1, x);
                acc[2] = vfmaq_f32(acc[2], b2, x);
                acc[3] = vfmaq_f32(acc[3], b3, x);
            }
        }
        for (o, acc) in out.iter_mut().zip(&acc) {
            for (j, v) in acc.iter().enumerate() {
                vst1q_f32(o.as_mut_ptr().add(4 * j), *v);
            }
        }
    }
}

#[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
#[cfg(all(feature = "threads", not(target_arch = "wasm32")))]
fn threads_for(work: usize) -> usize {
    use std::sync::OnceLock;
    static N: OnceLock<usize> = OnceLock::new();
    if work < 4_000_000 {
        return 1;
    }
    *N.get_or_init(|| {
        let env = std::env::var("TINYLID_THREADS").ok().and_then(|v| v.parse().ok());
        env.unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get().min(8)))
    })
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let k = a.len().min(b.len());
    let k8 = k / 8 * 8;
    let (x, y) = (&a[..k8], &b[..k8]);
    let mut acc = [0f32; 8];
    for c in 0..k8 / 8 {
        for l in 0..8 {
            acc[l] += x[c * 8 + l] * y[c * 8 + l];
        }
    }
    acc.iter().sum::<f32>() + (k8..k).map(|p| a[p] * b[p]).sum::<f32>()
}

/// Exact GELU, 0.5 x (1 + erf(x / sqrt 2)), with erf from Abramowitz-Stegun 7.1.26 (|err| < 1.5e-7).
pub fn gelu(x: f32) -> f32 {
    let z = x * core::f32::consts::FRAC_1_SQRT_2;
    let t = 1.0 / (1.0 + 0.327_591_1 * z.abs());
    let poly = t * (0.254_829_6 + t * (-0.284_496_74 + t * (1.421_413_7 + t * (-1.453_152 + t * 1.061_405_4))));
    let erf = 1.0 - poly * exp(-z * z);
    0.5 * x * (1.0 + if z < 0.0 { -erf } else { erf })
}

/// exp for x <= ~88 via 2^x = 2^i * 2^f with a degree-5 polynomial (rel. err ~2e-7).
/// Branch-free so loops over it vectorize, unlike the libm call.
#[inline(always)]
pub fn exp(x: f32) -> f32 {
    let t = (x * core::f32::consts::LOG2_E).clamp(-126.0, 126.0);
    let i = t.floor();
    let f = t - i;
    let p = 1.0 + f * (0.693_147_2 + f * (0.240_226_5 + f * (0.055_504_11 + f * (0.009_618_129 + f * 0.001_333_355))));
    f32::from_bits(((i as i32 + 127) as u32) << 23) * p
}

/// LayerNorm (eps 1e-5) over each row of length d, in place.
pub fn layer_norm(x: &mut [f32], d: usize, w: &[f32], b: &[f32]) {
    for r in x.chunks_exact_mut(d) {
        let mean = r.iter().sum::<f32>() / d as f32;
        let var = r.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
        let inv = 1.0 / (var + 1e-5).sqrt();
        for ((v, w), b) in r.iter_mut().zip(w).zip(b) {
            *v = (*v - mean) * inv * w + b;
        }
    }
}

pub fn softmax(x: &mut [f32]) {
    // 8 independent lanes so the reductions vectorize (float max/sum are not reassociated otherwise)
    let mut m = [f32::MIN; 8];
    for c in x.chunks(8) {
        for (m, v) in m.iter_mut().zip(c) {
            *m = m.max(*v);
        }
    }
    let max = m.iter().copied().fold(f32::MIN, f32::max);
    x.iter_mut().for_each(|v| *v = exp(*v - max));
    let mut s = [0f32; 8];
    for c in x.chunks(8) {
        for (s, v) in s.iter_mut().zip(c) {
            *s += v;
        }
    }
    let inv = 1.0 / s.iter().sum::<f32>();
    x.iter_mut().for_each(|v| *v *= inv);
}

#[cfg(test)]
mod gemm_tests {
    use super::*;

    /// out[i][j] = bias[j] + sum_p a[i][p] * w(j, p), in f64.
    fn reference(a: &[f32], m: usize, k: usize, n: usize, w: impl Fn(usize, usize) -> f32, bias: Option<&[f32]>) -> Vec<f64> {
        let mut out = vec![0f64; m * n];
        for i in 0..m {
            for j in 0..n {
                let s: f64 = (0..k).map(|p| a[i * k + p] as f64 * w(j, p) as f64).sum();
                out[i * n + j] = s + bias.map_or(0.0, |b| b[j] as f64);
            }
        }
        out
    }

    fn values(n: usize, seed: usize) -> Vec<f32> {
        (0..n).map(|i| (((i * 7919 + seed * 104_729) % 2003) as f32 - 1001.0) / 1001.0).collect()
    }

    fn close(got: &[f32], want: &[f64], k: usize) {
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(want) {
            // f32 sums of k products of values in [-1, 1]
            assert!((*g as f64 - w).abs() <= 1e-6 * k as f64 + 1e-6, "{g} vs {w}");
        }
    }

    /// Every shape class a pass uses: one row (the head), fewer rows than a micro-tile, columns not a multiple of the
    /// panel width, k from 1 up; both weight layouts, with and without bias.
    #[test]
    fn gemm_matches_the_reference() {
        for &(m, k, n) in &[(1, 384, 60), (3, 5, 7), (4, 16, 16), (37, 64, 50), (130, 1, 17), (65, 384, 384), (250, 64, 250)] {
            let a = values(m * k, 1);
            let rows = values(n * k, 2); // n x k
            let cols = values(k * n, 3); // k x n
            let bias = values(n, 4);
            for b in [None, Some(&bias[..])] {
                let want = reference(&a, m, k, n, |j, p| rows[j * k + p], b);
                close(&gemm(&a, m, &Packed::from_rows(&rows, n, k), b), &want, k);
                let want = reference(&a, m, k, n, |j, p| cols[p * n + j], b);
                close(&gemm(&a, m, &Packed::from_cols(&cols, k, n), b), &want, k);
            }
        }
    }

    /// A longer `a` than m rows (callers pass whole buffers): only the first m rows count.
    #[test]
    fn gemm_reads_only_m_rows() {
        let (m, k, n) = (2, 8, 3);
        let mut a = values(m * k, 5);
        let rows = values(n * k, 6);
        let want = gemm(&a, m, &Packed::from_rows(&rows, n, k), None);
        a.extend(values(4 * k, 7));
        assert_eq!(gemm(&a, m, &Packed::from_rows(&rows, n, k), None), want);
    }
}
