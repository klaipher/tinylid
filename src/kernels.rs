//! Matrix kernels. Weights stay as the file has them, 4-bit integers with a scale per group (`Int4`); a few small
//! matrices are f32 (`Packed`). With the `accelerate` feature on Apple targets every product goes to Accelerate
//! (`accelerate.rs`), elsewhere to the vector unit (`float.rs`, `int4.rs` and on aarch64 `integer.rs`, `neon.rs`): the
//! same items either way.

use alloc::vec::Vec;

#[cfg(all(feature = "accelerate", target_vendor = "apple"))]
mod accelerate;
#[cfg(all(feature = "accelerate", target_vendor = "apple"))]
pub use accelerate::{Int4, Packed, Scratch, attend, gemm};

#[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
mod float;
#[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
mod int4;
#[cfg(all(target_arch = "aarch64", not(all(feature = "accelerate", target_vendor = "apple"))))]
mod integer;
#[cfg(all(target_arch = "aarch64", not(all(feature = "accelerate", target_vendor = "apple"))))]
mod neon;
#[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
mod par;
#[cfg(target_arch = "aarch64")]
mod reg;
#[cfg(all(target_arch = "aarch64", not(all(feature = "accelerate", target_vendor = "apple"))))]
mod view;
#[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
pub use {float::{Packed, gemm}, int4::{Int4, Scratch, attend}};

mod math;
pub use math::{gelu_inplace, layer_norm_inplace, ln, softmax_inplace};

/// A matrix as the model file has it: two weights a byte (their values + 8, the first in the low bits; the byte ^ 0x88
/// is them in two's complement), row after row, and a scale per `group` weights of a row.
pub struct Codes<'a> {
    pub rows: usize,
    pub cols: usize,
    pub group: usize,
    pub packed: &'a [u8],
    pub scales: Vec<f32>,
}

impl Codes<'_> {
    /// The bytes of a row (of an even number of weights).
    #[inline(always)]
    fn row(&self, row: usize) -> &[u8] {
        &self.packed[row * self.cols / 2..(row + 1) * self.cols / 2]
    }

    fn scale(&self, row: usize, group: usize) -> f32 {
        self.scales[row * (self.cols / self.group) + group]
    }
}

/// The matrices `Int4::new` stacks, and the one a row of the result comes from.
fn part_of<'p, 'a>(parts: &'p [Codes<'a>], mut row: usize) -> (&'p Codes<'a>, usize) {
    let mut p = 0;
    while row >= parts[p].rows {
        row -= parts[p].rows;
        p += 1;
    }
    (&parts[p], row)
}

pub enum Weight {
    F32(Packed),
    Int4(Int4),
}

/// y = x W^T + b, with W in PyTorch Linear layout (n x k).
pub struct Linear {
    pub w: Weight,
    pub b: Vec<f32>,
}

impl Linear {
    /// x: m rows of k.
    pub fn apply(&self, x: &[f32], m: usize, s: &mut Scratch) -> Vec<f32> {
        match &self.w {
            Weight::F32(w) => gemm(x, m, w, Some(&self.b)),
            Weight::Int4(w) => w.gemm(x, m, Some(&self.b), s),
        }
    }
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

#[cfg(test)]
mod gemm_tests {
    use super::*;
    use alloc::vec;
    #[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
    use int4::Kernel;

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

    fn close(got: &[f32], want: &[f64], k: usize, what: &str) {
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            // f32 sums of k products of values in [-1, 1]
            assert!((*g as f64 - w).abs() <= 1e-6 * k as f64 + 1e-6, "{what} [{i}]: {g} vs {w}");
        }
    }

    /// Every shape class a pass uses: one row (the head), fewer rows than a micro-tile, columns not a multiple of the
    /// panel width, k from 1 up; every way to pack the weights, with and without bias.
    #[test]
    fn gemm_matches_the_reference() {
        for &(m, k, n) in &[(1, 384, 60), (3, 5, 7), (4, 16, 16), (37, 64, 50), (130, 1, 17), (65, 384, 384), (250, 64, 250)] {
            let a = values(m * k, 1);
            let rows = values(n * k, 2); // n x k
            let bias = values(n, 4);
            for b in [None, Some(&bias[..])] {
                let want = reference(&a, m, k, n, |j, p| rows[j * k + p], b);
                close(&gemm(&a, m, &Packed::from_rows(&rows, n, k), b), &want, k, "rows");
                #[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
                {
                    // the same weights inside wider rows, and transposed
                    let mut wide = vec![f32::NAN; n * (k + 5)];
                    (0..n).for_each(|j| wide[j * (k + 5)..][..k].copy_from_slice(&rows[j * k..(j + 1) * k]));
                    close(&gemm(&a, m, &Packed::from_strided_rows(&wide, n, k, k + 5), b), &want, k, "strided rows");
                    let mut wide = vec![f32::NAN; k * (n + 3)];
                    (0..k * n).for_each(|i| wide[i / n * (n + 3) + i % n] = rows[(i % n) * k + i / n]);
                    close(&gemm(&a, m, &Packed::from_strided_cols(&wide, k, n, n + 3), b), &want, k, "strided columns");
                }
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

    /// 4-bit weights: every code, stacked matrices, outputs that don't fill a panel, group sizes, few and many rows.
    #[test]
    fn int4_matches_the_reference() {
        for &(m, k, group, rows) in &[(1, 384, 32, &[60][..]), (5, 240, 240, &[384]), (70, 384, 32, &[96, 96, 96]), (33, 64, 16, &[7, 1, 33]), (3, 32, 32, &[1])] {
            let n: usize = rows.iter().sum();
            let codes = |r: usize| -> Vec<u8> { (0..rows[r] * k / 2).map(|i| (i * 31 + i / 256 + r * 77) as u8).collect() };
            let scales = |r: usize| -> Vec<f32> { values(rows[r] * k / group, r).iter().map(|v| (v + 1.5) * 0.05).collect() };
            let packed: Vec<Vec<u8>> = (0..rows.len()).map(codes).collect();
            let parts: Vec<Codes> = (0..rows.len()).map(|r| Codes { rows: rows[r], cols: k, group, packed: &packed[r], scales: scales(r) }).collect();
            let weight = |j: usize, p: usize| {
                let (part, row) = part_of(&parts, j);
                let i = row * k + p;
                (((part.packed[i / 2] >> (4 * (i % 2))) & 15) as f32 - 8.0) * part.scales[i / group]
            };
            let (a, bias) = (values(m * k, 1), values(n, 4));
            let mut s = Scratch::default();
            for b in [None, Some(&bias[..])] {
                let want = reference(&a, m, k, n, weight, b);
                #[cfg(all(feature = "accelerate", target_vendor = "apple"))]
                close(&Int4::new(&parts).unwrap().gemm(&a, m, b, &mut s), &want, k, "int4");
                #[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
                for kernel in Kernel::ALL.into_iter().filter(|k| k.runs_here()) {
                    let got = Int4::for_kernel(kernel, &parts).unwrap().gemm(&a, m, b, &mut s);
                    if kernel == Kernel::Float {
                        close(&got, &want, k, "int4");
                    } else {
                        let want = quantized(&a, m, k, group, n, weight, |j, p| { let (part, row) = part_of(&parts, j); part.scale(row, p / group) }, b);
                        assert!(got == want, "{kernel:?} {m}x{k}x{n}");
                    }
                }
            }
        }
    }

    /// The integer kernels' result, bit for bit: activations rounded to 127ths of the largest of their row and group,
    /// exact sums of a group, then the same f32 steps. `w` is the weights, `scale` theirs (w = code * scale).
    #[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
    #[allow(clippy::too_many_arguments)]
    fn quantized(a: &[f32], m: usize, k: usize, group: usize, n: usize, w: impl Fn(usize, usize) -> f32, scale: impl Fn(usize, usize) -> f32, bias: Option<&[f32]>) -> Vec<f32> {
        let mut out = vec![0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0f32;
                for c in (0..k).step_by(group) {
                    let x = &a[i * k + c..][..group];
                    let max = x.iter().fold(0f32, |m, v| m.max(v.abs()));
                    let codes: i32 = (0..group).map(|p| (x[p] * (127.0 / max)).round() as i32 * (w(j, c + p) / scale(j, c)).round() as i32 * 16).sum();
                    sum = (codes as f32).mul_add(scale(j, c) / 16.0 * (max / 127.0), sum);
                }
                out[i * n + j] = sum + bias.map_or(0.0, |b| b[j]);
            }
        }
        out
    }

    /// Groups a layout can't hold are refused (the caller keeps such weights as f32).
    #[test]
    fn int4_refuses_groups_across_rows() {
        let part = |group: usize| Codes { rows: 4, cols: 48, group, packed: &[0; 96], scales: vec![1.0; 192 / group] };
        assert!(Int4::new(&[part(64)]).is_none());
        assert!(Int4::new(&[part(48), part(16)]).is_none());
        assert!(Int4::new(&[part(48)]).is_some());
    }

    /// int8 on both sides, as in attention: every kernel that has it, any number of rows.
    #[cfg(all(target_arch = "aarch64", not(all(feature = "accelerate", target_vendor = "apple"))))]
    #[test]
    fn int8_matches_the_reference() {
        const G: usize = integer::Int8::GROUP;
        for &(m, k, n) in &[(1, G, 8), (2, 2 * G, 64), (7, G, 152), (33, 3 * G, 64)] {
            let (a, w) = (values(m * k, 1), values(n * k, 2));
            let max = |j: usize, p: usize| w[j * k + p / G * G..][..G].iter().fold(0f32, |m, v| m.max(v.abs()));
            let code = |j: usize, p: usize| (w[j * k + p] * (127.0 / max(j, p))).round();
            let want = quantized(&a, m, k, G, n, |j, p| code(j, p) * (max(j, p) / 127.0), |j, p| max(j, p) / 127.0, None);
            for kernel in Kernel::ALL.into_iter().filter(|k| k.runs_here() && integer::Int8::pays(*k, 128, G)) {
                let w = integer::Int8::new(kernel, n, k, |j, c, x| x.copy_from_slice(&w[j * k + c..][..G]));
                assert!(w.gemm(&a, m) == want, "{kernel:?} {m}x{k}x{n}");
            }
        }
    }

    /// softmax(Q K^T) V of one head out of rows that hold several, all frames and the first ones only.
    #[test]
    fn attention_matches_the_reference() {
        let dh = 64;
        for &(t, rows, heads) in &[(1, 1, 2), (37, 37, 2), (150, 150, 6), (150, 131, 2), (128, 9, 1), (300, 260, 1)] {
            let d = heads * dh;
            let qkv = values(t * 3 * d, 8);
            let head = |hd: usize| [hd * dh, d + hd * dh, 2 * d + hd * dh];
            let mut results = Vec::new(); // each with its tolerance
            let mut out = vec![f32::NAN; rows * d];
            (0..heads).for_each(|hd| attend(&qkv, 3 * d, head(hd), t, rows, dh, &mut out, d, hd * dh, &mut Scratch::default()));
            results.push((out, 2e-2));
            #[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
            for kernel in Kernel::ALL.into_iter().filter(|k| k.runs_here()) {
                let mut out = vec![f32::NAN; rows * d];
                (0..heads).for_each(|hd| int4::attend_for_kernel(kernel, &qkv, 3 * d, head(hd), t, rows, dh, &mut out, d, hd * dh));
                results.push((out, if kernel == Kernel::Float { 2e-4 } else { 2e-2 }));
            }
            #[cfg(all(feature = "accelerate", target_vendor = "apple"))]
            results.iter_mut().for_each(|r| r.1 = 2e-4);
            for r in 0..rows {
                for hd in 0..heads {
                    let row = |i: usize, part: usize| &qkv[i * 3 * d + part * d + hd * dh..][..dh];
                    let e: Vec<f64> = (0..t).map(|i| row(r, 0).iter().zip(row(i, 1)).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>().exp()).collect();
                    let sum: f64 = e.iter().sum();
                    for c in 0..dh {
                        let want: f64 = (0..t).map(|i| e[i] / sum * row(i, 2)[c] as f64).sum();
                        for (out, tolerance) in &results {
                            let got = out[r * d + hd * dh + c] as f64;
                            assert!((got - want).abs() < *tolerance, "t{t} row {r} head {hd} [{c}]: {got} vs {want}");
                        }
                    }
                }
            }
        }
    }
}
