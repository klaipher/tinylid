//! The passes' functions of one value or one row (exp, ln, GELU, softmax, layer norm): NEON on aarch64, loops LLVM
//! vectorizes elsewhere.

#[cfg(not(feature = "std"))]
use crate::compat::F32Ext;

/// exp for x <= ~88 via 2^x = 2^i * 2^f with a degree-5 polynomial (rel. err < 9e-5, largest as x log2 e
/// nears the next integer; the same coefficients the detector has always used).
/// Branch-free so loops over it vectorize, unlike the libm call.
#[inline(always)]
#[allow(clippy::approx_constant)] // polynomial coefficients, not ln 2
pub fn exp(x: f32) -> f32 {
    let t = (x * core::f32::consts::LOG2_E).clamp(-126.0, 126.0);
    #[cfg(not(target_arch = "x86_64"))]
    let i = t.floor();
    // floor without SSE4.1 (a libm call): t rounded to an integer by adding and taking away 1.5 * 2^23 (exact for
    // |t| < 2^22), one less if that rounded up; the same bits (for t = -0, f below is the same 0)
    #[cfg(target_arch = "x86_64")]
    let i = {
        let r = (t + 12_582_912.0) - 12_582_912.0;
        if r > t { r - 1.0 } else { r }
    };
    let f = t - i;
    let p = 1.0 + f * (0.693_147_2 + f * (0.240_226_5 + f * (0.055_504_11 + f * (0.009_618_129 + f * 0.001_333_355))));
    // 2^i: the biased exponent i + 127 (an integer in 1..=253) read off the mantissa of i + 127 + 2^23, which is exact;
    // the same bits as `(i as i32 + 127) << 23`, but a saturating float -> int cast does not vectorize
    f32::from_bits(((i + 127.0 + 8_388_608.0).to_bits() - 0x4b00_0000) << 23) * p
}

/// ln for x > 0 (normal): x = m 2^e with m in [sqrt(1/2), sqrt 2), ln m = 2 atanh(s), s = (m - 1) / (m + 1), as an odd
/// series to s^11 (|s| < 0.172: rel. err < 1e-8). Branch-free so loops over it vectorize, unlike the libm call.
#[inline(always)]
pub fn ln(x: f32) -> f32 {
    let b = x.to_bits();
    // exponent relative to sqrt(1/2), so the mantissa lands in [sqrt(1/2), sqrt 2)
    let e = ((b.wrapping_sub(0x3f35_04f3)) as i32) >> 23;
    let m = f32::from_bits(b.wrapping_sub((e as u32) << 23));
    let s = (m - 1.0) / (m + 1.0);
    let z = s * s;
    let p = 2.0 + z * (0.666_666_7 + z * (0.4 + z * (0.285_714_3 + z * (0.222_222_2 + z * 0.181_818_2))));
    e as f32 * core::f32::consts::LN_2 + s * p
}

/// Steps on 16 values (4 vectors) in lockstep: with one vector at a time the CPU waits for each multiply-add before the
/// next.
#[cfg(target_arch = "aarch64")]
mod neon {
    pub use super::super::reg::{f32x16 as load, put_f32x16 as store};
    use core::arch::aarch64::*;
    use core::array::from_fn;

    /// 16 values.
    pub type V = [float32x4_t; 4];

    #[inline]
    #[target_feature(enable = "neon")]
    pub fn all(v: f32) -> float32x4_t {
        vdupq_n_f32(v)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub fn sum(v: V) -> f32 {
        vaddvq_f32(vaddq_f32(vaddq_f32(v[0], v[1]), vaddq_f32(v[2], v[3])))
    }

    /// A polynomial in x: `top`, then the coefficients of the lower powers down to the constant.
    #[inline]
    #[target_feature(enable = "neon")]
    pub fn poly<const N: usize>(x: V, top: f32, rest: &'static [f32; N]) -> V {
        let mut p = [all(top); 4];
        for k in rest {
            let k = all(*k);
            for i in 0..4 {
                p[i] = vfmaq_f32(k, p[i], x[i]);
            }
        }
        p
    }

    /// 2^t for t <= 126, from -126 up (less counts as -126), as `exp`.
    #[inline]
    #[target_feature(enable = "neon")]
    #[allow(clippy::approx_constant)] // polynomial coefficients, not ln 2
    pub fn pow2(t: V) -> V {
        let t: V = from_fn(|i| vmaxq_f32(t[i], all(-126.0)));
        let n: V = from_fn(|i| vrndmq_f32(t[i]));
        let p = poly(from_fn(|i| vsubq_f32(t[i], n[i])), 0.001_333_355, &[0.009_618_129, 0.055_504_11, 0.240_226_5, 0.693_147_2, 1.0]);
        from_fn(|i| vmulq_f32(vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(n[i]), vdupq_n_s32(127)))), p[i]))
    }
}

/// In-place softmax over `x`, vectorized on aarch64 (4 vectors in lockstep).
pub fn softmax_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    #[allow(unsafe_code)]
    {
        use core::arch::aarch64::*;
        use core::array::from_fn;
        use neon::{V, all, load, pow2, store, sum};
        #[target_feature(enable = "neon")]
        fn run(x: &mut [f32]) {
            let (blocks, rest) = x.as_chunks_mut::<16>();
            // 1. max
            let mut m = [all(f32::MIN); 4];
            for c in blocks.iter() {
                let v = load(c);
                m = from_fn(|i| vmaxq_f32(m[i], v[i]));
            }
            let max = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m[0], m[1]), vmaxq_f32(m[2], m[3])));
            let max = rest.iter().fold(max, |m, &v| if v > m { v } else { m });
            // 2. exp(v - max) and sum
            let mut s: V = [all(0.0); 4];
            let all_max = all(max);
            for c in blocks.iter_mut() {
                let v = load(c);
                let e = pow2(from_fn(|i| vmulq_f32(vsubq_f32(v[i], all_max), all(core::f32::consts::LOG2_E))));
                store(c, &e);
                s = from_fn(|i| vaddq_f32(s[i], e[i]));
            }
            let mut sum = sum(s);
            for v in rest.iter_mut() {
                let e = exp(*v - max);
                *v = e;
                sum += e;
            }
            // 3. normalize
            let inv = 1.0 / sum;
            for c in blocks {
                let v = load(c);
                store(c, &from_fn(|i| vmulq_f32(v[i], all(inv))));
            }
            for v in rest {
                *v *= inv;
            }
        }
        // SAFETY: NEON is mandatory on aarch64.
        unsafe { run(x) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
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
}

/// Exact GELU in place, vectorized on aarch64 (4 vectors in lockstep): 0.5 x (1 + erf(x / sqrt 2)).
pub fn gelu_inplace(x: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    #[allow(unsafe_code)]
    {
        use core::arch::aarch64::*;
        use core::array::from_fn;
        use neon::{V, all, load, poly, pow2, store};
        #[target_feature(enable = "neon")]
        fn run(x: &mut [f32]) {
            let (blocks, rest) = x.as_chunks_mut::<16>();
            let one = all(1.0);
            for c in blocks {
                let x = load(c);
                let z: V = from_fn(|i| vmulq_f32(x[i], all(core::f32::consts::FRAC_1_SQRT_2)));
                let t: V = from_fn(|i| vdivq_f32(one, vfmaq_f32(one, all(0.327_591_1), vabsq_f32(z[i]))));
                // exp(-z^2)
                let zz: V = from_fn(|i| vmulq_f32(z[i], z[i]));
                let e = pow2(from_fn(|i| vmulq_f32(zz[i], all(-core::f32::consts::LOG2_E))));
                let q = poly(t, 1.061_405_4, &[-1.453_152, 1.421_413_7, -0.284_496_74, 0.254_829_6]);
                store(c, &from_fn(|i| {
                    let erf = vfmsq_f32(one, vmulq_f32(t[i], q[i]), e[i]);
                    // copysign(erf, z) via sign bit of z
                    let sign = vandq_u32(vreinterpretq_u32_f32(z[i]), vdupq_n_u32(0x8000_0000));
                    let erf = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(erf), sign));
                    vmulq_f32(vmulq_f32(all(0.5), x[i]), vaddq_f32(one, erf))
                }));
            }
            rest.iter_mut().for_each(|v| *v = gelu(*v));
        }
        // SAFETY: NEON is mandatory on aarch64.
        unsafe { run(x) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    x.iter_mut().for_each(|v| *v = gelu(*v));
}

/// GELU of one value.
#[inline(always)]
fn gelu(v: f32) -> f32 {
    let z = v * core::f32::consts::FRAC_1_SQRT_2;
    let t = 1.0 / (1.0 + 0.327_591_1 * z.abs());
    let poly = t * (0.254_829_6 + t * (-0.284_496_74 + t * (1.421_413_7 + t * (-1.453_152 + t * 1.061_405_4))));
    let erf = 1.0 - poly * exp(-z * z);
    0.5 * v * (1.0 + if z < 0.0 { -erf } else { erf })
}

/// LayerNorm (eps 1e-5) over each row of length `d` in `x`, vectorized on aarch64.
pub fn layer_norm_inplace(x: &mut [f32], d: usize, w: &[f32], b: &[f32]) {
    assert!(w.len() == d && b.len() == d);
    let inv_d = 1.0 / d as f32;
    #[cfg(target_arch = "aarch64")]
    #[allow(unsafe_code)]
    {
        use core::arch::aarch64::*;
        use core::array::from_fn;
        use neon::{V, all, load, store, sum};
        #[target_feature(enable = "neon")]
        fn run(x: &mut [f32], d: usize, w: &[f32], b: &[f32], inv_d: f32) {
            let ((w, w_rest), (b, b_rest)) = (w.as_chunks::<16>(), b.as_chunks::<16>());
            for r in x.chunks_exact_mut(d) {
                let (blocks, rest) = r.as_chunks_mut::<16>();
                let mut s: V = [all(0.0); 4];
                for c in blocks.iter() {
                    let v = load(c);
                    s = from_fn(|i| vaddq_f32(s[i], v[i]));
                }
                let mean = rest.iter().fold(sum(s), |s, v| s + v) * inv_d;
                let mut q: V = [all(0.0); 4];
                for c in blocks.iter() {
                    let v = load(c);
                    q = from_fn(|i| {
                        let a = vsubq_f32(v[i], all(mean));
                        vfmaq_f32(q[i], a, a)
                    });
                }
                let var = rest.iter().fold(sum(q), |s, v| s + (v - mean) * (v - mean));
                let inv = 1.0 / (var * inv_d + 1e-5).sqrt();
                for ((c, w), b) in blocks.iter_mut().zip(w).zip(b) {
                    let (v, w, b) = (load(c), load(w), load(b));
                    store(c, &from_fn(|i| vfmaq_f32(b[i], vmulq_f32(vsubq_f32(v[i], all(mean)), all(inv)), w[i])));
                }
                for ((v, w), b) in rest.iter_mut().zip(w_rest).zip(b_rest) {
                    *v = (*v - mean) * inv * w + b;
                }
            }
        }
        // SAFETY: NEON is mandatory on aarch64.
        unsafe { run(x, d, w, b, inv_d) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for r in x.chunks_exact_mut(d) {
        let mean = r.iter().sum::<f32>() * inv_d;
        let var = r.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() * inv_d;
        let inv = 1.0 / (var + 1e-5).sqrt();
        for ((v, w), b) in r.iter_mut().zip(w).zip(b) {
            *v = (*v - mean) * inv * w + b;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(n: usize) -> impl Iterator<Item = f32> {
        (0..n).map(move |i| ((i * 7919) % 20_011) as f32 / 20_011.0 * 2.0 - 1.0)
    }

    /// Every function against its plain f64 form, for lengths with and without a tail after the vector loop.
    #[test]
    fn vector_functions_match_the_plain_ones() {
        for x in values(4000).map(|v| v * 80.0) {
            assert!((exp(x) as f64 / (x as f64).exp() - 1.0).abs() < 1e-4, "exp {x}");
        }
        for x in values(4000).map(|v| 10f32.powf(v * 10.0)) {
            assert!((ln(x) as f64 - (x as f64).ln()).abs() < 3e-7 * (1.0 + (x as f64).ln().abs()), "ln {x}");
        }
        for n in [1, 7, 16, 60, 384, 401] {
            let x: Vec<f32> = values(n).map(|v| v * 6.0).collect();
            let mut y = x.clone();
            gelu_inplace(&mut y);
            for (&x, &y) in x.iter().zip(&y) {
                let z = (x as f64 / 2f64.sqrt()).abs();
                let t = 1.0 / (1.0 + 0.3275911 * z);
                let erf = 1.0 - t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) * (-z * z).exp();
                let want = 0.5 * x as f64 * (1.0 + if x < 0.0 { -erf } else { erf });
                assert!((y as f64 - want).abs() < 3e-5, "gelu {x}: {y} vs {want}");
            }
            let mut y = x.clone();
            softmax_inplace(&mut y);
            let sum: f64 = x.iter().map(|&v| (v as f64).exp()).sum();
            assert!(x.iter().zip(&y).all(|(&x, &y)| (y as f64 - (x as f64).exp() / sum).abs() < 1e-4 * (x as f64).exp() / sum), "softmax {n}");
            let (w, b): (Vec<f32>, Vec<f32>) = (values(n).map(|v| v + 1.5).collect(), values(n).map(|v| v * 0.3).collect());
            let mut rows = [&x[..], &x[..]].concat(); // two rows
            rows[n..].iter_mut().for_each(|v| *v = *v * 3.0 + 1.0);
            let want: Vec<f64> = rows.chunks(n).flat_map(|r| {
                let mean = r.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
                let var = r.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n as f64;
                r.iter().zip(&w).zip(&b).map(|((&v, &w), &b)| (v as f64 - mean) / (var + 1e-5).sqrt() * w as f64 + b as f64).collect::<Vec<_>>()
            }).collect();
            layer_norm_inplace(&mut rows, n, &w, &b);
            assert!(rows.iter().zip(&want).all(|(&g, &w)| (g as f64 - w).abs() < 1e-5), "layer norm {n}");
        }
    }
}
