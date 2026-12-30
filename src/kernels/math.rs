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

/// In-place softmax over `x`, vectorized on aarch64 (4 vectors in lockstep).
pub fn softmax_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    #[allow(unsafe_code, clippy::multiple_unsafe_ops_per_block, clippy::approx_constant)] // one intrinsic sequence, one SAFETY
    // SAFETY: NEON is mandatory on aarch64; all accesses are within x's bounds.
    unsafe {
        use core::arch::aarch64::*;
        let n = x.len();
        let n16 = n / 16 * 16;
        let ptr = x.as_mut_ptr();
        // 1. max
        let mut m0 = vdupq_n_f32(f32::MIN);
        let mut m1 = m0;
        let mut m2 = m0;
        let mut m3 = m0;
        let mut p = ptr;
        let end16 = ptr.add(n16);
        while p < end16 {
            m0 = vmaxq_f32(m0, vld1q_f32(p));
            m1 = vmaxq_f32(m1, vld1q_f32(p.add(4)));
            m2 = vmaxq_f32(m2, vld1q_f32(p.add(8)));
            m3 = vmaxq_f32(m3, vld1q_f32(p.add(12)));
            p = p.add(16);
        }
        let mut max = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
        for &v in &x[n16..] {
            if v > max {
                max = v;
            }
        }
        // 2. exp(v - max) and sum
        let f = |v: f32| vdupq_n_f32(v);
        let v_max = f(max);
        let v_log2e = f(core::f32::consts::LOG2_E);
        let v_n126 = f(-126.0);
        let v_127 = vdupq_n_s32(127);
        let mut s0 = f(0.0);
        let mut s1 = s0;
        let mut s2 = s0;
        let mut s3 = s0;
        p = ptr;
        while p < end16 {
            let v0 = vsubq_f32(vld1q_f32(p), v_max);
            let v1 = vsubq_f32(vld1q_f32(p.add(4)), v_max);
            let v2 = vsubq_f32(vld1q_f32(p.add(8)), v_max);
            let v3 = vsubq_f32(vld1q_f32(p.add(12)), v_max);
            let t0 = vmaxq_f32(vmulq_f32(v0, v_log2e), v_n126);
            let t1 = vmaxq_f32(vmulq_f32(v1, v_log2e), v_n126);
            let t2 = vmaxq_f32(vmulq_f32(v2, v_log2e), v_n126);
            let t3 = vmaxq_f32(vmulq_f32(v3, v_log2e), v_n126);
            let i0 = vrndmq_f32(t0);
            let i1 = vrndmq_f32(t1);
            let i2 = vrndmq_f32(t2);
            let i3 = vrndmq_f32(t3);
            let fr0 = vsubq_f32(t0, i0);
            let fr1 = vsubq_f32(t1, i1);
            let fr2 = vsubq_f32(t2, i2);
            let fr3 = vsubq_f32(t3, i3);
            let mut p0 = f(0.001_333_355);
            let mut p1 = p0;
            let mut p2 = p0;
            let mut p3 = p0;
            for k in [0.009_618_129, 0.055_504_11, 0.240_226_5, 0.693_147_2, 1.0] {
                let ck = f(k);
                p0 = vfmaq_f32(ck, p0, fr0);
                p1 = vfmaq_f32(ck, p1, fr1);
                p2 = vfmaq_f32(ck, p2, fr2);
                p3 = vfmaq_f32(ck, p3, fr3);
            }
            let e0 = vmulq_f32(vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(i0), v_127))), p0);
            let e1 = vmulq_f32(vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(i1), v_127))), p1);
            let e2 = vmulq_f32(vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(i2), v_127))), p2);
            let e3 = vmulq_f32(vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(i3), v_127))), p3);
            vst1q_f32(p, e0);
            vst1q_f32(p.add(4), e1);
            vst1q_f32(p.add(8), e2);
            vst1q_f32(p.add(12), e3);
            s0 = vaddq_f32(s0, e0);
            s1 = vaddq_f32(s1, e1);
            s2 = vaddq_f32(s2, e2);
            s3 = vaddq_f32(s3, e3);
            p = p.add(16);
        }
        let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
        for v in &mut x[n16..] {
            let e = exp(*v - max);
            *v = e;
            sum += e;
        }
        // 3. normalize
        let inv = 1.0 / sum;
        let v_inv = f(inv);
        p = ptr;
        while p < end16 {
            vst1q_f32(p, vmulq_f32(vld1q_f32(p), v_inv));
            vst1q_f32(p.add(4), vmulq_f32(vld1q_f32(p.add(4)), v_inv));
            vst1q_f32(p.add(8), vmulq_f32(vld1q_f32(p.add(8)), v_inv));
            vst1q_f32(p.add(12), vmulq_f32(vld1q_f32(p.add(12)), v_inv));
            p = p.add(16);
        }
        for v in &mut x[n16..] {
            *v *= inv;
        }
        return;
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
    #[allow(unsafe_code, clippy::multiple_unsafe_ops_per_block, clippy::approx_constant)] // one intrinsic sequence, one SAFETY
    // SAFETY: NEON is mandatory on aarch64; all accesses are within x's bounds.
    unsafe {
        use core::arch::aarch64::*;
        let n = x.len();
        let n16 = n / 16 * 16;
        let ptr = x.as_mut_ptr();
        let f = |v: f32| vdupq_n_f32(v);
        let v_inv_sqrt2 = f(core::f32::consts::FRAC_1_SQRT_2);
        let v_p = f(0.327_591_1);
        let v_one = f(1.0);
        let v_half = f(0.5);
        let v_nlog2e = f(-core::f32::consts::LOG2_E);
        let v_n126 = f(-126.0);
        let v_127 = vdupq_n_s32(127);
        let v_sign = vdupq_n_u32(0x8000_0000);

        let mut p = ptr;
        let end16 = ptr.add(n16);
        while p < end16 {
            let x0 = vld1q_f32(p);
            let x1 = vld1q_f32(p.add(4));
            let x2 = vld1q_f32(p.add(8));
            let x3 = vld1q_f32(p.add(12));

            let z0 = vmulq_f32(x0, v_inv_sqrt2);
            let z1 = vmulq_f32(x1, v_inv_sqrt2);
            let z2 = vmulq_f32(x2, v_inv_sqrt2);
            let z3 = vmulq_f32(x3, v_inv_sqrt2);

            let az0 = vabsq_f32(z0);
            let az1 = vabsq_f32(z1);
            let az2 = vabsq_f32(z2);
            let az3 = vabsq_f32(z3);

            let t0 = vdivq_f32(v_one, vfmaq_f32(v_one, v_p, az0));
            let t1 = vdivq_f32(v_one, vfmaq_f32(v_one, v_p, az1));
            let t2 = vdivq_f32(v_one, vfmaq_f32(v_one, v_p, az2));
            let t3 = vdivq_f32(v_one, vfmaq_f32(v_one, v_p, az3));

            // exp(-z^2)
            let et0 = vmaxq_f32(vmulq_f32(vmulq_f32(z0, z0), v_nlog2e), v_n126);
            let et1 = vmaxq_f32(vmulq_f32(vmulq_f32(z1, z1), v_nlog2e), v_n126);
            let et2 = vmaxq_f32(vmulq_f32(vmulq_f32(z2, z2), v_nlog2e), v_n126);
            let et3 = vmaxq_f32(vmulq_f32(vmulq_f32(z3, z3), v_nlog2e), v_n126);
            let ei0 = vrndmq_f32(et0);
            let ei1 = vrndmq_f32(et1);
            let ei2 = vrndmq_f32(et2);
            let ei3 = vrndmq_f32(et3);
            let ef0 = vsubq_f32(et0, ei0);
            let ef1 = vsubq_f32(et1, ei1);
            let ef2 = vsubq_f32(et2, ei2);
            let ef3 = vsubq_f32(et3, ei3);
            let mut ep0 = f(0.001_333_355);
            let mut ep1 = ep0;
            let mut ep2 = ep0;
            let mut ep3 = ep0;
            for k in [0.009_618_129, 0.055_504_11, 0.240_226_5, 0.693_147_2, 1.0] {
                let ck = f(k);
                ep0 = vfmaq_f32(ck, ep0, ef0);
                ep1 = vfmaq_f32(ck, ep1, ef1);
                ep2 = vfmaq_f32(ck, ep2, ef2);
                ep3 = vfmaq_f32(ck, ep3, ef3);
            }
            let e0 = vmulq_f32(vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(ei0), v_127))), ep0);
            let e1 = vmulq_f32(vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(ei1), v_127))), ep1);
            let e2 = vmulq_f32(vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(ei2), v_127))), ep2);
            let e3 = vmulq_f32(vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(ei3), v_127))), ep3);

            // poly(t)
            let mut q0 = f(1.061_405_4);
            let mut q1 = q0;
            let mut q2 = q0;
            let mut q3 = q0;
            for k in [-1.453_152, 1.421_413_7, -0.284_496_74, 0.254_829_6] {
                let ck = f(k);
                q0 = vfmaq_f32(ck, q0, t0);
                q1 = vfmaq_f32(ck, q1, t1);
                q2 = vfmaq_f32(ck, q2, t2);
                q3 = vfmaq_f32(ck, q3, t3);
            }
            let erf0 = vfmsq_f32(v_one, vmulq_f32(t0, q0), e0);
            let erf1 = vfmsq_f32(v_one, vmulq_f32(t1, q1), e1);
            let erf2 = vfmsq_f32(v_one, vmulq_f32(t2, q2), e2);
            let erf3 = vfmsq_f32(v_one, vmulq_f32(t3, q3), e3);

            // copysign(erf, z) via sign bit of z
            let s0 = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(erf0), vandq_u32(vreinterpretq_u32_f32(z0), v_sign)));
            let s1 = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(erf1), vandq_u32(vreinterpretq_u32_f32(z1), v_sign)));
            let s2 = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(erf2), vandq_u32(vreinterpretq_u32_f32(z2), v_sign)));
            let s3 = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(erf3), vandq_u32(vreinterpretq_u32_f32(z3), v_sign)));

            vst1q_f32(p, vmulq_f32(vmulq_f32(v_half, x0), vaddq_f32(v_one, s0)));
            vst1q_f32(p.add(4), vmulq_f32(vmulq_f32(v_half, x1), vaddq_f32(v_one, s1)));
            vst1q_f32(p.add(8), vmulq_f32(vmulq_f32(v_half, x2), vaddq_f32(v_one, s2)));
            vst1q_f32(p.add(12), vmulq_f32(vmulq_f32(v_half, x3), vaddq_f32(v_one, s3)));
            p = p.add(16);
        }
        for v in &mut x[n16..] {
            let z = *v * core::f32::consts::FRAC_1_SQRT_2;
            let t = 1.0 / (1.0 + 0.327_591_1 * z.abs());
            let poly = t * (0.254_829_6 + t * (-0.284_496_74 + t * (1.421_413_7 + t * (-1.453_152 + t * 1.061_405_4))));
            let erf = 1.0 - poly * exp(-z * z);
            *v = 0.5 * *v * (1.0 + if z < 0.0 { -erf } else { erf });
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    for v in x.iter_mut() {
        let z = *v * core::f32::consts::FRAC_1_SQRT_2;
        let t = 1.0 / (1.0 + 0.327_591_1 * z.abs());
        let poly = t * (0.254_829_6 + t * (-0.284_496_74 + t * (1.421_413_7 + t * (-1.453_152 + t * 1.061_405_4))));
        let erf = 1.0 - poly * exp(-z * z);
        *v = 0.5 * *v * (1.0 + if z < 0.0 { -erf } else { erf });
    }
}

/// LayerNorm (eps 1e-5) over each row of length `d` in `x`, vectorized on aarch64.
pub fn layer_norm_inplace(x: &mut [f32], d: usize, w: &[f32], b: &[f32]) {
    assert!(w.len() == d && b.len() == d);
    let inv_d = 1.0 / d as f32;
    #[cfg(target_arch = "aarch64")]
    #[allow(unsafe_code, clippy::multiple_unsafe_ops_per_block)] // one intrinsic sequence, one SAFETY
    // SAFETY: NEON is mandatory on aarch64; every row has length d == w.len() == b.len().
    unsafe {
        use core::arch::aarch64::*;
        let d16 = d / 16 * 16;
        let wp = w.as_ptr();
        let bp = b.as_ptr();
        for r in x.chunks_exact_mut(d) {
            let rp = r.as_mut_ptr();
            let mut s0 = vdupq_n_f32(0.0);
            let mut s1 = s0;
            let mut s2 = s0;
            let mut s3 = s0;
            let mut p = rp as *const f32;
            let end16 = p.add(d16);
            while p < end16 {
                s0 = vaddq_f32(s0, vld1q_f32(p));
                s1 = vaddq_f32(s1, vld1q_f32(p.add(4)));
                s2 = vaddq_f32(s2, vld1q_f32(p.add(8)));
                s3 = vaddq_f32(s3, vld1q_f32(p.add(12)));
                p = p.add(16);
            }
            let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
            for &v in &r[d16..] {
                sum += v;
            }
            let mean = sum * inv_d;
            let v_mean = vdupq_n_f32(mean);
            let mut q0 = vdupq_n_f32(0.0);
            let mut q1 = q0;
            let mut q2 = q0;
            let mut q3 = q0;
            p = rp as *const f32;
            while p < end16 {
                let a0 = vsubq_f32(vld1q_f32(p), v_mean);
                let a1 = vsubq_f32(vld1q_f32(p.add(4)), v_mean);
                let a2 = vsubq_f32(vld1q_f32(p.add(8)), v_mean);
                let a3 = vsubq_f32(vld1q_f32(p.add(12)), v_mean);
                q0 = vfmaq_f32(q0, a0, a0);
                q1 = vfmaq_f32(q1, a1, a1);
                q2 = vfmaq_f32(q2, a2, a2);
                q3 = vfmaq_f32(q3, a3, a3);
                p = p.add(16);
            }
            let mut var = vaddvq_f32(vaddq_f32(vaddq_f32(q0, q1), vaddq_f32(q2, q3)));
            for &v in &r[d16..] {
                let t = v - mean;
                var += t * t;
            }
            let inv = 1.0 / (var * inv_d + 1e-5).sqrt();
            let v_inv = vdupq_n_f32(inv);
            let mut mp = rp;
            let mut wq = wp;
            let mut bq = bp;
            let end_m = rp.add(d16);
            while mp < end_m {
                let a0 = vmulq_f32(vsubq_f32(vld1q_f32(mp), v_mean), v_inv);
                let a1 = vmulq_f32(vsubq_f32(vld1q_f32(mp.add(4)), v_mean), v_inv);
                let a2 = vmulq_f32(vsubq_f32(vld1q_f32(mp.add(8)), v_mean), v_inv);
                let a3 = vmulq_f32(vsubq_f32(vld1q_f32(mp.add(12)), v_mean), v_inv);
                vst1q_f32(mp, vfmaq_f32(vld1q_f32(bq), a0, vld1q_f32(wq)));
                vst1q_f32(mp.add(4), vfmaq_f32(vld1q_f32(bq.add(4)), a1, vld1q_f32(wq.add(4))));
                vst1q_f32(mp.add(8), vfmaq_f32(vld1q_f32(bq.add(8)), a2, vld1q_f32(wq.add(8))));
                vst1q_f32(mp.add(12), vfmaq_f32(vld1q_f32(bq.add(12)), a3, vld1q_f32(wq.add(12))));
                mp = mp.add(16);
                wq = wq.add(16);
                bq = bq.add(16);
            }
            for ((v, &wv), &bv) in r[d16..].iter_mut().zip(&w[d16..]).zip(&b[d16..]) {
                *v = (*v - mean) * inv * wv + bv;
            }
        }
        return;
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
