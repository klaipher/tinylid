//! Integer kernels of aarch64: int8 activation rows x one panel of 8 outputs. Per group of k the products are summed in
//! int32, then scaled to f32 and added, so every kernel gives the same bits. Weights are 4-bit (`B4`, two a byte) or
//! int8; what a panel looks like for each kernel is in `Kernel`.
#![allow(unsafe_code, clippy::needless_range_loop)]

use super::int4::Kernel;
use super::integer::Rows;
use core::arch::aarch64::*;

/// `rows` x one panel: row r's 8 sums + bias at out + r * stride. `Kernel::Mmla` takes an even number of rows.
#[allow(clippy::too_many_arguments)]
pub fn panel<const B4: bool>(kernel: Kernel, x: &Rows, w: &[u8], s: &[f32], bias: &[f32; 8], out: &mut [f32], stride: usize) {
    let (rows, k, g) = (x.rows, x.k, x.group);
    assert!(rows > 0 && g > 0 && g % 16 == 0 && k % g == 0);
    assert!(x.q.len() >= rows * k && x.s.len() >= rows * (k / g));
    assert!(w.len() >= k * if B4 { 4 } else { 8 } && s.len() >= k / g * 8);
    assert!(out.len() >= (rows - 1) * stride + 8);
    assert!(kernel.runs_here());
    let (q, sa, w, s, b) = (x.q.as_ptr(), x.s.as_ptr(), w.as_ptr() as *const i8, s.as_ptr(), bias.as_ptr());
    let mut r = 0;
    // the most rows a kernel takes, then fewer
    macro_rules! go {
        ($f:ident, $n:literal $(, $t:literal)?) => {
            while rows - r >= $n {
                // SAFETY: the CPU has what the kernel needs (asserted); $n rows of k activations and of k / g
                // scales, a panel, 8 bias values and $n rows of 8 outputs are inside the slices (asserted above).
                unsafe { $f::<{ $n } $(, $t)?>(q.add(r * k), sa.add(r * (k / g)), w, s, k, g, b, out[r * stride..].as_mut_ptr(), stride) }
                r += $n;
            }
        };
    }
    match (kernel, B4) {
        (Kernel::Dot, true) => {
            go!(dot, 8, true);
            go!(dot, 4, true);
            go!(dot, 1, true);
        }
        (Kernel::Dot, false) => {
            go!(dot, 8, false);
            go!(dot, 4, false);
            go!(dot, 1, false);
        }
        (Kernel::Neon, true) => {
            go!(mla, 8);
            go!(mla, 4);
            go!(mla, 1);
        }
        (Kernel::Mmla, _) => {
            assert!(rows % 2 == 0);
            macro_rules! pairs {
                ($n:literal, $p:literal) => {
                    while rows - r >= $n {
                        // SAFETY: as above
                        unsafe { mmla::<$p, B4>(q.add(r * k), sa.add(r * (k / g)), w, s, k, g, b, out[r * stride..].as_mut_ptr(), stride) }
                        r += $n;
                    }
                };
            }
            pairs!(8, 4);
            pairs!(2, 1);
        }
        (Kernel::Neon, false) | (Kernel::Float, _) => unreachable!(),
    }
}

/// dotprod, `Kernel::Dot`: R rows. Per 16 k each row's 16 activations are in one register, used by lane (4 k each)
/// against 2 vectors of 4 outputs x 4 k; one accumulator per row and 4 outputs.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "dotprod")]
unsafe fn dot<const R: usize, const B4: bool>(a: *const i8, sa: *const f32, mut w: *const i8, s: *const f32, k: usize, g: usize, bias: *const f32, out: *mut f32, stride: usize) {
    // SAFETY: the caller's: R rows of k activations and k / g scales, a panel, 8 bias values, R rows of 8 outputs.
    unsafe {
        let high = vdupq_n_s8(0xf0u8 as i8);
        let mut sum = [[vdupq_n_f32(0.0); 2]; R];
        for c in 0..k / g {
            let mut acc = [[vdupq_n_s32(0); 2]; R];
            for kk in (c * g..(c + 1) * g).step_by(16) {
                let av: [int8x16_t; R] = core::array::from_fn(|r| vld1q_s8(a.add(r * k + kk)));
                // 4 k: their weights for outputs 0..4 and 4..8 against lane $l
                macro_rules! step {
                    ($w:expr, $l:literal) => {{
                        let (w0, w1) = $w;
                        for r in 0..R {
                            acc[r][0] = vdotq_laneq_s32::<$l>(acc[r][0], w0, av[r]);
                            acc[r][1] = vdotq_laneq_s32::<$l>(acc[r][1], w1, av[r]);
                        }
                    }};
                }
                let load = |i: usize| (vld1q_s8(w.add(i)), vld1q_s8(w.add(i + 16)));
                if B4 {
                    let (v0, v1) = load(0);
                    step!((vshlq_n_s8::<4>(v0), vshlq_n_s8::<4>(v1)), 0);
                    step!((vandq_s8(v0, high), vandq_s8(v1, high)), 1);
                    let (v0, v1) = load(32);
                    step!((vshlq_n_s8::<4>(v0), vshlq_n_s8::<4>(v1)), 2);
                    step!((vandq_s8(v0, high), vandq_s8(v1, high)), 3);
                    w = w.add(64);
                } else {
                    step!(load(0), 0);
                    step!(load(32), 1);
                    step!(load(64), 2);
                    step!(load(96), 3);
                    w = w.add(128);
                }
            }
            add_group(&mut sum, &acc, sa.add(c), k / g, s.add(c * 8));
        }
        store(&sum, bias, out, stride);
    }
}

/// Plain NEON, `Kernel::Neon`: R rows. Per 8 k each row's 8 activations are widened to int16 and used by lane against
/// one vector of the 8 outputs' weights. A product is at most 127 * 8, so an int16 lane takes 32 k; then it is added
/// into int32. The sums are shifted left by 4 at the end (the other kernels multiply weights times 16).
#[allow(clippy::too_many_arguments)]
unsafe fn mla<const R: usize>(a: *const i8, sa: *const f32, w: *const i8, s: *const f32, k: usize, g: usize, bias: *const f32, out: *mut f32, stride: usize) {
    macro_rules! mla_lane {
        ($acc:expr, $w:expr, $a:expr, $l:literal) => {
            // the intrinsic (`vmlaq_laneq_s16`) of two sign-extended vectors is turned back into dup + smlal + smlal2;
            // the element form takes v0..v15
            core::arch::asm!(concat!("mla {acc:v}.8h, {w:v}.8h, {a:v}.h[", $l, "]"), acc = inout(vreg) $acc, w = in(vreg) $w, a = in(vreg_low16) $a, options(pure, nomem, nostack))
        };
    }
    // SAFETY: as `dot`; g is a multiple of 16, so every read of 8 activations and 16 bytes of weights is inside.
    unsafe {
        let mut sum = [[vdupq_n_f32(0.0); 2]; R];
        for c in 0..k / g {
            let mut acc = [[vdupq_n_s32(0); 2]; R];
            for from in (c * g..(c + 1) * g).step_by(32) {
                let mut short = [vdupq_n_s16(0); R];
                for kk in (from..((c + 1) * g).min(from + 32)).step_by(8) {
                    let av: [int16x8_t; R] = core::array::from_fn(|r| vmovl_s8(vld1_s8(a.add(r * k + kk))));
                    macro_rules! four {
                        ($at:expr, $l0:literal, $l1:literal, $l2:literal, $l3:literal) => {{
                            let v = vld1q_s8(w.add($at));
                            let (lo, hi) = (vshrq_n_s8::<4>(vshlq_n_s8::<4>(v)), vshrq_n_s8::<4>(v));
                            let (w0, w2) = (vmovl_s8(vget_low_s8(lo)), vmovl_high_s8(lo));
                            let (w1, w3) = (vmovl_s8(vget_low_s8(hi)), vmovl_high_s8(hi));
                            for r in 0..R {
                                let mut s = short[r];
                                mla_lane!(s, w0, av[r], $l0);
                                mla_lane!(s, w1, av[r], $l1);
                                mla_lane!(s, w2, av[r], $l2);
                                mla_lane!(s, w3, av[r], $l3);
                                short[r] = s;
                            }
                        }};
                    }
                    four!(kk * 4, 0, 1, 2, 3);
                    four!(kk * 4 + 16, 4, 5, 6, 7);
                }
                for r in 0..R {
                    acc[r][0] = vaddw_s16(acc[r][0], vget_low_s16(short[r]));
                    acc[r][1] = vaddw_high_s16(acc[r][1], short[r]);
                }
            }
            let acc = acc.map(|a| a.map(|v| vshlq_n_s32::<4>(v)));
            add_group(&mut sum, &acc, sa.add(c), k / g, s.add(c * 8));
        }
        store(&sum, bias, out, stride);
    }
}

/// The sums of a group, scaled: sum[r] += acc[r] * (weight scales * row r's scale).
#[inline(always)]
unsafe fn add_group<const R: usize>(sum: &mut [[float32x4_t; 2]; R], acc: &[[int32x4_t; 2]; R], sa: *const f32, stride: usize, s: *const f32) {
    // SAFETY: the caller's: 8 weight scales, R activation scales `stride` apart.
    unsafe {
        let (s0, s1) = (vld1q_f32(s), vld1q_f32(s.add(4)));
        for r in 0..R {
            let x = *sa.add(r * stride);
            sum[r][0] = vfmaq_f32(sum[r][0], vcvtq_f32_s32(acc[r][0]), vmulq_n_f32(s0, x));
            sum[r][1] = vfmaq_f32(sum[r][1], vcvtq_f32_s32(acc[r][1]), vmulq_n_f32(s1, x));
        }
    }
}

#[inline(always)]
unsafe fn store<const R: usize>(sum: &[[float32x4_t; 2]; R], bias: *const f32, out: *mut f32, stride: usize) {
    // SAFETY: the caller's: 8 bias values, R rows of 8 outputs.
    unsafe {
        for r in 0..R {
            for h in 0..2 {
                vst1q_f32(out.add(r * stride + 4 * h), vaddq_f32(sum[r][h], vld1q_f32(bias.add(4 * h))));
            }
        }
    }
}

/// i8mm, `Kernel::Mmla`: P pairs of rows (their activations interleaved by 8). One smmla per row pair, output pair and
/// 8 k gives a 2 x 2 block: [row 0: outputs 0, 1 | row 1: outputs 0, 1].
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "i8mm")]
unsafe fn mmla<const P: usize, const B4: bool>(a: *const i8, sa: *const f32, mut w: *const i8, s: *const f32, k: usize, g: usize, bias: *const f32, out: *mut f32, stride: usize) {
    macro_rules! smmla {
        ($acc:expr, $a:expr, $w:expr) => {
            // the i8mm intrinsics are still unstable in core::arch
            core::arch::asm!("smmla {acc:v}.4s, {a:v}.16b, {w:v}.16b", acc = inout(vreg) $acc, a = in(vreg) $a, w = in(vreg) $w, options(pure, nomem, nostack))
        };
    }
    // SAFETY: as `dot`, for 2 P rows.
    unsafe {
        let ng = k / g;
        let high = vdupq_n_s8(0xf0u8 as i8);
        let mut sum = [[vdupq_n_f32(0.0); 4]; P];
        for c in 0..ng {
            let mut acc = [[vdupq_n_s32(0); 4]; P];
            for kk in (c * g..(c + 1) * g).step_by(16) {
                let load = |at: usize| -> [int8x16_t; 4] { core::array::from_fn(|p| vld1q_s8(w.add(at + 16 * p))) };
                let (w0, w1) = if B4 {
                    let v = load(0);
                    (v.map(|v| vshlq_n_s8::<4>(v)), v.map(|v| vandq_s8(v, high)))
                } else {
                    (load(0), load(64))
                };
                w = w.add(if B4 { 64 } else { 128 });
                for r in 0..P {
                    let ap = a.add((r * k + kk) * 2);
                    let (a0, a1) = (vld1q_s8(ap), vld1q_s8(ap.add(16)));
                    for p in 0..4 {
                        smmla!(acc[r][p], a0, w0[p]);
                        smmla!(acc[r][p], a1, w1[p]);
                    }
                }
            }
            for r in 0..P {
                let sa = sa.add(2 * r * ng + c);
                let sa = vcombine_f32(vdup_n_f32(*sa), vdup_n_f32(*sa.add(ng)));
                for p in 0..4 {
                    let s = vld1_f32(s.add(c * 8 + 2 * p));
                    sum[r][p] = vfmaq_f32(sum[r][p], vcvtq_f32_s32(acc[r][p]), vmulq_f32(sa, vcombine_f32(s, s)));
                }
            }
        }
        for r in 0..P {
            for h in 0..2 {
                let (t0, t1) = (vreinterpretq_f64_f32(sum[r][2 * h]), vreinterpretq_f64_f32(sum[r][2 * h + 1]));
                let b = vld1q_f32(bias.add(4 * h));
                let o = out.add(2 * r * stride + 4 * h);
                vst1q_f32(o, vaddq_f32(vreinterpretq_f32_f64(vzip1q_f64(t0, t1)), b));
                vst1q_f32(o.add(stride), vaddq_f32(vreinterpretq_f32_f64(vzip2q_f64(t0, t1)), b));
            }
        }
    }
}

/// The largest |x| (0 without any; NaN doesn't count).
pub fn absmax(x: &[f32]) -> f32 {
    let (blocks, rest) = x.as_chunks::<16>();
    // SAFETY: NEON is mandatory on aarch64; a block holds 16 values.
    let m = unsafe {
        let mut m = [vdupq_n_f32(0.0); 4];
        for b in blocks {
            for i in 0..4 {
                m[i] = vmaxnmq_f32(m[i], vabsq_f32(vld1q_f32(b.as_ptr().add(4 * i))));
            }
        }
        vmaxnmvq_f32(vmaxnmq_f32(vmaxnmq_f32(m[0], m[1]), vmaxnmq_f32(m[2], m[3])))
    };
    rest.iter().fold(m, |m, v| m.max(v.abs()))
}

/// 16 values times `inv`, rounded half away from zero, to int8.
#[inline(always)]
pub fn quantize16(x: &[f32; 16], inv: f32) -> [i8; 16] {
    let mut out = [0; 16];
    // SAFETY: NEON is mandatory on aarch64; x and out hold 16 values.
    unsafe {
        let v: [int32x4_t; 4] = core::array::from_fn(|i| vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(x.as_ptr().add(4 * i)), inv)));
        let half = |a, b| vqmovn_s16(vcombine_s16(vqmovn_s32(a), vqmovn_s32(b)));
        vst1q_s8(out.as_mut_ptr(), vcombine_s8(half(v[0], v[1]), half(v[2], v[3])));
    }
    out
}
