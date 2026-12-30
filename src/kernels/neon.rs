//! Integer kernels of aarch64: int8 activation rows x one panel of 8 outputs. Per group of k the products are summed in
//! int32, then scaled to f32 and added, so every kernel gives the same bits. Weights are 4-bit (`B4`, two a byte) or
//! int8; what a panel looks like for each kernel is in `Kernel`.
#![allow(unsafe_code, clippy::needless_range_loop)]

use super::int4::Kernel;
use super::integer::Rows;
use core::arch::aarch64::*;

// The loads and stores are the only places with a pointer: each takes the array it reads or writes. Intrinsics on
// values are safe inside the functions that enable NEON.

#[inline]
#[target_feature(enable = "neon")]
fn ld_u8(v: &[u8; 16]) -> int8x16_t {
    // SAFETY: 16 bytes of a live array.
    vreinterpretq_s8_u8(unsafe { vld1q_u8(v.as_ptr()) })
}

#[inline]
#[target_feature(enable = "neon")]
fn ld_s8(v: &[i8; 16]) -> int8x16_t {
    // SAFETY: 16 bytes of a live array.
    unsafe { vld1q_s8(v.as_ptr()) }
}

#[inline]
#[target_feature(enable = "neon")]
fn ld_s8_half(v: &[i8; 8]) -> int8x8_t {
    // SAFETY: 8 bytes of a live array.
    unsafe { vld1_s8(v.as_ptr()) }
}

#[inline]
#[target_feature(enable = "neon")]
fn ld_f32(v: &[f32; 4]) -> float32x4_t {
    // SAFETY: 4 values of a live array.
    unsafe { vld1q_f32(v.as_ptr()) }
}

#[inline]
#[target_feature(enable = "neon")]
fn ld_f32_half(v: &[f32; 2]) -> float32x2_t {
    // SAFETY: 2 values of a live array.
    unsafe { vld1_f32(v.as_ptr()) }
}

#[inline]
#[target_feature(enable = "neon")]
fn st_f32(to: &mut [f32; 4], v: float32x4_t) {
    // SAFETY: 4 values of a live array.
    unsafe { vst1q_f32(to.as_mut_ptr(), v) }
}

/// The first `N` values of `v`; panics when there are fewer.
#[inline(always)]
fn array<T, const N: usize>(v: &[T]) -> &[T; N] {
    match v.first_chunk() {
        Some(a) => a,
        None => panic!("a kernel's slice is too short"),
    }
}

/// `R` rows of `len` values, each as whole blocks of `N`.
#[inline(always)]
fn rows<T, const R: usize, const N: usize>(a: &[T], len: usize) -> [&[[T; N]]; R] {
    core::array::from_fn(|r| a[r * len..][..len].as_chunks::<N>().0)
}

/// `rows` x one panel: row r's 8 sums + bias at out + r * stride. `Kernel::Mmla` takes an even number of rows.
#[allow(clippy::too_many_arguments)]
pub fn panel<const B4: bool>(kernel: Kernel, x: &Rows, w: &[u8], s: &[f32], bias: &[f32; 8], out: &mut [f32], stride: usize) {
    let (rows, k, g) = (x.rows, x.k, x.group);
    assert!(rows > 0 && g > 0 && g % 16 == 0 && k % g == 0);
    assert!(x.q.len() >= rows * k && x.s.len() >= rows * (k / g));
    assert!(w.len() >= k * if B4 { 4 } else { 8 } && s.len() >= k / g * 8);
    assert!(out.len() >= (rows - 1) * stride + 8);
    assert!(kernel.runs_here());
    let q = x.q.as_slice();
    let sa = x.s.as_slice();
    let mut r = 0;
    // the most rows a kernel takes, then fewer
    macro_rules! go {
        ($f:ident, $n:literal) => {
            while rows - r >= $n {
                // SAFETY: NEON is mandatory on aarch64.
                unsafe { $f::<$n>(&q[r * k..], &sa[r * (k / g)..], w, s, k, g, bias, &mut out[r * stride..], stride) }
                r += $n;
            }
        };
    }
    // the dot kernel is a call the CPU has to allow, and takes pointers (see `dot`)
    macro_rules! go_dot {
        ($n:literal, $t:literal) => {
            while rows - r >= $n {
                let (a, sa) = (q[r * k..].as_ptr(), sa[r * (k / g)..].as_ptr());
                let (w, to) = (w.as_ptr().cast::<i8>(), out[r * stride..].as_mut_ptr());
                // SAFETY: the CPU has dotprod (`runs_here`, asserted above); $n rows of k activations and of k / g
                // scales, a panel, 8 bias values and $n rows of 8 outputs are inside the slices (asserted above).
                unsafe { dot::<$n, $t>(a, sa, w, s.as_ptr(), k, g, bias.as_ptr(), to, stride) }
                r += $n;
            }
        };
    }
    match (kernel, B4) {
        (Kernel::Dot, true) => {
            go_dot!(8, true);
            go_dot!(4, true);
            go_dot!(1, true);
        }
        (Kernel::Dot, false) => {
            go_dot!(8, false);
            go_dot!(4, false);
            go_dot!(1, false);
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
                        // SAFETY: the CPU has i8mm (`runs_here`, asserted above).
                        unsafe { mmla::<$p, B4>(&q[r * k..], &sa[r * (k / g)..], w, s, k, g, bias, &mut out[r * stride..], stride) }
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
/// against 2 vectors of 4 outputs x 4 k; one accumulator per row and 4 outputs. It takes pointers, not slices: the slice
/// form made the int8 kernel 1 to 3% slower (M4, the cores of an idle machine not needed to see it).
///
/// # Safety
/// The CPU has dotprod; `a` has R rows of k values, `sa` a scale per row and group (rows `k / g` apart), `w` and `s`
/// are a panel and its scales, `bias` has 8 values, `out` has R rows of 8 outputs `stride` apart.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::multiple_unsafe_ops_per_block)] // one block of pointer loads under `# Safety`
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
            let scales = core::slice::from_raw_parts(sa.add(c), (R - 1) * (k / g) + 1);
            add_group(&mut sum, &acc, scales, k / g, &*s.add(c * 8).cast::<[f32; 8]>());
        }
        let out = core::slice::from_raw_parts_mut(out, (R - 1) * stride + 8);
        store(&sum, &*bias.cast::<[f32; 8]>(), out, stride);
    }
}

/// Plain NEON, `Kernel::Neon`: R rows. Per 8 k each row's 8 activations are widened to int16 and used by lane against
/// one vector of the 8 outputs' weights. A product is at most 127 * 8, so an int16 lane takes 32 k; then it is added
/// into int32. The sums are shifted left by 4 at the end (the other kernels multiply weights times 16).
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
fn mla<const R: usize>(a: &[i8], sa: &[f32], w: &[u8], s: &[f32], k: usize, g: usize, bias: &[f32; 8], out: &mut [f32], stride: usize) {
    macro_rules! mla_lane {
        ($acc:expr, $w:expr, $a:expr, $l:literal) => {
            // the intrinsic (`vmlaq_laneq_s16`) of two sign-extended vectors is turned back into dup + smlal + smlal2;
            // the element form takes v0..v15
            // SAFETY: one NEON instruction on the three registers named; no memory, no stack.
            unsafe { core::arch::asm!(concat!("mla {acc:v}.8h, {w:v}.8h, {a:v}.h[", $l, "]"), acc = inout(vreg) $acc, w = in(vreg) $w, a = in(vreg_low16) $a, options(pure, nomem, nostack)) }
        };
    }
        let a: [&[[i8; 8]]; R] = rows(a, k);
        // 32 bytes of weights for every 8 k
        let n = g / 8;
        let w = &w.as_chunks::<16>().0.as_chunks::<2>().0[..k / 8];
        let mut sum = [[vdupq_n_f32(0.0); 2]; R];
        for c in 0..k / g {
            let mut acc = [[vdupq_n_s32(0); 2]; R];
            let ga: [&[[i8; 8]]; R] = core::array::from_fn(|r| &a[r][c * n..][..n]);
            let gw = &w[c * n..][..n];
            for from in (0..n).step_by(4) {
                let mut short = [vdupq_n_s16(0); R];
                for i in from..n.min(from + 4) {
                    let av: [int16x8_t; R] = core::array::from_fn(|r| vmovl_s8(ld_s8_half(&ga[r][i])));
                    macro_rules! four {
                        ($at:expr, $l0:literal, $l1:literal, $l2:literal, $l3:literal) => {{
                            let v = ld_u8(&gw[i][$at]);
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
                    four!(0, 0, 1, 2, 3);
                    four!(1, 4, 5, 6, 7);
                }
                for r in 0..R {
                    acc[r][0] = vaddw_s16(acc[r][0], vget_low_s16(short[r]));
                    acc[r][1] = vaddw_high_s16(acc[r][1], short[r]);
                }
            }
            let acc = acc.map(|a| a.map(|v| vshlq_n_s32::<4>(v)));
            add_group(&mut sum, &acc, &sa[c..], k / g, array(&s[c * 8..]));
        }
        store(&sum, bias, out, stride);
}

/// The sums of a group, scaled: sum[r] += acc[r] * (weight scales * row r's scale).
#[inline]
#[target_feature(enable = "neon")]
fn add_group<const R: usize>(sum: &mut [[float32x4_t; 2]; R], acc: &[[int32x4_t; 2]; R], sa: &[f32], stride: usize, s: &[f32; 8]) {
    let s = s.as_chunks::<4>().0;
    let (s0, s1) = (ld_f32(&s[0]), ld_f32(&s[1]));
    // one check for the R reads below: a check per row costs over 1% of the int8 kernels
    assert!(sa.len() > (R - 1) * stride);
    for r in 0..R {
        // SAFETY: r < R, inside `sa` (asserted above).
        let at = unsafe { sa.as_ptr().add(r * stride) };
        // SAFETY: as the line above.
        let x = unsafe { *at };
        sum[r][0] = vfmaq_f32(sum[r][0], vcvtq_f32_s32(acc[r][0]), vmulq_n_f32(s0, x));
        sum[r][1] = vfmaq_f32(sum[r][1], vcvtq_f32_s32(acc[r][1]), vmulq_n_f32(s1, x));
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn store<const R: usize>(sum: &[[float32x4_t; 2]; R], bias: &[f32; 8], out: &mut [f32], stride: usize) {
    let bias = bias.as_chunks::<4>().0;
    assert!(out.len() >= (R - 1) * stride + 8);
    let out = out.as_mut_ptr();
    for r in 0..R {
        for h in 0..2 {
            // SAFETY: r < R and h < 2, so the 4 values end inside `out` (asserted above).
            let at = unsafe { out.add(r * stride + 4 * h) };
            // SAFETY: as above; this is the only reference to these values.
            let to = unsafe { &mut *at.cast::<[f32; 4]>() };
            st_f32(to, vaddq_f32(sum[r][h], ld_f32(&bias[h])));
        }
    }
}

/// i8mm, `Kernel::Mmla`: P pairs of rows (their activations interleaved by 8). One smmla per row pair, output pair and
/// 8 k gives a 2 x 2 block: [row 0: outputs 0, 1 | row 1: outputs 0, 1].
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon,i8mm")]
fn mmla<const P: usize, const B4: bool>(a: &[i8], sa: &[f32], w: &[u8], s: &[f32], k: usize, g: usize, bias: &[f32; 8], out: &mut [f32], stride: usize) {
    macro_rules! smmla {
        ($acc:expr, $a:expr, $w:expr) => {
            // the i8mm intrinsics are still unstable in core::arch
            // SAFETY: one instruction on the three registers named, in a function that enables i8mm; no memory.
            unsafe { core::arch::asm!("smmla {acc:v}.4s, {a:v}.16b, {w:v}.16b", acc = inout(vreg) $acc, a = in(vreg) $a, w = in(vreg) $w, options(pure, nomem, nostack)) }
        };
    }
        // the bounds of every load below: P pairs of rows of 2 k activations; a panel of 4 (B4) or 8 blocks of 16
        // weights for every 16 k, of which there are k / 16 because g is a multiple of 16
        let per = if B4 { 4 } else { 8 };
        assert!(g % 16 == 0 && k % g == 0 && a.len() >= 2 * P * k && w.len() >= k / 16 * per * 16);
        // and of the scales and outputs: a scale per group for 2 P rows, 8 per group for the panel, 2 P rows of 8
        assert!(sa.len() >= 2 * P * (k / g) && s.len() >= k / g * 8 && out.len() >= (2 * P - 1) * stride + 8);
        let (a, mut w) = (a.as_ptr(), w.as_ptr());
        let (sa, s, out) = (sa.as_ptr(), s.as_ptr(), out.as_mut_ptr());
        let ng = k / g;
        let high = vdupq_n_s8(0xf0u8 as i8);
        let mut sum = [[vdupq_n_f32(0.0); 4]; P];
        for c in 0..ng {
            let mut acc = [[vdupq_n_s32(0); 4]; P];
            for kk in (c * g..(c + 1) * g).step_by(16) {
                // SAFETY: `w` is at block kk / 16 of the panel; at + p < per (asserted length).
                let load = |at: usize| -> [int8x16_t; 4] {
                    core::array::from_fn(|p| {
                        // SAFETY: as above.
                        let block = unsafe { w.add(16 * (at + p)) };
                        // SAFETY: 16 bytes of the panel.
                        ld_u8(unsafe { &*block.cast::<[u8; 16]>() })
                    })
                };
                let (w0, w1) = if B4 {
                    let v = load(0);
                    (v.map(|v| vshlq_n_s8::<4>(v)), v.map(|v| vandq_s8(v, high)))
                } else {
                    (load(0), load(4))
                };
                // SAFETY: the next block of the panel, or one past its end after the last.
                w = unsafe { w.add(16 * per) };
                for r in 0..P {
                    // SAFETY: kk + 16 <= k and r < P, so the 32 bytes end inside the 2 * P * k of `a`.
                    let at = unsafe { a.add((r * k + kk) * 2) };
                    // SAFETY: 32 bytes of the activations.
                    let ap = unsafe { &*at.cast::<[[i8; 16]; 2]>() };
                    let (a0, a1) = (ld_s8(&ap[0]), ld_s8(&ap[1]));
                    for p in 0..4 {
                        smmla!(acc[r][p], a0, w0[p]);
                        smmla!(acc[r][p], a1, w1[p]);
                    }
                }
            }
            for r in 0..P {
                // SAFETY: rows 2 r and 2 r + 1 of 2 P, group c < ng (asserted above).
                let at = unsafe { sa.add(2 * r * ng + c) };
                // SAFETY: as above.
                let s0 = unsafe { *at };
                // SAFETY: as above, row 2 r + 1.
                let next = unsafe { at.add(ng) };
                // SAFETY: as above.
                let s1 = unsafe { *next };
                let sa = vcombine_f32(vdup_n_f32(s0), vdup_n_f32(s1));
                for p in 0..4 {
                    // SAFETY: 2 of the 8 scales of group c.
                    let at = unsafe { s.add(c * 8 + 2 * p) };
                    // SAFETY: the same 2 values.
                    let s = ld_f32_half(unsafe { &*at.cast::<[f32; 2]>() });
                    sum[r][p] = vfmaq_f32(sum[r][p], vcvtq_f32_s32(acc[r][p]), vmulq_f32(sa, vcombine_f32(s, s)));
                }
            }
        }
        for r in 0..P {
            for h in 0..2 {
                let (t0, t1) = (vreinterpretq_f64_f32(sum[r][2 * h]), vreinterpretq_f64_f32(sum[r][2 * h + 1]));
                let b = ld_f32(&bias.as_chunks::<4>().0[h]);
                // SAFETY: 4 values of output row 2 r (asserted above).
                let at = unsafe { out.add(2 * r * stride + 4 * h) };
                // SAFETY: the same 4 values; the only reference to them.
                let o0 = unsafe { &mut *at.cast::<[f32; 4]>() };
                st_f32(o0, vaddq_f32(vreinterpretq_f32_f64(vzip1q_f64(t0, t1)), b));
                // SAFETY: 4 values of output row 2 r + 1 (asserted above).
                let at = unsafe { out.add((2 * r + 1) * stride + 4 * h) };
                // SAFETY: the same 4 values; the only reference to them.
                let o1 = unsafe { &mut *at.cast::<[f32; 4]>() };
                st_f32(o1, vaddq_f32(vreinterpretq_f32_f64(vzip2q_f64(t0, t1)), b));
            }
        }
}

/// The largest |x| (0 without any; NaN doesn't count).
pub fn absmax(x: &[f32]) -> f32 {
    #[target_feature(enable = "neon")]
    fn run(x: &[f32]) -> f32 {
        let (blocks, rest) = x.as_chunks::<16>();
        let mut m = [vdupq_n_f32(0.0); 4];
        for b in blocks {
            let b = b.as_chunks::<4>().0;
            for i in 0..4 {
                m[i] = vmaxnmq_f32(m[i], vabsq_f32(ld_f32(&b[i])));
            }
        }
        let m = vmaxnmvq_f32(vmaxnmq_f32(vmaxnmq_f32(m[0], m[1]), vmaxnmq_f32(m[2], m[3])));
        rest.iter().fold(m, |m, v| m.max(v.abs()))
    }
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { run(x) }
}

/// 16 values times `inv`, rounded half away from zero, to int8.
#[inline(always)]
pub fn quantize16(x: &[f32; 16], inv: f32) -> [i8; 16] {
    #[inline]
    #[target_feature(enable = "neon")]
    fn run(x: &[f32; 16], inv: f32) -> [i8; 16] {
        let x = x.as_chunks::<4>().0;
        let v: [int32x4_t; 4] = core::array::from_fn(|i| vcvtaq_s32_f32(vmulq_n_f32(ld_f32(&x[i]), inv)));
        let half = |a, b| vqmovn_s16(vcombine_s16(vqmovn_s32(a), vqmovn_s32(b)));
        let mut out = [0; 16];
        let bytes = vcombine_s8(half(v[0], v[1]), half(v[2], v[3]));
        // SAFETY: `out` holds 16 bytes.
        unsafe { vst1q_s8(out.as_mut_ptr(), bytes) };
        out
    }
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { run(x, inv) }
}
