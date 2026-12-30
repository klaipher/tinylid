//! Integer kernels of aarch64: int8 activation rows x one panel of 8 outputs. Per group of k the products are summed in
//! int32, then scaled to f32 and added, so every kernel gives the same bits. Weights are 4-bit (`B4`, two a byte) or
//! int8; what a panel looks like for each kernel is in `Kernel`.
#![allow(unsafe_code, clippy::needless_range_loop)]

use super::int4::Kernel;
use super::integer::{MB, Rows, Weights};
use super::reg::{f32x4, ints::{codes, f32x2, put_s8x16, s8x8, s8x16}, put_f32x4};
use super::view::{Table, TableMut};
use core::arch::aarch64::*;

/// What a kernel multiplies: rows (or row pairs) of codes in blocks of `A` with their scales, by panels of 8 outputs,
/// `W` bytes of weights for a block and 8 scales a group; all in `ng` groups of `steps` blocks.
struct Product<'a, const A: usize, const W: usize> {
    a: Table<'a, i8, A>,
    /// A row of these for every row of codes, also when `a` has pairs.
    sa: Table<'a, f32, 1>,
    w: Table<'a, u8, W>,
    s: Table<'a, f32, 8>,
    ng: usize,
    steps: usize,
}

impl<'a, const A: usize, const W: usize> Product<'a, A, W> {
    #[inline(always)]
    fn new(x: &'a Rows, w: &Weights<'a>) -> Self {
        // a block is 16 inputs of a row or of a row pair
        const { assert!(A == 16 || A == 32) };
        let pair = A / 16;
        let (rows, k, g) = (x.rows, x.k, x.group);
        assert!(rows % pair == 0 && g > 0 && g % 16 == 0 && k % g == 0 && (w.k, w.group) == (k, g));
        let (ng, steps, panels) = (k / g, g / 16, w.n.div_ceil(8));
        Product {
            a: Table::new(&x.q, rows / pair, pair * k, ng, steps),
            sa: Table::new(&x.s, rows, ng, ng, 1),
            w: Table::new(w.w, panels, ng * steps * W, ng, steps),
            s: Table::new(w.s, panels, ng * 8, ng, 1),
            ng,
            steps,
        }
    }
}

/// out (its rows x n) = `x` x the weights (+ bias). `Kernel::Mmla` takes an even number of rows: `x` may have one more
/// than `out`.
pub fn product<const B4: bool>(kernel: Kernel, x: &Rows, w: &Weights, bias: Option<&[f32]>, out: &mut [f32]) {
    assert!(kernel.runs_here());
    match (kernel, B4) {
        // SAFETY: the CPU has dotprod (`runs_here`, asserted above).
        (Kernel::Dot, true) => unsafe { dot_product::<64>(x, w, bias, out) },
        // SAFETY: the CPU has dotprod (`runs_here`, asserted above).
        (Kernel::Dot, false) => unsafe { dot_product::<128>(x, w, bias, out) },
        // SAFETY: the CPU has i8mm (`runs_here`, asserted above).
        (Kernel::Mmla, true) => unsafe { mmla_product::<64>(x, w, bias, out) },
        // SAFETY: the CPU has i8mm (`runs_here`, asserted above).
        (Kernel::Mmla, false) => unsafe { mmla_product::<128>(x, w, bias, out) },
        // SAFETY: NEON is mandatory on aarch64.
        (Kernel::Neon, true) => unsafe { mla_product(x, w, bias, out) },
        (Kernel::Neon, false) | (Kernel::Float, _) => unreachable!(),
    }
}

/// Every panel by `one(panel, its bias, out, at)`, which writes 8 outputs of `rows` rows: blocks `at` and `at` + 1 of
/// the rows of its `out`.
#[inline(always)]
fn panels(rows: usize, n: usize, bias: Option<&[f32]>, out: &mut [f32], mut one: impl FnMut(usize, &[[f32; 4]; 2], &mut TableMut<f32, 4>, usize)) {
    let bias = |j0: usize, cols: usize| {
        let mut b = [[0f32; 4]; 2];
        if let Some(bias) = bias {
            b.as_flattened_mut()[..cols].copy_from_slice(&bias[j0..j0 + cols]);
        }
        b
    };
    let whole = if rows == out.len() / n { n / 8 } else { 0 };
    let mut to = TableMut::new(out, rows.min(out.len() / n), n, 2 * whole);
    for jp in 0..whole {
        one(jp, &bias(jp * 8, 8), &mut to, 2 * jp);
    }
    // a narrower panel, or a row that was added
    for jp in whole..n.div_ceil(8) {
        let (j0, cols) = (jp * 8, 8.min(n - jp * 8));
        let mut t = [0f32; MB * 8];
        one(jp, &bias(j0, cols), &mut TableMut::new(&mut t, rows, 8, 2), 0);
        out.chunks_exact_mut(n).zip(t.chunks_exact(8)).for_each(|(o, t)| o[j0..j0 + cols].copy_from_slice(&t[..cols]));
    }
}

/// All the rows of a product x panel `$jp` by `$kern`, the most it takes at a time, then fewer; the sums + bias go to
/// blocks `$at` and `$at` + 1 of the rows of `$out`.
macro_rules! by_rows {
    ($kern:ident, $p:ident, $jp:ident, $rows:expr, $bias:ident, $out:ident, $at:ident) => {
        let b = [f32x4(&$bias[0]), f32x4(&$bias[1])];
        let rows = $rows;
        let mut r = 0;
        macro_rules! go {
            ($n:literal) => {
                while rows - r >= $n {
                    let sum = $kern::<$n, _>(&$p, r, $jp);
                    let mut out = $out.rows::<$n>(r);
                    for (r, sum) in sum.iter().enumerate() {
                        put_f32x4(out.at(r, $at), vaddq_f32(sum[0], b[0]));
                        put_f32x4(out.at(r, $at + 1), vaddq_f32(sum[1], b[1]));
                    }
                    r += $n;
                }
            };
        }
        go!(8);
        go!(4);
        go!(1);
    };
}

#[target_feature(enable = "neon,dotprod")]
fn dot_product<const W: usize>(x: &Rows, w: &Weights, bias: Option<&[f32]>, out: &mut [f32]) {
    let p = Product::<16, W>::new(x, w);
    panels(x.rows, w.n, bias, out, |jp, bias, out, at| {
        by_rows!(dot, p, jp, x.rows, bias, out, at);
    });
}

#[target_feature(enable = "neon")]
fn mla_product(x: &Rows, w: &Weights, bias: Option<&[f32]>, out: &mut [f32]) {
    let p = Product::<16, 64>::new(x, w);
    panels(x.rows, w.n, bias, out, |jp, bias, out, at| {
        by_rows!(mla, p, jp, x.rows, bias, out, at);
    });
}

/// The scaled sums of a group added to `sum`: sum[r] += acc[r] * (weight scales * row r's scale).
macro_rules! add_group {
    ($sum:ident, $acc:ident, $sa:ident, $s:expr) => {
        let s = $s.as_chunks::<4>().0;
        let (s0, s1) = (f32x4(&s[0]), f32x4(&s[1]));
        for r in 0..R {
            let x = $sa.at(r, 0)[0];
            $sum[r][0] = vfmaq_f32($sum[r][0], vcvtq_f32_s32($acc[r][0]), vmulq_n_f32(s0, x));
            $sum[r][1] = vfmaq_f32($sum[r][1], vcvtq_f32_s32($acc[r][1]), vmulq_n_f32(s1, x));
        }
    };
}

/// dotprod, `Kernel::Dot`: R rows. Per 16 k each row's 16 activations are in one register, used by lane (4 k each)
/// against 2 vectors of 4 outputs x 4 k; one accumulator per row and 4 outputs.
#[inline]
#[target_feature(enable = "neon,dotprod")]
fn dot<const R: usize, const W: usize>(p: &Product<16, W>, from: usize, jp: usize) -> [[float32x4_t; 2]; R] {
    let high = vdupq_n_s8(0xf0u8 as i8);
    let (ng, steps) = (p.ng, p.steps);
    let (a, sa, w, s) = (p.a.rows::<R>(from, ng, steps), p.sa.rows::<R>(from, ng, 1), p.w.rows::<1>(jp, ng, steps), p.s.rows::<1>(jp, ng, 1));
    let mut sum = [[vdupq_n_f32(0.0); 2]; R];
    for c in 0..ng {
        let mut acc = [[vdupq_n_s32(0); 2]; R];
        let (a, sa, w) = (a.group(c), sa.group(c), w.group(c));
        for i in 0..steps {
            let av: [int8x16_t; R] = core::array::from_fn(|r| s8x16(a.at(r, i)));
            let w = w.at(0, i).as_chunks::<16>().0;
            // 4 k: their weights for outputs 0..4 and 4..8 against lane $l
            macro_rules! step {
                ($w0:expr, $w1:expr, $l:literal) => {{
                    let (w0, w1) = ($w0, $w1);
                    for r in 0..R {
                        acc[r][0] = vdotq_laneq_s32::<$l>(acc[r][0], w0, av[r]);
                        acc[r][1] = vdotq_laneq_s32::<$l>(acc[r][1], w1, av[r]);
                    }
                }};
            }
            if W == 64 {
                let (v0, v1) = (codes(&w[0]), codes(&w[1]));
                step!(vshlq_n_s8::<4>(v0), vshlq_n_s8::<4>(v1), 0);
                step!(vandq_s8(v0, high), vandq_s8(v1, high), 1);
                let (v0, v1) = (codes(&w[2]), codes(&w[3]));
                step!(vshlq_n_s8::<4>(v0), vshlq_n_s8::<4>(v1), 2);
                step!(vandq_s8(v0, high), vandq_s8(v1, high), 3);
            } else {
                step!(codes(&w[0]), codes(&w[1]), 0);
                step!(codes(&w[2]), codes(&w[3]), 1);
                step!(codes(&w[4]), codes(&w[5]), 2);
                step!(codes(&w[6]), codes(&w[7]), 3);
            }
        }
        add_group!(sum, acc, sa, s.group(c).at(0, 0));
    }
    sum
}

/// Plain NEON, `Kernel::Neon`: R rows. For every 8 k each row's activations are widened to int16 and used by lane against
/// one vector of the 8 outputs' weights. A product is at most 127 * 8, so an int16 lane takes 32 k; then it is added
/// into int32. The sums are shifted left by 4 at the end (the other kernels multiply weights times 16).
#[inline]
#[target_feature(enable = "neon")]
fn mla<const R: usize, const W: usize>(p: &Product<16, W>, from: usize, jp: usize) -> [[float32x4_t; 2]; R] {
    macro_rules! mla_lane {
        ($acc:expr, $w:expr, $a:expr, $l:literal) => {
            // the intrinsic (`vmlaq_laneq_s16`) of two sign-extended vectors is turned back into dup + smlal + smlal2;
            // the element form takes v0..v15
            // SAFETY: one NEON instruction on the three registers named; no memory, no stack.
            unsafe { core::arch::asm!(concat!("mla {acc:v}.8h, {w:v}.8h, {a:v}.h[", $l, "]"), acc = inout(vreg) $acc, w = in(vreg) $w, a = in(vreg_low16) $a, options(pure, nomem, nostack)) }
        };
    }
    // 4 k: a vector of the panel against 4 lanes of the 8 activations of every row
    macro_rules! four {
        ($short:ident, $av:ident, $w:expr, $l0:literal, $l1:literal, $l2:literal, $l3:literal) => {{
            let v = codes($w);
            let (lo, hi) = (vshrq_n_s8::<4>(vshlq_n_s8::<4>(v)), vshrq_n_s8::<4>(v));
            let (w0, w2) = (vmovl_s8(vget_low_s8(lo)), vmovl_high_s8(lo));
            let (w1, w3) = (vmovl_s8(vget_low_s8(hi)), vmovl_high_s8(hi));
            for r in 0..R {
                let mut s = $short[r];
                mla_lane!(s, w0, $av[r], $l0);
                mla_lane!(s, w1, $av[r], $l1);
                mla_lane!(s, w2, $av[r], $l2);
                mla_lane!(s, w3, $av[r], $l3);
                $short[r] = s;
            }
        }};
    }
    const { assert!(W == 64) };
    let (ng, steps) = (p.ng, p.steps);
    let (a, sa, w, s) = (p.a.rows::<R>(from, ng, steps), p.sa.rows::<R>(from, ng, 1), p.w.rows::<1>(jp, ng, steps), p.s.rows::<1>(jp, ng, 1));
    let mut sum = [[vdupq_n_f32(0.0); 2]; R];
    for c in 0..ng {
        let mut acc = [[vdupq_n_s32(0); 2]; R];
        let (a, sa, w) = (a.group(c), sa.group(c), w.group(c));
        // $n (2, at the end 1) x 16 k in int16, then into int32. One row takes a sum for each 16 k: with a single one
        // its multiply-adds all wait for each other.
        macro_rules! blocks {
            ($from:expr, $n:literal) => {
                let mut short = [[vdupq_n_s16(0); R]; 2];
                for i in 0..$n {
                    let short = &mut short[if R == 1 { i } else { 0 }];
                    let w = w.at(0, $from + i).as_chunks::<16>().0;
                    for h in 0..2 {
                        let av: [int16x8_t; R] = core::array::from_fn(|r| vmovl_s8(s8x8(&a.at(r, $from + i).as_chunks::<8>().0[h])));
                        four!(short, av, &w[2 * h], 0, 1, 2, 3);
                        four!(short, av, &w[2 * h + 1], 4, 5, 6, 7);
                    }
                }
                for r in 0..R {
                    let short = if R == 1 { vaddq_s16(short[0][r], short[1][r]) } else { short[0][r] };
                    acc[r][0] = vaddw_s16(acc[r][0], vget_low_s16(short));
                    acc[r][1] = vaddw_high_s16(acc[r][1], short);
                }
            };
        }
        let mut i = 0;
        while i + 2 <= steps {
            blocks!(i, 2);
            i += 2;
        }
        if i < steps {
            blocks!(i, 1);
        }
        let acc = acc.map(|a| a.map(|v| vshlq_n_s32::<4>(v)));
        add_group!(sum, acc, sa, s.group(c).at(0, 0));
    }
    sum
}

#[target_feature(enable = "neon,i8mm")]
fn mmla_product<const W: usize>(x: &Rows, w: &Weights, bias: Option<&[f32]>, out: &mut [f32]) {
    let product = Product::<32, W>::new(x, w);
    panels(x.rows, w.n, bias, out, |jp, bias, out, at| {
        let b = [f32x4(&bias[0]), f32x4(&bias[1])];
        let pairs = x.rows / 2;
        let mut p = 0;
        macro_rules! go {
            ($n:literal) => {
                while pairs - p >= $n {
                    let sum = mmla::<$n, W>(&product, p, jp);
                    for (r, sum) in sum.iter().enumerate() {
                        let mut out = out.rows::<2>(2 * (p + r));
                        for h in 0..2 {
                            let (t0, t1) = (vreinterpretq_f64_f32(sum[2 * h]), vreinterpretq_f64_f32(sum[2 * h + 1]));
                            put_f32x4(out.at(0, at + h), vaddq_f32(vreinterpretq_f32_f64(vzip1q_f64(t0, t1)), b[h]));
                            put_f32x4(out.at(1, at + h), vaddq_f32(vreinterpretq_f32_f64(vzip2q_f64(t0, t1)), b[h]));
                        }
                    }
                    p += $n;
                }
            };
        }
        go!(4);
        go!(1);
    });
}

/// i8mm, `Kernel::Mmla`: P pairs of rows (their activations interleaved by 8). One smmla per row pair, output pair and
/// 8 k gives a 2 x 2 block: [row 0: outputs 0, 1 | row 1: outputs 0, 1].
#[inline]
#[target_feature(enable = "neon,i8mm")]
fn mmla<const P: usize, const W: usize>(p: &Product<32, W>, from: usize, jp: usize) -> [[float32x4_t; 4]; P] {
    macro_rules! smmla {
        ($acc:expr, $a:expr, $w:expr) => {
            // the i8mm intrinsics are still unstable in core::arch
            // SAFETY: one instruction on the three registers named, in a function that enables i8mm; no memory.
            unsafe { core::arch::asm!("smmla {acc:v}.4s, {a:v}.16b, {w:v}.16b", acc = inout(vreg) $acc, a = in(vreg) $a, w = in(vreg) $w, options(pure, nomem, nostack)) }
        };
    }
    let high = vdupq_n_s8(0xf0u8 as i8);
    let (ng, steps) = (p.ng, p.steps);
    let (a, w, s) = (p.a.rows::<P>(from, ng, steps), p.w.rows::<1>(jp, ng, steps), p.s.rows::<1>(jp, ng, 1));
    // the scales of a pair are two rows
    let sa: [_; P] = core::array::from_fn(|r| p.sa.rows::<2>(2 * (from + r), ng, 1));
    let mut sum = [[vdupq_n_f32(0.0); 4]; P];
    for c in 0..ng {
        let mut acc = [[vdupq_n_s32(0); 4]; P];
        let (a, w) = (a.group(c), w.group(c));
        for i in 0..steps {
            let w = w.at(0, i).as_chunks::<16>().0;
            let v: [int8x16_t; 4] = [codes(&w[0]), codes(&w[1]), codes(&w[2]), codes(&w[3])];
            let (w0, w1) = if W == 64 {
                (v.map(|v| vshlq_n_s8::<4>(v)), v.map(|v| vandq_s8(v, high)))
            } else {
                (v, [codes(&w[4]), codes(&w[5]), codes(&w[6]), codes(&w[7])])
            };
            for r in 0..P {
                let a = a.at(r, i).as_chunks::<16>().0;
                let (a0, a1) = (s8x16(&a[0]), s8x16(&a[1]));
                for p in 0..4 {
                    smmla!(acc[r][p], a0, w0[p]);
                    smmla!(acc[r][p], a1, w1[p]);
                }
            }
        }
        let s = s.group(c).at(0, 0).as_chunks::<2>().0;
        for r in 0..P {
            let sa = sa[r].group(c);
            let sa = vcombine_f32(vdup_n_f32(sa.at(0, 0)[0]), vdup_n_f32(sa.at(1, 0)[0]));
            for p in 0..4 {
                let s = f32x2(&s[p]);
                sum[r][p] = vfmaq_f32(sum[r][p], vcvtq_f32_s32(acc[r][p]), vmulq_f32(sa, vcombine_f32(s, s)));
            }
        }
    }
    sum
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
                m[i] = vmaxnmq_f32(m[i], vabsq_f32(f32x4(&b[i])));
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
        let v: [int32x4_t; 4] = core::array::from_fn(|i| vcvtaq_s32_f32(vmulq_n_f32(f32x4(&x[i]), inv)));
        let half = |a, b| vqmovn_s16(vcombine_s16(vqmovn_s32(a), vqmovn_s32(b)));
        let mut out = [0; 16];
        let bytes = vcombine_s8(half(v[0], v[1]), half(v[2], v[3]));
        put_s8x16(&mut out, bytes);
        out
    }
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { run(x, inv) }
}
