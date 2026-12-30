//! Spoken language identification with no dependencies.
//!
//! Model: Whisper-tiny encoder (4 layers, d=384) + attention pooling + linear head over the
//! model's languages (v15: 58 languages + yue + `other`; v12: 15 + `other`; v7: 125 + `nospeech`), weights
//! stored as 4-bit integers with one fp16 scale per 32 weights (~4.4 MB file).
//! They stay 4-bit in memory (under 6 MB loaded).
//!
//! `no_std` + `alloc` without the default `std` feature; no I/O, no internal threads unless the
//! `threads` feature is on.
//!
//! ```no_run
//! let model = tinylid::Model::from_bytes(&std::fs::read("tinylid.bin").unwrap()).unwrap();
//! let audio_16k: Vec<f32> = vec![0.0; 16000];
//! let probs = model.predict(&audio_16k, tinylid::Mode::Fast);
//! for (lang, p) in model.top(&probs, 3) { println!("{lang} {p:.3}"); }
//! ```

#![cfg_attr(all(not(feature = "std"), not(test)), no_std)]
#![deny(unsafe_code)]
// What is unsafe says why, one operation at a time (the vector kernels excepted, `mod kernels`).
#![cfg_attr(not(test), deny(unsafe_op_in_unsafe_fn, clippy::undocumented_unsafe_blocks, clippy::multiple_unsafe_ops_per_block))]

extern crate alloc;

mod compat;
#[cfg(any(feature = "c-api", feature = "wasm"))]
mod ffi;
// The kernels' blocks hold whole intrinsic sequences under one SAFETY comment that states the bounds of all of them; a
// block per load and store would say the same thing over again in the hot loops.
#[allow(clippy::multiple_unsafe_ops_per_block)]
mod kernels;
#[cfg(all(not(feature = "std"), feature = "c-api", not(target_arch = "wasm32"), not(test)))]
mod no_std_runtime;
mod spectrum;

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::PI;

#[cfg(not(feature = "std"))]
use compat::{F32Ext, F64Ext};
use kernels::{Codes, Int4, Linear, Packed, Scratch, Weight, attend, gelu_inplace, gemm, layer_norm_inplace, ln, softmax_inplace};
use spectrum::{BLOCK, Spectrum};

/// Sample rate `predict` expects.
pub const SAMPLE_RATE: u32 = 16_000;
const N_FFT: usize = 400;
const HOP: usize = 160;
const N_BINS: usize = N_FFT / 2 + 1;
const MAX_SAMPLES: usize = 30 * SAMPLE_RATE as usize;
const MAX_POS: usize = MAX_SAMPLES / HOP / 2; // 1500 encoder frames (50 per second)

/// How the clip is fed to the encoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Only the real audio (rounded up to 20 ms). Cost grows with clip length; a 5 s clip is
    /// ~8x cheaper than `Exact`. Accuracy is 0-2.5 points lower because training padded to 30 s.
    Fast,
    /// Zero-pad to 30 s exactly as in training. Fixed cost (~18 GMAC).
    Exact,
}

/// A classifier on the host (the app's GPU) for `Model::predict_with`: given the log-mel (frames x n_mels, row-major),
/// the frames, the mel bins and the encoder frames pooling reads (`valid`), it writes every class's probability into
/// `probs` and answers true, or answers false for tinylid to classify on the CPU.
pub trait HostClassifier {
    fn classify(&mut self, mel: &[f32], frames: usize, n_mels: usize, valid: usize, probs: &mut [f32]) -> bool;
}

struct Layer {
    ln1: (Vec<f32>, Vec<f32>),
    qkv: Linear, // q / sqrt(head width), k and v stacked: 3d x d
    o: Linear,
    ln2: (Vec<f32>, Vec<f32>),
    fc1: Linear,
    fc2: Linear,
}

/// A loaded model. Immutable after loading, so one instance can serve concurrent `predict` calls.
pub struct Model {
    n_mels: usize,
    d: usize,
    heads: usize,
    langs: Vec<String>,
    sisters: Vec<Vec<usize>>, // per language: its close languages (see `restrict`)
    mel_filters: Packed, // n_mels x N_BINS
    spectrum: Spectrum,
    pos: Positions,
    conv1: Linear,
    conv2: Linear,
    layers: Vec<Layer>,
    ln_out: (Vec<f32>, Vec<f32>),
    pool: Vec<f32>,
    pool_b: Vec<f32>,
    norm: (Vec<f32>, Vec<f32>),
    head: Linear,
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

#[deny(clippy::arithmetic_side_effects)] // reads a file's numbers: checked or saturating, whatever the build flags
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], &'static str> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.buf.len()).ok_or("model file truncated")?;
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, &'static str> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<usize, &'static str> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()) as usize)
    }

    fn f32s(&mut self, n: usize) -> Result<Vec<f32>, &'static str> {
        Ok(self.take(n.checked_mul(4).ok_or("model file truncated")?)?.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    }

    /// A tensor as written by export_rust.py: f32, or 4-bit with an fp16 scale per `group` weights.
    fn tensor(&mut self, rows: usize, cols: usize) -> Result<Tensor<'a>, &'static str> {
        let kind = self.u8()?;
        if self.u32()? != rows || self.u32()? != cols {
            return Err("unexpected tensor shape");
        }
        let n = rows.checked_mul(cols).ok_or("unexpected tensor shape")?;
        match kind {
            0 => Ok(Tensor::F32(self.f32s(n)?)),
            1 => {
                let group = self.u32()?;
                if group == 0 || n.checked_rem(group) != Some(0) || n % 2 != 0 {
                    return Err("bad quantization group");
                }
                let scales = self.take(n.checked_div(group).unwrap_or(0).saturating_mul(2))?.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
                Ok(Tensor::Int4(Codes { rows, cols, group, packed: self.take(n / 2)?, scales }))
            }
            _ => Err("unknown tensor kind"),
        }
    }

    fn mat(&mut self, rows: usize, cols: usize) -> Result<Vec<f32>, &'static str> {
        Ok(self.tensor(rows, cols)?.into_f32())
    }

    fn vec(&mut self, n: usize) -> Result<Vec<f32>, &'static str> {
        self.mat(n, 1)
    }

    /// Weights (rows x cols), then a bias per row.
    fn linear(&mut self, rows: usize, cols: usize) -> Result<Linear, &'static str> {
        let w = self.tensor(rows, cols)?;
        Ok(Linear { w: stack(vec![w], cols), b: self.vec(rows)? })
    }

    /// q, k and v (d x d, k without a bias) as one layer of 3d outputs, q's times `q_scale`.
    fn qkv(&mut self, d: usize, q_scale: f32) -> Result<Linear, &'static str> {
        let mut q = self.tensor(d, d)?;
        match &mut q {
            Tensor::F32(w) => w.iter_mut().for_each(|v| *v *= q_scale),
            Tensor::Int4(c) => c.scales.iter_mut().for_each(|v| *v *= q_scale),
        }
        let mut b = self.vec(d)?;
        b.iter_mut().for_each(|v| *v *= q_scale);
        b.resize(d.saturating_mul(2), 0.0);
        let k = self.tensor(d, d)?;
        let v = self.tensor(d, d)?;
        b.extend(self.vec(d)?);
        Ok(Linear { w: stack(vec![q, k, v], d), b })
    }
}

enum Tensor<'a> {
    F32(Vec<f32>),
    Int4(Codes<'a>),
}

impl Tensor<'_> {
    fn into_f32(self) -> Vec<f32> {
        match self {
            Tensor::F32(v) => v,
            Tensor::Int4(c) => (0..c.rows * c.cols).map(|i| (((c.packed[i / 2] >> (4 * (i % 2))) & 15) as f32 - 8.0) * c.scales[i / c.group]).collect(),
        }
    }
}

/// Matrices of `cols` columns, one below the other, as a layer's weights: 4-bit if all are and the kernels can hold
/// them so, else f32.
#[deny(clippy::arithmetic_side_effects)] // reads a file's numbers: checked or saturating, whatever the build flags
fn stack(tensors: Vec<Tensor>, cols: usize) -> Weight {
    let mut codes = Vec::new();
    let mut dense = Vec::new();
    for t in tensors {
        match t {
            Tensor::Int4(c) if dense.is_empty() => codes.push(c),
            t => {
                codes.drain(..).for_each(|c| dense.extend(Tensor::Int4(c).into_f32()));
                dense.extend(t.into_f32());
            }
        }
    }
    if dense.is_empty() {
        if let Some(w) = Int4::new(&codes) {
            return Weight::Int4(w);
        }
        codes.into_iter().for_each(|c| dense.extend(Tensor::Int4(c).into_f32()));
    }
    Weight::F32(Packed::from_rows(&dense, dense.len().checked_div(cols).unwrap_or(0), cols))
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = match exp {
        0 if man == 0 => sign,
        0 => {
            // subnormal: renormalize
            let (mut e, mut m) = (127 - 15 + 1, man);
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3ff) << 13)
        }
        31 => sign | 0x7f80_0000 | (man << 13),
        _ => sign | ((exp + 127 - 15) << 23) | (man << 13),
    };
    f32::from_bits(bits)
}

impl Model {
    /// Parse a model file produced by `export_rust.py`.
    #[deny(clippy::arithmetic_side_effects)] // reads a file's numbers: checked or saturating, whatever the build flags
    pub fn from_bytes(buf: &[u8]) -> Result<Model, &'static str> {
        let mut r = Reader { buf, pos: 0 };
        if r.take(4)? != b"TLID" || r.u32()? != 1 {
            return Err("not a tinylid v1 model file");
        }
        let (n_mels, d, heads, n_layers, n_langs) = (r.u32()?, r.u32()?, r.u32()?, r.u32()?, r.u32()?);
        // no empty layers: the kernels need at least one row and one column
        if d == 0 || n_langs == 0 || heads == 0 || d.checked_rem(heads) != Some(0) || d % 2 != 0 || n_layers > 64 || !(1..=1024).contains(&n_mels) || d > 8192 || n_langs > 4096 {
            return Err("bad model header");
        }
        let ffn = (0..n_layers).map(|_| r.u32()).collect::<Result<Vec<_>, _>>()?;
        if ffn.iter().any(|&f| !(1..=65536).contains(&f)) {
            return Err("bad model header");
        }
        // A code may carry its close languages after a NUL ("uk\0ru"): older runtimes hand codes out NUL-terminated
        // (C ABI, wasm), so they still see "uk" and the file stays loadable everywhere.
        let mut langs = Vec::with_capacity(n_langs);
        let mut sister_names = Vec::with_capacity(n_langs);
        for _ in 0..n_langs {
            let len = r.u8()? as usize;
            let raw = String::from_utf8(r.take(len)?.to_vec()).map_err(|_| "bad language code")?;
            let (code, rest) = raw.split_once('\0').unwrap_or((&raw, ""));
            langs.push(String::from(code));
            sister_names.push(rest.split(',').filter(|c| !c.is_empty()).map(String::from).collect::<Vec<_>>());
        }
        let sisters = resolve_sisters(&langs, &sister_names);
        let mel_filters = Packed::from_rows(&r.f32s(n_mels.saturating_mul(N_BINS))?, n_mels, N_BINS); // n_mels <= 1024: no overflow
        let conv1 = r.linear(d, n_mels.saturating_mul(3))?;
        let conv2 = r.linear(d, d.saturating_mul(3))?;
        let q_scale = 1.0 / (d.checked_div(heads).unwrap_or(0) as f32).sqrt();
        let mut layers = Vec::with_capacity(n_layers);
        for &f in &ffn {
            layers.push(Layer {
                ln1: (r.vec(d)?, r.vec(d)?),
                qkv: r.qkv(d, q_scale)?,
                o: r.linear(d, d)?,
                ln2: (r.vec(d)?, r.vec(d)?),
                fc1: r.linear(f, d)?,
                fc2: r.linear(d, f)?,
            });
        }
        let ln_out = (r.vec(d)?, r.vec(d)?);
        let pool = r.mat(1, d)?;
        let pool_b = r.vec(1)?;
        let norm = (r.vec(d)?, r.vec(d)?);
        let head = r.linear(n_langs, d)?;
        if r.pos != buf.len() {
            return Err("trailing bytes in model file");
        }
        Ok(Model {
            n_mels,
            d,
            heads,
            langs,
            sisters,
            mel_filters,
            spectrum: Spectrum::new(),
            pos: Positions::new(d),
            conv1,
            conv2,
            layers,
            ln_out,
            pool,
            pool_b,
            norm,
            head,
        })
    }

    /// Language codes (ISO 639-1 where one exists), in the order of `predict`'s output.
    pub fn languages(&self) -> &[String] {
        &self.langs
    }

    /// Language probabilities for mono 16 kHz audio in [-1, 1]. Only the first 30 s are used.
    pub fn predict(&self, audio: &[f32], mode: Mode) -> Vec<f32> {
        self.predict_with(audio, mode, None)
    }

    /// `predict`, with the classification offered to `host` first (the app's GPU): it gets this log-mel (frames x
    /// n_mels, row-major), the frames, the mel bins and the encoder frames pooling reads; when it answers false,
    /// tinylid classifies the same log-mel here.
    pub fn predict_with(&self, audio: &[f32], mode: Mode, host: Option<&mut dyn HostClassifier>) -> Vec<f32> {
        let n = audio.len().min(MAX_SAMPLES);
        // Whole encoder frames (2 mel hops = 20 ms); at least one.
        let padded = match mode {
            Mode::Exact => MAX_SAMPLES,
            Mode::Fast => n.div_ceil(2 * HOP).max(1) * 2 * HOP,
        };
        let mut x = vec![0.0; padded];
        x[..n].copy_from_slice(&audio[..n]);
        let mel = self.log_mel(&x);
        let valid = (n / (2 * HOP)).clamp(1, padded / (2 * HOP));
        if let Some(host) = host {
            let mut probs = vec![0.0; self.langs.len()];
            if host.classify(&mel, padded / HOP, self.n_mels, valid, &mut probs) {
                return probs;
            }
        }
        self.classify(&mel, padded / HOP, valid)
    }

    /// Like `predict` for audio at any sample rate in [`RATES`] (resampled to 16 kHz first); empty for another rate.
    pub fn predict_resampled(&self, audio: &[f32], sample_rate: u32, mode: Mode) -> Vec<f32> {
        self.predict_resampled_with(audio, sample_rate, mode, None)
    }

    /// `predict_resampled`, with the classification offered to `host` first (`predict_with`).
    pub fn predict_resampled_with(&self, audio: &[f32], sample_rate: u32, mode: Mode, host: Option<&mut dyn HostClassifier>) -> Vec<f32> {
        if sample_rate == SAMPLE_RATE {
            self.predict_with(audio, mode, host)
        } else if RATES.contains(&sample_rate) {
            self.predict_with(&resample(first_30s(audio, sample_rate), sample_rate, SAMPLE_RATE), mode, host)
        } else {
            Vec::new()
        }
    }

    /// Log-mel of the first 30 s of 16 kHz audio, zero-padded, channel-major (n_mels x 3000):
    /// the input of Whisper-style models such as Ear.
    pub fn log_mel_30s(&self, audio: &[f32]) -> Vec<f32> {
        let n = audio.len().min(MAX_SAMPLES);
        let mut x = vec![0.0; MAX_SAMPLES];
        x[..n].copy_from_slice(&audio[..n]);
        let mel = self.log_mel(&x);
        let frames = MAX_SAMPLES / HOP;
        let mut out = vec![0.0; self.n_mels * frames];
        for (t, row) in mel.chunks_exact(self.n_mels).enumerate() {
            for (m, v) in row.iter().enumerate() {
                out[m * frames + t] = *v;
            }
        }
        out
    }

    /// The `n` most likely languages, best first.
    pub fn top<'a>(&'a self, probs: &[f32], n: usize) -> Vec<(&'a str, f32)> {
        let mut idx: Vec<usize> = (0..probs.len().min(self.langs.len())).collect();
        idx.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
        idx.into_iter().take(n).map(|i| (self.langs[i].as_str(), probs[i])).collect()
    }

    /// The close languages of language `i` (indexes into `languages()`): what `restrict` hands its probability to.
    pub fn sisters(&self, i: usize) -> &[usize] {
        self.sisters.get(i).map_or(&[], |v| v.as_slice())
    }

    /// `probs` (from `predict`) limited to the languages the host can use, e.g. the user's keyboard languages.
    /// A language outside `allowed` gives its probability to its most likely allowed close language
    /// (Ukrainian speech with only "ru" allowed counts as Russian), else to `other` if the model has it, else
    /// it is dropped; the result sums to 1 over the allowed languages (and `other`). Codes match by their base
    /// subtag, case-insensitively ("uz-Cyrl" allows "uz"); unknown codes are ignored. An empty `allowed` (or
    /// one naming no language of the model) returns `probs` unchanged.
    pub fn restrict(&self, probs: &[f32], allowed: &[&str]) -> Vec<f32> {
        restrict_probs(&self.langs, &self.sisters, probs, allowed)
    }

    /// Whisper log-mel: (frames x n_mels), frames = audio.len() / HOP.
    fn log_mel(&self, audio: &[f32]) -> Vec<f32> {
        let frames = audio.len() / HOP;
        let last = audio.len() as isize - 1;
        let mut mel = Vec::with_capacity(frames * self.n_mels);
        let mut windows = vec![0.0; frames.min(BLOCK) * N_FFT];
        let mut power = vec![0.0; frames.min(BLOCK) * N_BINS];
        for t0 in (0..frames).step_by(BLOCK) {
            let m = BLOCK.min(frames - t0);
            for (t, w) in (t0..t0 + m).zip(windows.chunks_exact_mut(N_FFT)) {
                // centered frames with reflect padding (torch.stft center=True)
                let start = (t * HOP) as isize - (N_FFT / 2) as isize;
                if start >= 0 && start as usize + N_FFT <= audio.len() {
                    w.copy_from_slice(&audio[start as usize..][..N_FFT]);
                    continue;
                }
                for (j, v) in w.iter_mut().enumerate() {
                    let mut i = start + j as isize;
                    if i < 0 {
                        i = -i;
                    }
                    if i > last {
                        i = 2 * last - i;
                    }
                    *v = audio[i.clamp(0, last) as usize];
                }
            }
            let power = &mut power[..m * N_BINS];
            self.spectrum.power(&windows[..m * N_FFT], power);
            mel.extend_from_slice(&gemm(power, m, &self.mel_filters, None));
        }
        let mut max = f32::MIN;
        for v in mel.iter_mut() {
            *v = ln(v.max(1e-10)) * core::f32::consts::LOG10_E;
            if *v > max {
                max = *v;
            }
        }
        for v in mel.iter_mut() {
            *v = (v.max(max - 8.0) + 4.0) / 4.0;
        }
        mel
    }

    fn classify(&self, mel: &[f32], frames: usize, valid: usize) -> Vec<f32> {
        let d = self.d;
        let s = &mut Scratch::default();
        // conv1 (k=3, pad 1) + GELU, as a matmul over [mel channel][tap] columns
        let col = im2col(mel, frames, self.n_mels, frames, 1);
        let mut h = self.conv1.apply(&col, frames, s);
        gelu_inplace(&mut h);
        // conv2 (k=3, stride 2, pad 1) + GELU + positions
        let t = frames / 2;
        let col = im2col(&h, frames, d, t, 2);
        let mut x = self.conv2.apply(&col, t, s);
        gelu_inplace(&mut x);
        self.pos.add_to(&mut x);
        for (i, layer) in self.layers.iter().enumerate() {
            // pooling reads only the first `valid` frames: the last layer computes just those rows
            let rows = if i + 1 == self.layers.len() { valid } else { t };
            x = self.layer(x, t, rows, layer, s);
        }
        layer_norm_inplace(&mut x, d, &self.ln_out.0, &self.ln_out.1);

        // attention pooling over the frames that saw real audio
        let mut score: Vec<f32> =
            x.chunks_exact(d).take(valid).map(|r| kernels::dot(r, &self.pool) + self.pool_b[0]).collect();
        softmax_inplace(&mut score);
        let mut pooled = vec![0.0; d];
        for (r, w) in x.chunks_exact(d).zip(&score) {
            pooled.iter_mut().zip(r).for_each(|(p, v)| *p += w * v);
        }
        layer_norm_inplace(&mut pooled, d, &self.norm.0, &self.norm.1);
        let mut probs = self.head.apply(&pooled, 1, s);
        softmax_inplace(&mut probs);
        probs
    }

    /// Pre-LN transformer layer (Whisper encoder) over x (t x d). Returns the first `rows` output
    /// rows only (all t rows still serve as keys/values).
    fn layer(&self, mut x: Vec<f32>, t: usize, rows: usize, l: &Layer, s: &mut Scratch) -> Vec<f32> {
        let (d, heads) = (self.d, self.heads);
        let dh = d / heads;
        let mut h = x.clone();
        layer_norm_inplace(&mut h, d, &l.ln1.0, &l.ln1.1);
        let qkv = l.qkv.apply(&h, t, s);
        h.truncate(rows * d);
        for c in (0..heads).map(|hd| hd * dh) {
            attend(&qkv, 3 * d, [c, d + c, 2 * d + c], t, rows, dh, &mut h, d, c, s);
        }
        drop(qkv);
        x.truncate(rows * d);
        x.iter_mut().zip(l.o.apply(&h, rows, s)).for_each(|(a, b)| *a += b);

        h.copy_from_slice(&x);
        layer_norm_inplace(&mut h, d, &l.ln2.0, &l.ln2.1);
        let mut f = l.fc1.apply(&h, rows, s);
        gelu_inplace(&mut f);
        x.iter_mut().zip(l.fc2.apply(&f, rows, s)).for_each(|(a, b)| *a += b);
        x
    }
}

/// Rows of [channel][tap] for a k=3, pad=1 convolution over time-major input (frames x ch).
fn im2col(x: &[f32], frames: usize, ch: usize, out_frames: usize, stride: usize) -> Vec<f32> {
    let mut col = Vec::with_capacity(out_frames * ch * 3);
    let zeros = vec![0.0; ch];
    // frame t - 1 of the input, zeros outside it
    let frame = |t: usize| if (1..=frames).contains(&t) { &x[(t - 1) * ch..t * ch] } else { &zeros[..] };
    for t in (0..out_frames).map(|t| t * stride) {
        col.extend(frame(t).iter().zip(frame(t + 1)).zip(frame(t + 2)).flat_map(|((a, b), c)| [*a, *b, *c]));
    }
    col
}

/// Whisper's fixed sinusoidal positions, [sin | cos] of t * f(i): two tables, for the multiples of STEP and for what is
/// left, put together by the angle sum (the whole table would be a third of the loaded model).
struct Positions {
    d: usize,
    coarse: Vec<f32>, // t = 0, STEP, ..: rows of d
    fine: Vec<f32>,   // t = 0..STEP
}

impl Positions {
    const STEP: usize = 32;

    fn new(d: usize) -> Positions {
        let half = d / 2;
        let inc = (10000f64).ln() / (half - 1) as f64;
        let table = |rows: usize, step: usize| {
            let mut p = vec![0.0; rows * d];
            for i in 0..half {
                let f = (-inc * i as f64).exp();
                for (t, row) in p.chunks_exact_mut(d).enumerate() {
                    let a = (t * step) as f64 * f;
                    row[i] = a.sin() as f32;
                    row[half + i] = a.cos() as f32;
                }
            }
            p
        };
        Positions { d, coarse: table(MAX_POS.div_ceil(Self::STEP), Self::STEP), fine: table(Self::STEP, 1) }
    }

    /// Adds them to the rows of x, for t = 0 on.
    fn add_to(&self, x: &mut [f32]) {
        let half = self.d / 2;
        for (rows, coarse) in x.chunks_mut(Self::STEP * self.d).zip(self.coarse.chunks_exact(self.d)) {
            let (sin_a, cos_a) = coarse.split_at(half);
            for (row, fine) in rows.chunks_exact_mut(self.d).zip(self.fine.chunks_exact(self.d)) {
                let (sin_b, cos_b) = fine.split_at(half);
                let (s, c) = row.split_at_mut(half);
                for i in 0..half {
                    s[i] += sin_a[i] * cos_b[i] + cos_a[i] * sin_b[i];
                    c[i] += cos_a[i] * cos_b[i] - sin_a[i] * sin_b[i];
                }
            }
        }
    }
}

/// Sample rates `resample` and `predict_resampled` take (the filter length grows with the ratio of the rates).
pub const RATES: core::ops::RangeInclusive<u32> = 1_000..=768_000;

/// The input samples that the first 30 s of 16 kHz output (all `predict` uses) depend on, plus a margin beyond the
/// filter's reach (so the result is the same as resampling everything).
pub fn first_30s(audio: &[f32], rate: u32) -> &[f32] {
    let n = MAX_SAMPLES as u64 * rate as u64 / SAMPLE_RATE as u64 + 1024;
    &audio[..audio.len().min(n as usize)]
}

/// Windowed-sinc resampler (Hann window, 16 zero crossings), good enough for LID front ends. Empty if a rate is outside
/// [`RATES`].
/// Filter taps are precomputed per phase (rates reduced by their gcd, e.g. 48k -> 16k has one phase).
pub fn resample(input: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || input.is_empty() {
        return input.to_vec();
    }
    if !RATES.contains(&from) || !RATES.contains(&to) {
        return Vec::new();
    }
    let g = gcd(from as u64, to as u64);
    let (up, down) = ((to as u64 / g) as usize, (from as u64 / g) as usize);
    let cutoff = (to as f64 / from as f64).min(1.0); // relative to the input Nyquist
    let half = (16.0 / cutoff).ceil() as usize; // taps per side, in input samples
    let taps = 2 * half;
    // table[phase][j]: weight of input sample (c - half + 1 + j) for output position c + phase/up
    let phases = up.min(4096);
    let mut table = vec![0f32; phases * taps];
    for (ph, row) in table.chunks_exact_mut(taps).enumerate() {
        let frac = ph as f64 / phases as f64;
        let mut norm = 0.0;
        let mut w = vec![0f64; taps];
        for (j, w) in w.iter_mut().enumerate() {
            let dist = (j as f64 - half as f64 + 1.0) - frac;
            let x = dist * cutoff;
            let sinc = if x.abs() < 1e-9 { 1.0 } else { (PI * x).sin() / (PI * x) };
            let win = 0.5 + 0.5 * (PI * dist / half as f64).cos();
            *w = sinc * win.max(0.0);
            norm += *w;
        }
        for (r, w) in row.iter_mut().zip(&w) {
            *r = (w / norm) as f32;
        }
    }
    let out_len = (input.len() as u64 * up as u64 / down as u64) as usize;
    let mut out = Vec::with_capacity(out_len);
    for o in 0..out_len {
        let pos = o as u64 * down as u64; // in units of 1/up input samples
        let c = (pos / up as u64) as isize;
        let ph = ((pos % up as u64) as usize * phases) / up;
        let row = &table[ph * taps..(ph + 1) * taps];
        let start = c - half as isize + 1;
        let acc: f32 = if start >= 0 && (start as usize + taps) <= input.len() {
            kernels::dot(&input[start as usize..start as usize + taps], row)
        } else {
            // edges: drop taps outside the signal and renormalize
            let (mut acc, mut norm) = (0.0, 0.0);
            for (j, w) in row.iter().enumerate() {
                let i = start + j as isize;
                if i >= 0 && (i as usize) < input.len() {
                    acc += w * input[i as usize];
                    norm += w;
                }
            }
            if norm.abs() > 1e-9 { acc / norm } else { 0.0 }
        };
        out.push(acc);
    }
    out
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// Close-language groups for model files that carry none (written before the groups were stored in the file).
const DEFAULT_GROUPS: &[&[&str]] = &[
    &["uk", "ru", "be"],
    &["id", "ms"],
    &["bs", "hr", "sr"],
    &["cs", "sk"],
    &["da", "no", "nb", "nn"],
    &["hi", "ur", "mr"],
    &["bg", "mk"],
    &["zh", "yue"],
    &["th", "lo"],
];

fn resolve_sisters(langs: &[String], names: &[Vec<String>]) -> Vec<Vec<usize>> {
    let index = |c: &str| langs.iter().position(|l| l.eq_ignore_ascii_case(c));
    if names.iter().any(|n| !n.is_empty()) {
        return names.iter().enumerate().map(|(i, n)| n.iter().filter_map(|c| index(c)).filter(|&j| j != i).collect()).collect();
    }
    let mut out = vec![Vec::new(); langs.len()];
    for g in DEFAULT_GROUPS {
        let members: Vec<usize> = g.iter().filter_map(|c| index(c)).collect();
        for &i in &members {
            out[i].extend(members.iter().copied().filter(|&j| j != i));
        }
    }
    out
}

fn base(code: &str) -> &str {
    code.split(['-', '_']).next().unwrap_or(code)
}

fn restrict_probs(langs: &[String], sisters: &[Vec<usize>], probs: &[f32], allowed: &[&str]) -> Vec<f32> {
    let n = probs.len().min(langs.len());
    let ok: Vec<bool> = (0..n).map(|i| allowed.iter().any(|a| base(a).eq_ignore_ascii_case(&langs[i]))).collect();
    if !ok.iter().any(|&b| b) {
        return probs.to_vec();
    }
    let other = langs.iter().position(|l| l == "other").filter(|&o| o < n);
    let mut out = vec![0.0f32; probs.len()];
    for i in 0..n {
        if ok[i] || Some(i) == other {
            out[i] += probs[i];
            continue;
        }
        let best = sisters.get(i).into_iter().flatten().copied().filter(|&j| j < n && ok[j]).max_by(|&a, &b| probs[a].total_cmp(&probs[b]));
        if let Some(j) = best.or(other) {
            out[j] += probs[i];
        }
    }
    let sum: f32 = out.iter().sum();
    if sum > 0.0 {
        out.iter_mut().for_each(|v| *v /= sum);
    }
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A model file with one layer and f32 tensors, or, with `int4`, empty 4-bit ones where a tensor has no values.
    pub(crate) fn file(d: usize, ffn: usize, langs: usize, int4: bool) -> Vec<u8> {
        let mut o = b"TLID".to_vec();
        let words = |o: &mut Vec<u8>, w: &[usize]| w.iter().for_each(|&v| o.extend((v as u32).to_le_bytes()));
        words(&mut o, &[1, 1, d, 1, 1, langs, ffn]);
        (0..langs).for_each(|_| o.extend([1, b'a']));
        o.extend(vec![0; N_BINS * 4]);
        let layer = [(d, 1), (d, 1), (d, d), (d, 1), (d, d), (d, d), (d, 1), (d, d), (d, 1), (d, 1), (d, 1), (ffn, d), (ffn, 1), (d, ffn), (d, 1)];
        let conv = [(d, 3), (d, 1), (d, 3 * d), (d, 1)];
        let end = [(d, 1), (d, 1), (1, d), (1, 1), (d, 1), (d, 1), (langs, d), (langs, 1)];
        for (rows, cols) in conv.into_iter().chain(layer).chain(end) {
            let empty4 = int4 && rows * cols == 0;
            o.push(empty4 as u8);
            words(&mut o, &[rows, cols]);
            if empty4 {
                words(&mut o, &[32]);
            }
            o.extend(vec![0; rows * cols * 4]);
        }
        o
    }

    /// A file whose tensors all fit its header, but with nothing in some of them: an error, not a panic (it would take
    /// the app down), at load.
    #[test]
    fn empty_layers_are_refused() {
        assert_eq!(Model::from_bytes(&file(4, 8, 3, false)).map(|m| m.predict(&[0.0; 700], Mode::Fast).len()), Ok(3));
        for int4 in [false, true] {
            for (d, ffn, langs) in [(0, 8, 3), (4, 0, 3), (4, 8, 0), (0, 0, 0)] {
                assert_eq!(Model::from_bytes(&file(d, ffn, langs, int4)).err(), Some("bad model header"), "d {d}, ffn {ffn}, {langs} languages");
            }
        }
    }

    #[test]
    fn positions_are_the_sinusoids() {
        let d = 384;
        let mut x = vec![0.0; MAX_POS * d];
        Positions::new(d).add_to(&mut x);
        let inc = (10000f64).ln() / (d / 2 - 1) as f64;
        for (t, row) in x.chunks_exact(d).enumerate() {
            for i in 0..d / 2 {
                let a = t as f64 * (-inc * i as f64).exp();
                assert!((row[i] as f64 - a.sin()).abs() < 3e-7 && (row[d / 2 + i] as f64 - a.cos()).abs() < 3e-7, "t {t}, {i}");
            }
        }
    }

    #[test]
    fn im2col_takes_three_frames_and_pads() {
        let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]; // 4 frames of 2 channels
        assert_eq!(im2col(&x, 4, 2, 4, 1), [0.0, 1.0, 3.0, 0.0, 2.0, 4.0, 1.0, 3.0, 5.0, 2.0, 4.0, 6.0, 3.0, 5.0, 7.0, 4.0, 6.0, 8.0, 5.0, 7.0, 0.0, 6.0, 8.0, 0.0]);
        assert_eq!(im2col(&x, 4, 2, 2, 2), [0.0, 1.0, 3.0, 0.0, 2.0, 4.0, 3.0, 5.0, 7.0, 4.0, 6.0, 8.0]);
    }
}

#[cfg(test)]
mod restrict_tests {
    use super::*;

    fn langs(c: &[&str]) -> Vec<String> {
        c.iter().map(|s| String::from(*s)).collect()
    }

    #[test]
    fn sister_takes_the_mass() {
        let l = langs(&["en", "ru", "uk", "other"]);
        let s = resolve_sisters(&l, &vec![Vec::new(); 4]);
        let p = [0.1, 0.2, 0.6, 0.1];
        let r = restrict_probs(&l, &s, &p, &["ru", "en"]);
        assert!((r[1] - 0.8).abs() < 1e-6 && r[2] == 0.0, "{r:?}");
        let both = restrict_probs(&l, &s, &p, &["ru", "uk", "en"]);
        assert!((both[2] - 0.6).abs() < 1e-6);
    }

    #[test]
    fn unrelated_goes_to_other_and_empty_list_is_unchanged() {
        let l = langs(&["en", "fr", "de", "other"]);
        let s = resolve_sisters(&l, &vec![Vec::new(); 4]);
        let p = [0.2, 0.5, 0.2, 0.1];
        let r = restrict_probs(&l, &s, &p, &["en", "de"]);
        assert!((r[3] - 0.6).abs() < 1e-6 && r[1] == 0.0, "{r:?}");
        assert_eq!(restrict_probs(&l, &s, &p, &[]), p.to_vec());
        assert_eq!(restrict_probs(&l, &s, &p, &["xx"]), p.to_vec());
    }

    #[test]
    fn embedded_groups_and_subtags() {
        let l = langs(&["id", "ms", "uz"]);
        let names = vec![vec![String::from("ms")], vec![String::from("id")], Vec::new()];
        let s = resolve_sisters(&l, &names);
        let r = restrict_probs(&l, &s, &[0.3, 0.6, 0.1], &["ID", "uz-Cyrl"]);
        assert!((r[0] - 0.9).abs() < 1e-6 && (r[2] - 0.1).abs() < 1e-6, "{r:?}");
    }
}
