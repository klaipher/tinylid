# How this tinylid differs from upstream

Upstream: https://github.com/dkaraush/tinylid. Base: 5fea3f0 ("neon kernels for arm 32-bit arch", the commit
Telegram-Android 13.4.4 pins; dc720ee, "tinylid update for more languages", 2026-11-23, Telegram-iOS 13.5's pin, before
2026-12-07; 59 languages and `other`, `tinylid_restrict`). Ours: branch `nanogram`:
Accelerate and the host classifier, and on top of its 4dd2ba3 the cheaper passes of 2026-12-29 (`r1230/port`, 12 files,
+2216/-510, `git diff 4dd2ba3 --stat` without these two records files). The
fork's `main` follows upstream's and carries none of our code. History: [CHANGELOG.md](CHANGELOG.md). Format:
`docs/fork-records.md` in klaipher/nanogram. Consumers: iOS `third-party/tinylid/tinylid` (built by its
`third-party/tinylid/BUILD`); macOS through the iOS core (`scripts/build-on-device-speech.sh`); Android
`TMessagesProj/jni/tinylid` (`prebuild/build_rust_bundle.sh`). Manifest:
`shared-libraries.json` in klaipher/nanogram-deps (`kind: fork`, branch `nanogram`).

### Kernels over checked tables (2026-12-30)
- What: the NEON, float and math kernels are safe `target_feature` functions that load arrays from tables checked once. Same
  results bit for bit.
- Where: the kernel modules, `src/ffi.rs`.
- Upstream: yes, but a merge that changes a kernel needs the new form taken by hand; compare the output hashes.

### C API argument checks and unsafe lints (2026-12-30)
- What: misaligned pointers and impossible lengths are refused (test `bad_arrays_are_refused*`); `unsafe_op_in_unsafe_fn`,
  `clippy::undocumented_unsafe_blocks` and `clippy::multiple_unsafe_ops_per_block` at deny outside tests.
- Release overflow checks are set by the app build files, not here: on with `accelerate` (no measurable cost), off
  without (18% more instructions, M4).
- Where: `src/ffi.rs`, `src/lib.rs`, the kernel and runtime modules.
- Upstream: yes, each commit stands alone.

### The C header states buffer lengths and lifetimes (2026-12-29)

Annotations for Clang and the Swift importer (`counted_by`, `noescape`, nullability), empty for other compilers; no code or ABI change. A host in Swift gets
bounds-checked `Span` calls instead of pointer and length pairs. `tinylid_log_mel` returns -1 for a model whose number of mel bins is
not 80, because the caller's buffer is sized for 80 * 3000 floats.

### 4-bit weights in memory and faster kernels
- What: weights stay in 4 bits after loading (upstream widens them to f32: 34 MB; now 5.7 MB with Accelerate, 5.3
  without). With `accelerate` a matrix is widened into one reused buffer per product. Elsewhere on aarch64 the products
  are integer ones (activations in int8 per row and group), by the kernel the CPU has, asked once: smmla (i8mm), sdot
  (dotprod), else plain NEON; attention in int8 too from 128 frames on. x86-64, wasm and 32-bit ARM multiply in f32.
  Vector exp, ln, GELU, softmax and layer norm; a log-mel by FFT, or by a folded DFT on Accelerate; positions from two
  small tables. `TINYLID_KERNEL=float|neon|dot|mmla` asks for another kernel (std builds, to measure; ignored where
  the CPU can't run it).
- Why: dictation checks the language several times per phrase. M4, cycles of a pass against 4dd2ba3: 0.66 to 0.79 with
  Accelerate, 0.33 to 0.38 with sdot or smmla, 0.66 to 0.71 on plain NEON. The table is in the changelog.
- Where: 292f9d3..12786e6: `src/kernels.rs`, `src/kernels/{accelerate,float,int4,integer,neon,math,par}.rs`,
  `src/spectrum.rs`, `src/lib.rs` (`Reader`, `stack`, `Positions`), `src/compat.rs`.
- From: dkaraush/tinyasr f8b2a9b (version 10, `src/kernels.rs` and `src/lid`, Dmytro Karaush, GPL) and our tinyasr
  e988aa2 (plain NEON), rewritten for this crate: only 4-bit weights, no x86-64 and wasm kernels.
- Upstream: no (its language detection lives inside tinyasr since version 10; owner decision 2026-12-29: we keep this
  crate).
- Sync: a merge from upstream tinylid meets a split `src/kernels.rs`: its kernel changes go into `float.rs`. Without
  `std` (upstream's README build) the integer kernel is the one the build targets, so plain NEON unless told otherwise.
  Results: with `accelerate` and on f32 as before to rounding (max |dp| 5e-6); with the integer kernels a probability
  moves by up to 0.043 (40 clips, the same top language). Tests: `cargo test --release --lib` with and without
  `accelerate`; every kernel of this CPU against a plain integer product, bit for bit. 32-bit ARM not built.

### Accelerate for the matrix multiplies (cargo feature `accelerate`)
- What: with the feature on an Apple target, every matrix multiply goes to Accelerate's `cblas_sgemm`, which Apple runs
  on the CPU's matrix unit (AMX from A13 / M1, SME on M4 / A18 class), instead of the NEON panel kernel (cfg'd off then). Off by default and ignored on other targets; the consumer links Accelerate.framework.
- Why: the fork exists for this commit (upstream's crate has no such feature; owner decision 2026-12-02/03). 85% of a
  pass is matrix multiplies; dictation runs a language check at 1, 2, 5 and 10 s of speech and after each pause, and
  past 30 s of speech each check hears the latest 30 s. M4, one thread: ~15x the panel kernel per multiply at
  tinylid's shapes (98 -> ~1500 GFLOP/s); a 5 s check 54 -> 9.2 ms, 28.7 s 475 -> 99 ms, `exact` (30 s padded)
  390 -> 78 ms; load 10.4 -> 8.6 ms; memory the same. Phones not measured.
- Where: 3e258cf (2026-12-02): `Cargo.toml` (`[features] accelerate = []`), `src/kernels.rs`,
  `src/kernels/accelerate.rs`.
- Upstream: yes (could be sent as is; off by default).
- Sync: results agree with the NEON kernel to float rounding, not bit for bit (max |dp| 2.4e-7 over the probabilities of
  8 clips, the same top language everywhere). Tests: `cargo test --release --lib` with and without `--features
  accelerate` (`kernels::gemm_tests`); 5 passed at 3e258cf with rustc 1.99.1. When a released Telegram app (iOS, Mac or Android)
  moves its pin past the base, merge it INTO `nanogram`, never rebase (`check_shared.py` in klaipher/nanogram-deps
  checks the app's pin is on `origin/nanogram`). In klaipher/nanogram, `third-party/tinylid/BUILD` lists the feature in
  `crate_features` and links Accelerate.framework, and the engine's host suite (`ChatInputDictationEngineTests`) runs
  the real model on it.

### Host classifier (`tinylid_predict_with`)
- What: the log-mel is offered to a host classifier first (a callback); when it refuses, tinylid classifies on the CPU.
  Telegram for macOS 13.5.0's patch, taken as a commit.
- Where: `include/tinylid.h`, `src/ffi.rs`, `src/lib.rs`.
- Upstream: yes, as is. Sync: no patched copy in the app repositories; the apps pin this branch.

### Lints on unsafe code and on the model reader (2026-12-30)
- What: `forbid(unsafe_code)` in pure modules; arithmetic denied in the model reader; one checked helper for the C API's
  output slices.
- Where: `src/{lib,ffi,spectrum}.rs`, `src/kernels/`.
- Upstream: yes, as is. Sync: keep the reader's arithmetic checked when merging.
