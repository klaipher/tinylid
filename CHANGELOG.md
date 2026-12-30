# tinylid (Nanogram fork) changelog

Branch `nanogram`, the tinylid Nanogram builds. Consumers: iOS `third-party/tinylid/tinylid` (its BUILD); macOS through
the iOS core (`scripts/build-on-device-speech.sh`); Android `TMessagesProj/jni/tinylid`
(`prebuild/build_rust_bundle.sh`). Base: dkaraush/tinylid 5fea3f0 (Telegram-Android 13.4.4's pin; dc720ee, Telegram-iOS
13.5's pin, before 2026-12-07). How we differ from upstream: [NANOGRAM-CHANGES.md](NANOGRAM-CHANGES.md).

Newest first. Fork-only commits; entries for new work go on top under `## Unreleased`, then move under their date and
head commit when the app repositories pin them. Commits that change only these two records files get no entry.

## Unreleased

- 2026-12-30: the NEON, float and math kernels are safe `target_feature` functions over tables whose bounds are checked once
  (30389db, a290bd4). Same results bit for bit; NEON products of one or two rows take 10-12% less time. Output buffers of the
  C API may be uninitialised memory (9dc21d2).
- 2026-12-30: `unsafe_code` is forbidden in the pure modules; integer arithmetic is denied in the reader of model
  files, which now checks or saturates. Output slices of the C API come from one checked helper. New test of every
  C entry point. Same output.
- 2026-12-30: the C API refuses a pointer that is misaligned or a length no array can have, instead of building a slice
  from it (b9da84d). Every unsafe block says why it holds, one operation a block, under denied lints (0981775). Same output.
  The apps build with release overflow checks where the matrix multiply is Accelerate's (M4: same instructions, same
  output); without it they cost 18% and stay off.
- 2026-12-29, r1230: the C header says how long each buffer is, which pointers may be NULL and which are not kept after the
  call (`counted_by`, nullability, `noescape`, for Clang only; nothing for other compilers). Swift 6.4 then offers bounds-checked
  `Span` calls. No code or ABI change.
- 2026-12-29, r1230: `tinylid_log_mel` refuses a model whose number of mel bins is not 80. It wrote n_mels * 3000 floats into a
  buffer the header sizes for 80 * 3000, so a file with more bins would have written past it. No app calls it.

### Cheaper passes, a quarter of the memory (r1230/port)

Source: branch `r1230/port` from 4dd2ba3. Owner decision 2026-12-29: we stay on our own crate and carry over, one by
one, what helps us of the work dkaraush/tinyasr did on the language detection it took in at version 10 (f8b2a9b, Dmytro
Karaush, GPL). Header, exports, features and model file are unchanged. Not pinned by an app yet.

- 292f9d3 Vector exp, ln, GELU, softmax and layer norm (`src/kernels/math.rs`).
- d7751a6 Log-mel (`src/spectrum.rs`): upstream's 400-point FFT; with Accelerate a DFT folded by its symmetry, 128
  windows at a time, ours, 3x cheaper than that FFT.
- 7e28415 Weights stay 4-bit in memory (`Int4`), q, k and v are one matrix. With Accelerate they are widened to f32 into
  one reused buffer, a matrix per product. `src/kernels.rs` is split: `accelerate.rs`, `float.rs`, `int4.rs`, `par.rs`.
- b4c4fa3 Accelerate: attention 512 rows at a time (a bigger product wakes the threads of its BLAS).
- 3c8fa66 Positions from two small tables; the convolutions' input copied by whole frames.
- 73d606a Loading takes whole bytes of weights.
- 31b03a5 aarch64 without Accelerate (Android): integer products, the kernel picked at run time (`Kernel`: smmla, sdot,
  plain NEON mla from our tinyasr e988aa2), the weights laid out for it at load; x86-64 and 32-bit ARM stay on f32.
- 12786e6 The same builds: attention in int8 from 128 frames (2.5 s) on, 256 rows at a time.
- Review: a model file with an empty layer or no languages is refused at load ("bad model header"). 7e28415 panicked on
  it, at load or in the first pass; 4dd2ba3 loaded a file without languages and answered with nothing.

M4, against 4dd2ba3, medians of alternated runs, 3 clips: CPU cycles of a pass at 1 / 2 / 3 / 5 / 30 s, a load, the
loaded model (before 34 MB). "v10" is tinyasr 10 with our changes.

| | 1 s | 2 s | 3 s | 5 s | 30 s | load | memory |
|---|---|---|---|---|---|---|---|
| Accelerate | 0.79 | 0.70 | 0.70 | 0.70 | 0.66 | 0.32 | 5.7 MB |
| Accelerate, v10 | 1.14 | 0.99 | 0.93 | 0.84 | 0.77 | 1.05 | 7.4 MB |
| sdot | 0.33 | 0.36 | 0.34 | 0.34 | 0.36 | 0.11 | 5.3 MB |
| sdot, v10 | 0.33 | 0.36 | 0.35 | 0.35 | 0.39 | 0.94 | 7.5 MB |
| smmla | 0.35 | 0.38 | 0.36 | 0.36 | 0.38 | 0.16 | 5.3 MB |
| plain NEON | 0.66 | 0.68 | 0.68 | 0.68 | 0.71 | 0.11 | 5.3 MB |
| f32 | 0.97 | 0.96 | 0.97 | 0.93 | 0.89 | 0.15 | 5.3 MB |

CPU energy of a pass with Accelerate: 1.10 at 1 s (+0.7 mJ), 0.93 at 2 s, 0.82 at 5 s, 0.73 at 30 s; with sdot 0.19 to
0.34. Phones not measured.

Answers against 4dd2ba3, 40 clips at 1, 2, 3, 5 and 30 s: the same most likely language everywhere, and among en, ru and
uk. A probability moves by at most 3e-6 with Accelerate, 5e-6 on f32, 0.043 with the integer kernels (activations in
int8; the three give the same bits, sdot and smmla attention included).

Left out: x86-64 and wasm kernels (no app runs them), the kernels for one or two rows (only the last layer has so few),
integer kernels for 32-bit ARM (no toolchain here to build or run them; it stays on the f32 NEON kernel), the SME kernel
(Accelerate uses the same unit), the buffer pool (at most 3 % of a 1 s pass), and v10's interface.

Tests: 13 with `accelerate`, 14 without, release and debug, also with `threads`; on x86-64 under Rosetta. Every kernel
the CPU has is compared bit for bit with a plain integer product; 32-bit ARM not built.

### Host classifier per call

Source: branch `nanogram` (r1215/core237): the one tinylid patch of Telegram for macOS 13.5.0
(`scripts/telegram-ios-macos.patch`, applied there at build time) taken here as a code commit, so no app patches a copy
of the crate. Not pinned by an app yet.

- `tinylid_predict_with` / `Model::predict_with` / `HostClassifier`: the log-mel tinylid computes is offered to a host
  classifier first (the app's GPU); a refusal classifies it on the CPU. `predict` and `tinylid_predict` are unchanged.
  Applied onto 5fea3f0 without changes. Not compiled or run here.

### Merge of upstream 5fea3f0

Source: branch `nanogram` on upstream 5fea3f0 (Telegram-Android 13.4.4's pin), merged with a merge commit (no rebase),
with the records in the same merge commit. Not pinned by an app yet (owner decision 2026-12-07: tinylid follows upstream
on iOS, Mac and Android together with tinyasr version 7).

- Merge of upstream 5fea3f0 "neon kernels for arm 32-bit arch" (2026-12): ARMv7 NEON micro-kernel (inline asm, 2x16
  accumulators) for 32-bit ARM on Android and Linux; no change on other targets. One merge conflict, in
  `src/kernels.rs`: our Accelerate gate and upstream's new `cfg` on the portable `kernel` both stay (the portable kernel
  is compiled off when `accelerate` is on for Apple, and when aarch64 or ARMv7 Android/Linux has its own). Checked on
  the host (rustc 1.100.0): `cargo check --features c-api,std` with and without `accelerate`, and `cargo test --lib`
  with `accelerate` (5 passed). The ARMv7 path was not built here (no target toolchain).

## 2026-12-02 - 3e258cf

Source: branch `nanogram` @ 3e258cf on upstream dc720ee, with the records commit that adds this file on top. Pinned by
Nanogram iOS from 2026-12-03 (klaipher/nanogram branch perf/speech; before, the official dkaraush/tinylid dc720ee) and
by the nanogram-deps manifest.

- The fork (owner decision 2026-12-02/03) exists for the Accelerate commit below: upstream's crate has no such
  feature, and the one-source rule allows no patch outside a fork branch. dc720ee is still on upstream's `main`.
- 3e258cf Matrix multiplies on Accelerate (cargo feature `accelerate`, Apple targets only, off by default):
  `cblas_sgemm` on the CPU's matrix unit (AMX / SME) instead of the NEON panel kernel, about 15x per multiply at
  tinylid's shapes on an M4, one thread. A whole pass: 5 s 54 -> 9.2 ms, 28.7 s 475 -> 99 ms, `exact` (30 s padded)
  390 -> 78 ms; load 10.4 -> 8.6 ms (no panel repacking). Results agree with the NEON kernel to float rounding (max
  |dp| 2.4e-7 over 8 clips, the same top language). Tests `kernels::gemm_tests`, run with and without the feature (5
  passed, rustc 1.99.1).
