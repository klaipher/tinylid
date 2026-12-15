# How this tinylid differs from upstream

Upstream: https://github.com/dkaraush/tinylid. Base: 5fea3f0 ("neon kernels for arm 32-bit arch", the commit
Telegram-Android 13.4.4 pins; dc720ee, "tinylid update for more languages", 2026-11-23, Telegram-iOS 13.5's pin, before
2026-12-07; 59 languages and `other`, `tinylid_restrict`). Ours: branch `nanogram`, one code commit over the base
(3 files, +171/-1, checked 2026-12-07 with `git diff 5fea3f0..nanogram --stat`, these two records files left out). The
fork's `main` follows upstream's and carries none of our code. History: [CHANGELOG.md](CHANGELOG.md). Format:
`docs/fork-records.md` in klaipher/nanogram. Consumers: iOS `third-party/tinylid/tinylid` (built by its
`third-party/tinylid/BUILD`); macOS through the iOS core (`scripts/build-on-device-speech.sh`); Android
`TMessagesProj/jni/tinylid` (`prebuild/build_rust_bundle.sh`). Manifest:
`shared-libraries.json` in klaipher/nanogram-deps (`kind: fork`, branch `nanogram`).

### Accelerate for the matrix multiplies (cargo feature `accelerate`)
- What: with the feature on an Apple target, every matrix multiply goes to Accelerate's `cblas_sgemm`, which Apple runs
  on the CPU's matrix unit (AMX from A13 / M1, SME on M4 / A18 class), instead of the NEON panel kernel (cfg'd off then;
  no panel repacking at load). Off by default and ignored on other targets; the consumer links Accelerate.framework.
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
  accelerate` (`kernels::gemm_tests`: gemm against an f64 reference, both weight layouts, with and without bias, only
  the first m rows read); 5 passed at 3e258cf with rustc 1.99.1. When a released Telegram app (iOS, Mac or Android)
  moves its pin past the base, merge it INTO `nanogram`, never rebase (`check_shared.py` in klaipher/nanogram-deps
  checks the app's pin is on `origin/nanogram`). In klaipher/nanogram, `third-party/tinylid/BUILD` lists the feature in
  `crate_features` and links Accelerate.framework, and the engine's host suite (`ChatInputDictationEngineTests`) runs
  the real model on it.

### Host classifier (`tinylid_predict_with`)
- What: the log-mel is offered to a host classifier first (a callback); when it refuses, tinylid classifies on the CPU.
  Telegram for macOS 13.5.0's patch, taken as a commit.
- Where: `include/tinylid.h`, `src/ffi.rs`, `src/lib.rs`.
- Upstream: yes, as is. Sync: no patched copy in the app repositories; the apps pin this branch.
