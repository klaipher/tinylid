# tinylid (Nanogram fork) changelog

Branch `nanogram`, the tinylid Nanogram builds. Consumers: iOS `third-party/tinylid/tinylid` (its BUILD); macOS through
the iOS core (`scripts/build-on-device-speech.sh`); Android `TMessagesProj/jni/tinylid`
(`prebuild/build_rust_bundle.sh`). Base: dkaraush/tinylid 5fea3f0 (Telegram-Android 13.4.4's pin; dc720ee, Telegram-iOS
13.5's pin, before 2026-12-07). How we differ from upstream: [NANOGRAM-CHANGES.md](NANOGRAM-CHANGES.md).

Newest first. Fork-only commits; entries for new work go on top under `## Unreleased`, then move under their date and

Source: branch `nanogram` (r1215/core237): the one tinylid patch of Telegram for macOS 13.5.0
(`scripts/telegram-ios-macos.patch`, applied there at build time) taken here as a code commit, so no app patches a copy
of the crate. Not pinned by an app yet.

- `tinylid_predict_with` / `Model::predict_with` / `HostClassifier`: the log-mel tinylid computes is offered to a host
  classifier first (the app's GPU); a refusal classifies it on the CPU. `predict` and `tinylid_predict` are unchanged.
  Applied onto 5fea3f0 without changes. Not compiled or run here.
head commit when the app repositories pin them. Commits that change only these two records files get no entry.

## Unreleased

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
