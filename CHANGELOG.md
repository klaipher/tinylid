# tinylid (Nanogram fork) changelog

Branch `nanogram`, the tinylid Nanogram builds (iOS; macOS and Android adopt it with their own upstream syncs). Base:
dkaraush/tinylid dc720ee (Telegram-iOS 13.5's pin). How we differ from upstream:
[NANOGRAM-CHANGES.md](NANOGRAM-CHANGES.md).

Newest first. Fork-only commits; entries for new work go on top under `## Unreleased`, then move under their date and
head commit when the app repositories pin them. Commits that change only these two records files get no entry.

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
