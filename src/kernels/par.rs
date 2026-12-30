//! Splitting a product over threads (the `threads` feature, std only). How it is split never changes a result.

#![forbid(unsafe_code)]

/// f(i, chunk i) for the chunks of `out` (`len` values each, the last one shorter): on this thread, or with `threads`
/// and enough `work` (multiply-adds in all) on several, each taking a run of chunks.
pub fn chunks_mut(out: &mut [f32], len: usize, work: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    let len = len.max(1);
    #[cfg(all(feature = "threads", not(target_arch = "wasm32")))]
    {
        let per = out.len().div_ceil(len).div_ceil(threads_for(work)).max(1);
        if out.len() > per * len {
            let f = &f;
            std::thread::scope(|s| {
                for (t, out) in out.chunks_mut(per * len).enumerate() {
                    s.spawn(move || out.chunks_mut(len).enumerate().for_each(|(i, c)| f(t * per + i, c)));
                }
            });
            return;
        }
    }
    let _ = work;
    out.chunks_mut(len).enumerate().for_each(|(i, c)| f(i, c));
}

#[cfg(all(feature = "threads", not(target_arch = "wasm32")))]
fn threads_for(work: usize) -> usize {
    use std::sync::OnceLock;
    static N: OnceLock<usize> = OnceLock::new();
    if work < 4_000_000 {
        return 1;
    }
    *N.get_or_init(|| {
        let env = std::env::var("TINYLID_THREADS").ok().and_then(|v| v.parse().ok());
        env.unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get().min(8))).max(1)
    })
}
