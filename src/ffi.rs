//! C ABI for Android (JNI shim), iOS (static lib) and WebAssembly. Declared in include/tinylid.h;
//! the summary below uses void* for the model handle.
//!
//! ```c
//! void*  tinylid_load(const uint8_t* model, size_t len);          // NULL on error
//! void   tinylid_free(void* m);
//! uint32_t    tinylid_num_languages(const void* m);
//! const char* tinylid_language(const void* m, uint32_t i);       // NUL-terminated code, e.g. "uk"
//! int32_t tinylid_predict(const void* m, const float* audio, size_t n, uint32_t sample_rate,
//!                         int32_t exact, float* probs_out);     // probs_out[num_languages]; 0 = ok
//! int32_t tinylid_restrict(const void* m, const float* probs, const char* langs, float* out);
//!                         // probs limited to a comma-separated list of codes ("ru,en"); 0 = ok
//! int32_t tinylid_log_mel(const void* m, const float* audio, size_t n, uint32_t sample_rate,
//!                         float* out);                     // out[80 * 3000], Whisper/Ear input
//! uint8_t* tinylid_alloc(size_t len); void tinylid_dealloc(uint8_t* p, size_t len);  // wasm only
//! ```

#![allow(unsafe_code)]

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::mem::MaybeUninit;

use crate::{Mode, Model};

pub struct Handle {
    model: Model,
    names: Vec<Vec<u8>>, // NUL-terminated language codes
}

/// Whether `p` can be the start of `n` values: not null, aligned, and no longer than an array can be. What C can get
/// wrong without the pointer being dangling, refused rather than undefined.
fn array<T>(p: *const T, n: usize) -> bool {
    !p.is_null() && p.is_aligned() && n <= isize::MAX as usize / core::mem::size_of::<T>().max(1)
}

/// The handle behind `h`, None for NULL.
///
/// # Safety
/// `h` is NULL or came from `tinylid_load` and is not freed while the reference lives.
unsafe fn handle<'a>(h: *const Handle) -> Option<&'a Handle> {
    // SAFETY: the caller's contract.
    unsafe { h.as_ref() }
}

/// The `n` values at `p`; None where `array` refuses.
///
/// # Safety
/// A non-null, aligned `p` points to `n` initialized values that nothing writes while the reference lives.
unsafe fn values<'a, T>(p: *const T, n: usize) -> Option<&'a [T]> {
    // SAFETY: not null, aligned and in bounds of an array (`array`); readable by the caller's contract.
    array(p, n).then(|| unsafe { core::slice::from_raw_parts(p, n) })
}

/// `values` for memory the caller lets us write, which may be fresh.
///
/// # Safety
/// A non-null, aligned `p` has room for `n` values that nothing else touches while the reference lives.
unsafe fn room<'a, T>(p: *mut T, n: usize) -> Option<&'a mut [MaybeUninit<T>]> {
    // SAFETY: not null, aligned and in bounds of an array (`array`); writable by the caller's contract.
    array(p, n).then(|| unsafe { core::slice::from_raw_parts_mut(p.cast(), n) })
}

/// Copies `from` to the `from.len()` values at `p`; false where `array` refuses.
///
/// # Safety
/// A non-null, aligned `p` has room for `from.len()` values that nothing else touches during the call.
unsafe fn give(p: *mut f32, from: &[f32]) -> bool {
    // SAFETY: room for them by the caller's contract.
    let Some(out) = (unsafe { room(p, from.len()) }) else { return false };
    out.write_copy_of_slice(from);
    true
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinylid_load(data: *const u8, len: usize) -> *mut Handle {
    // SAFETY: `data` is NULL or points to `len` bytes, read during this call only (tinylid.h).
    let Some(bytes) = (unsafe { values(data, len) }) else {
        return core::ptr::null_mut();
    };
    match Model::from_bytes(bytes) {
        Ok(model) => {
            let names = model.languages().iter().map(|l| l.bytes().chain([0]).collect()).collect();
            Box::into_raw(Box::new(Handle { model, names }))
        }
        Err(_) => core::ptr::null_mut(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinylid_free(h: *mut Handle) {
    if !h.is_null() {
        // SAFETY: `h` came from `tinylid_load` (Box::into_raw) and the host frees it once (tinylid.h).
        drop(unsafe { Box::from_raw(h) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinylid_num_languages(h: *const Handle) -> u32 {
    // SAFETY: NULL or a live handle (tinylid.h).
    unsafe { handle(h) }.map_or(0, |h| h.names.len() as u32)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinylid_language(h: *const Handle, i: u32) -> *const u8 {
    // SAFETY: NULL or a live handle (tinylid.h).
    unsafe { handle(h) }.and_then(|h| h.names.get(i as usize)).map_or(core::ptr::null(), |n| n.as_ptr())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinylid_predict(
    h: *const Handle,
    audio: *const f32,
    n: usize,
    sample_rate: u32,
    exact: i32,
    probs_out: *mut f32,
) -> i32 {
    // SAFETY: NULL or a live handle (tinylid.h).
    let Some(h) = (unsafe { handle(h) }) else { return -1 };
    if !array(probs_out, h.names.len()) || !(sample_rate == crate::SAMPLE_RATE || crate::RATES.contains(&sample_rate)) {
        return -1;
    }
    // SAFETY: NULL or `n` floats, read during this call only (tinylid.h).
    let Some(audio) = (unsafe { values(audio, n) }) else { return -1 };
    let mode = if exact != 0 { Mode::Exact } else { Mode::Fast };
    let probs = h.model.predict_resampled(audio, sample_rate, mode);
    // SAFETY: room for `tinylid_num_languages` floats (tinylid.h), as many as `probs` has; `audio` is not read again,
    // so the host may have passed the same buffer.
    if unsafe { give(probs_out, &probs) } { 0 } else { -1 }
}

/// The host's classifier for `tinylid_predict_with`: 0 when it wrote the probabilities, else tinylid classifies.
pub type HostClassify = unsafe extern "C" fn(
    ctx: *mut core::ffi::c_void,
    mel: *const f32,
    frames: usize,
    n_mels: usize,
    valid: usize,
    probs_out: *mut f32,
    n_langs: usize,
) -> i32;

struct CHost {
    classify: HostClassify,
    ctx: *mut core::ffi::c_void,
}

impl crate::HostClassifier for CHost {
    fn classify(&mut self, mel: &[f32], frames: usize, n_mels: usize, valid: usize, probs: &mut [f32]) -> bool {
        // SAFETY: the host's function with its own `ctx`, `frames` x `n_mels` floats of `mel` and `probs.len()` floats
        // of room, both only for this call (tinylid.h).
        unsafe { (self.classify)(self.ctx, mel.as_ptr(), frames, n_mels, valid, probs.as_mut_ptr(), probs.len()) == 0 }
    }
}

/// As `tinylid_predict`, but once the log-mel is computed `classify` (when not NULL) is given it first, with `ctx`;
/// a non-zero answer has tinylid classify the same log-mel on the CPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinylid_predict_with(
    h: *const Handle,
    audio: *const f32,
    n: usize,
    sample_rate: u32,
    exact: i32,
    classify: Option<HostClassify>,
    ctx: *mut core::ffi::c_void,
    probs_out: *mut f32,
) -> i32 {
    // SAFETY: NULL or a live handle (tinylid.h).
    let Some(h) = (unsafe { handle(h) }) else { return -1 };
    if !array(probs_out, h.names.len()) || !(sample_rate == crate::SAMPLE_RATE || crate::RATES.contains(&sample_rate)) {
        return -1;
    }
    // SAFETY: NULL or `n` floats, read during this call only (tinylid.h).
    let Some(audio) = (unsafe { values(audio, n) }) else { return -1 };
    let mode = if exact != 0 { Mode::Exact } else { Mode::Fast };
    let probs = match classify {
        Some(classify) => {
            let mut host = CHost { classify, ctx };
            h.model.predict_resampled_with(audio, sample_rate, mode, Some(&mut host))
        }
        None => h.model.predict_resampled(audio, sample_rate, mode),
    };
    // SAFETY: room for `tinylid_num_languages` floats (tinylid.h), as many as `probs` has; `audio` is not read again,
    // so the host may have passed the same buffer.
    if unsafe { give(probs_out, &probs) } { 0 } else { -1 }
}

/// `probs` (num_languages values from tinylid_predict) limited to the comma-separated codes in `langs`, as
/// `Model::restrict`: a language outside the list gives its probability to its most likely listed close language
/// (else to `other`). `out` holds num_languages values; `out` may equal `probs`. NULL or empty `langs`: a copy.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinylid_restrict(h: *const Handle, probs: *const f32, langs: *const core::ffi::c_char, out: *mut f32) -> i32 {
    // SAFETY: NULL or a live handle (tinylid.h).
    let Some(h) = (unsafe { handle(h) }) else { return -1 };
    let n = h.names.len();
    if !array(out, n) {
        return -1;
    }
    // SAFETY: NULL or `n` floats (tinylid.h); copied at once, because `out` may be the same buffer.
    let Some(p) = (unsafe { values(probs, n) }) else { return -1 };
    let p = p.to_vec();
    let list = if langs.is_null() {
        ""
    } else {
        // SAFETY: a NUL-terminated string, read during this call only (tinylid.h).
        unsafe { core::ffi::CStr::from_ptr(langs) }.to_str().unwrap_or("")
    };
    let allowed: Vec<&str> = list.split(',').map(str::trim).filter(|c| !c.is_empty()).collect();
    let r = h.model.restrict(&p, &allowed);
    // SAFETY: room for `n` floats (tinylid.h); `restrict` gives one per language.
    if unsafe { give(out, &r) } { 0 } else { -1 }
}

/// Whisper log-mel (80 x 3000, channel-major) of the first 30 s, for running Ear-style models. A model with another
/// number of mel bins is refused: the header promises the host exactly 80 * 3000 floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinylid_log_mel(h: *const Handle, audio: *const f32, n: usize, sample_rate: u32, out: *mut f32) -> i32 {
    // SAFETY: NULL or a live handle (tinylid.h).
    let Some(h) = (unsafe { handle(h) }) else { return -1 };
    if h.model.n_mels != 80 || !array(out, 80 * 3000) || !(sample_rate == crate::SAMPLE_RATE || crate::RATES.contains(&sample_rate)) {
        return -1;
    }
    // SAFETY: NULL or `n` floats, read during this call only (tinylid.h).
    let Some(audio) = (unsafe { values(audio, n) }) else { return -1 };
    let audio = crate::resample(crate::first_30s(audio, sample_rate), sample_rate, crate::SAMPLE_RATE);
    let mel = h.model.log_mel_30s(&audio);
    // SAFETY: room for 80 * 3000 floats (tinylid.h); `mel` has `n_mels` (80) x 3000.
    if unsafe { give(out, &mel) } { 0 } else { -1 }
}

/// 16-byte aligned, so a JS host can place f32 audio in wasm memory. NULL if `len` is too large.
/// Native hosts use their own allocator, so these two exist only in wasm builds.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn tinylid_alloc(len: usize) -> *mut u8 {
    match layout(len) {
        // SAFETY: `layout` has a size of at least 1.
        Some(l) => unsafe { alloc::alloc::alloc(l) },
        None => core::ptr::null_mut(),
    }
}

#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinylid_dealloc(p: *mut u8, len: usize) {
    if let (false, Some(l)) = (p.is_null(), layout(len)) {
        // SAFETY: `p` came from `tinylid_alloc(len)`, which used this layout.
        unsafe { alloc::alloc::dealloc(p, l) };
    }
}

#[cfg(target_arch = "wasm32")]
fn layout(len: usize) -> Option<core::alloc::Layout> {
    core::alloc::Layout::from_size_align(len.max(1), 16).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What C can pass that is not an array: refused, nothing read or written.
    #[test]
    fn bad_arrays_are_refused() {
        let floats = [0f32; 2];
        let p = floats.as_ptr();
        assert!(array(p, 2));
        assert!(!array(core::ptr::null::<f32>(), 0));
        assert!(!array(p.cast::<u8>().wrapping_add(1).cast::<f32>(), 1));
        assert!(!array(p, usize::MAX / 2));
    }

    /// Every entry point as C calls it, with a small model and with what C can get wrong (Miri runs this).
    #[test]
    fn the_c_interface() {
        let file = crate::tests::file(4, 8, 3, false);
        let none = core::ptr::null::<f32>();
        // SAFETY: NULL, or live values of this test with their lengths (or lengths the call must refuse before reading); a handle is live or NULL.
        assert!(unsafe { tinylid_load(core::ptr::null(), 1) }.is_null());
        // SAFETY: as above.
        assert!(unsafe { tinylid_load(file.as_ptr(), 3) }.is_null());
        // SAFETY: as above.
        assert!(unsafe { tinylid_load(file.as_ptr(), usize::MAX) }.is_null());
        // SAFETY: as above.
        let h = unsafe { tinylid_load(file.as_ptr(), file.len()) };
        assert!(!h.is_null());
        // SAFETY: as above.
        assert_eq!(unsafe { tinylid_num_languages(h) }, 3);
        // SAFETY: as above.
        assert_eq!(unsafe { tinylid_num_languages(core::ptr::null()) }, 0);
        // SAFETY: as above.
        let first = unsafe { tinylid_language(h, 0) };
        // SAFETY: a name of the live handle, NUL-terminated, so it has a first byte.
        assert_eq!(unsafe { *first }, b'a');
        // SAFETY: as above.
        assert!(unsafe { tinylid_language(h, 3) }.is_null());
        let audio = [0f32; 700];
        let mut probs = [0f32; 3];
        let out = probs.as_mut_ptr();
        // SAFETY: as above.
        assert_eq!(unsafe { tinylid_predict(h, audio.as_ptr(), audio.len(), 1, 0, out) }, -1); // no such rate
        // SAFETY: as above.
        assert_eq!(unsafe { tinylid_predict(h, none, 700, crate::SAMPLE_RATE, 0, out) }, -1);
        // SAFETY: as above.
        assert_eq!(unsafe { tinylid_predict(core::ptr::null(), audio.as_ptr(), 700, crate::SAMPLE_RATE, 0, out) }, -1);
        // SAFETY: as above.
        assert_eq!(unsafe { tinylid_predict_with(h, audio.as_ptr(), 700, crate::SAMPLE_RATE, 0, None, core::ptr::null_mut(), core::ptr::null_mut()) }, -1);
        // a whole pass is too slow under Miri (30 s of features)
        if cfg!(not(miri)) {
            // SAFETY: as above.
            assert_eq!(unsafe { tinylid_predict(h, audio.as_ptr(), audio.len(), crate::SAMPLE_RATE, 0, out) }, 0);
            // SAFETY: as above.
            assert_eq!(unsafe { tinylid_predict_with(h, audio.as_ptr(), audio.len(), crate::SAMPLE_RATE, 1, None, core::ptr::null_mut(), out) }, 0);
        }
        let given = [0.5f32, 0.25, 0.25];
        let mut kept = [0f32; 3];
        // SAFETY: as above.
        assert_eq!(unsafe { tinylid_restrict(h, given.as_ptr(), c"a".as_ptr(), kept.as_mut_ptr()) }, 0);
        // SAFETY: as above.
        assert_eq!(unsafe { tinylid_restrict(h, given.as_ptr(), core::ptr::null(), kept.as_mut_ptr()) }, 0);
        // SAFETY: as above.
        assert_eq!(unsafe { tinylid_restrict(h, none, core::ptr::null(), kept.as_mut_ptr()) }, -1);
        // SAFETY: as above.
        assert_eq!(unsafe { tinylid_restrict(h, given.as_ptr(), core::ptr::null(), core::ptr::null_mut()) }, -1);
        // SAFETY: as above.
        assert_eq!(unsafe { tinylid_log_mel(h, audio.as_ptr(), 700, crate::SAMPLE_RATE, core::ptr::null_mut()) }, -1);
        // SAFETY: as above.
        unsafe { tinylid_free(h) };
        // SAFETY: as above.
        unsafe { tinylid_free(core::ptr::null_mut()) };
    }
}
