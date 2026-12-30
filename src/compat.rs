//! Float math that lives in `std` because it lowers to libm calls.
//!
//! `core` already has the pure-arithmetic methods (`abs`, `min`, `max`, `clamp`, ...). In `std`
//! builds this module is empty and the inherent methods are used; `no_std` builds call the host's
//! C libm (on wasm32, Rust's compiler-builtins provides these symbols).

#[cfg(not(feature = "std"))]
pub(crate) use libm_shim::{F32Ext, F64Ext};

#[cfg(not(feature = "std"))]
mod libm_shim {
    #![allow(unsafe_code, dead_code)] // not every target needs every function

    // SAFETY: libm's functions under their own C signatures.
    unsafe extern "C" {
        fn sqrtf(x: f32) -> f32;
        fn floorf(x: f32) -> f32;
        fn sin(x: f64) -> f64;
        fn cos(x: f64) -> f64;
        fn log(x: f64) -> f64;
        fn exp(x: f64) -> f64;
        fn ceil(x: f64) -> f64;
    }

    /// The libm-backed `f32` methods tinylid uses.
    pub(crate) trait F32Ext {
        fn sqrt(self) -> Self;
        fn floor(self) -> Self;
    }

    impl F32Ext for f32 {
        #[inline]
        fn sqrt(self) -> Self {
            // SAFETY: a libm function of one number: any value, no memory.
            unsafe { sqrtf(self) }
        }
        #[inline]
        fn floor(self) -> Self {
            // SAFETY: a libm function of one number: any value, no memory.
            unsafe { floorf(self) }
        }
    }

    /// The libm-backed `f64` methods tinylid uses (tables built once at load).
    pub(crate) trait F64Ext {
        fn sin(self) -> Self;
        fn cos(self) -> Self;
        fn ln(self) -> Self;
        fn exp(self) -> Self;
        fn ceil(self) -> Self;
    }

    impl F64Ext for f64 {
        fn sin(self) -> Self {
            // SAFETY: a libm function of one number: any value, no memory.
            unsafe { sin(self) }
        }
        fn cos(self) -> Self {
            // SAFETY: a libm function of one number: any value, no memory.
            unsafe { cos(self) }
        }
        fn ln(self) -> Self {
            // SAFETY: a libm function of one number: any value, no memory.
            unsafe { log(self) }
        }
        fn exp(self) -> Self {
            // SAFETY: a libm function of one number: any value, no memory.
            unsafe { exp(self) }
        }
        fn ceil(self) -> Self {
            // SAFETY: a libm function of one number: any value, no memory.
            unsafe { ceil(self) }
        }
    }
}
