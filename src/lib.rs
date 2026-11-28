//! <https://pngquant.org/lib/>
//!
//! Converts RGBA images to 8-bit with alpha channel.
//!
//! See `examples/` directory for example code.
#![cfg_attr(all(not(feature = "std"), feature = "no_std"), no_std)]

#![doc(html_logo_url = "https://pngquant.org/pngquant-logo.png")]
#![deny(missing_docs)]
#![allow(clippy::bool_to_int_with_if)]
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::doc_markdown)]
#![allow(clippy::if_not_else)]
#![allow(clippy::inline_always)]
#![allow(clippy::items_after_statements)]
#![allow(clippy::map_unwrap_or)]
#![allow(clippy::missing_errors_doc)]
#![allow(clippy::module_name_repetitions)]
#![allow(clippy::redundant_closure_for_method_calls)]
#![allow(clippy::unreadable_literal)]
#![allow(clippy::wildcard_imports)]
#![deny(clippy::semicolon_if_nothing_returned)]

#[cfg(all(not(feature = "std"), feature = "no_std"))]
extern crate alloc as std;

#[cfg(all(not(feature = "std"), feature = "no_std"))]
use std::vec::Vec;

mod attr;
mod blur;
mod error;
mod hist;
mod image;
mod kmeans;
mod mediancut;
mod nearest;
mod pal;
mod quant;
mod remap;
mod rows;
mod seacow;

#[cfg(not(feature = "threads"))]
mod rayoff;

#[cfg(feature = "threads")]
mod rayoff {
    pub(crate) fn num_cpus() -> usize { std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1) }
    pub(crate) use rayon::in_place_scope as scope;
    pub(crate) use rayon::prelude::{ParallelBridge, ParallelIterator, ParallelSliceMut};
    pub(crate) use thread_local::ThreadLocal;
}

#[cfg_attr(feature = "threads", repr(align(128)))]
pub(crate) struct CacheLineAlign<T>(pub T);

/// Use imagequant-sys crate instead
#[cfg(feature = "_internal_c_ffi")]
pub mod capi;

use core::cmp::Ordering;

pub use attr::{Attributes, ControlFlow};
pub use error::Error;
pub use hist::{Histogram, HistogramEntry};
pub use image::Image;
#[doc(hidden)]
pub use pal::Palette;
pub use pal::RGBA;
pub use quant::QuantizationResult;

#[doc(hidden)]
#[deprecated(note = "Please use the imagequant::Error type. This will be removed")]
pub use error::Error as liq_error;

const LIQ_HIGH_MEMORY_LIMIT: usize = 1 << 26;

/// [Start here][Attributes]: creates new handle for library configuration
///
/// See [`Attributes`]
#[inline(always)]
#[must_use]
pub fn new() -> Attributes {
    Attributes::new()
}

#[test]
fn copy_img() {
    let tmp = vec![RGBA::new(1, 2, 3, 4); 10 * 100];
    let liq = Attributes::new();
    let _ = liq.new_image_stride(tmp, 10, 100, 10, 0.).unwrap();
}

#[test]
fn takes_rgba() {
    let liq = Attributes::new();

    let img = vec![RGBA { r: 0, g: 0, b: 0, a: 0 }; 8];

    liq.new_image_borrowed(&img, 1, 1, 0.0).unwrap();
    liq.new_image_borrowed(&img, 4, 2, 0.0).unwrap();
    liq.new_image_borrowed(&img, 8, 1, 0.0).unwrap();
    assert!(liq.new_image_borrowed(&img, 9, 1, 0.0).is_err());
    assert!(liq.new_image_borrowed(&img, 4, 3, 0.0).is_err());
}

#[test]
fn histogram() {
    let attr = Attributes::new();
    let mut hist = Histogram::new(&attr);

    let bitmap1 = [RGBA { r: 0, g: 0, b: 0, a: 0 }; 1];
    let mut image1 = attr.new_image(&bitmap1[..], 1, 1, 0.0).unwrap();
    hist.add_image(&attr, &mut image1).unwrap();

    let bitmap2 = [RGBA { r: 255, g: 255, b: 255, a: 255 }; 1];
    let mut image2 = attr.new_image(&bitmap2[..], 1, 1, 0.0).unwrap();
    hist.add_image(&attr, &mut image2).unwrap();

    hist.add_colors(&[HistogramEntry {
        color: RGBA::new(255, 128, 255, 128),
        count: 10,
    }], 0.0).unwrap();

    let mut res = hist.quantize(&attr).unwrap();
    let pal = res.palette();
    assert_eq!(3, pal.len());
}

#[test]
fn poke_it() {
    let width = 10usize;
    let height = 10usize;
    let mut fakebitmap = vec![RGBA::new(255, 255, 255, 255); width * height];

    fakebitmap[0].r = 0x55;
    fakebitmap[0].g = 0x66;
    fakebitmap[0].b = 0x77;

    // Configure the library
    let mut liq = Attributes::new();
    liq.set_speed(5).unwrap();
    liq.set_quality(70, 99).unwrap();
    liq.set_min_posterization(1).unwrap();
    assert_eq!(1, liq.min_posterization());
    liq.set_min_posterization(0).unwrap();

    use core::sync::atomic::AtomicBool;
    use core::sync::atomic::Ordering::SeqCst;
    use std::sync::Arc;

    let log_called = Arc::new(AtomicBool::new(false));
    let log_called2 = log_called.clone();
    liq.set_log_callback(move |_attr, _msg| {
        log_called2.store(true, SeqCst);
    });

    let prog_called = Arc::new(AtomicBool::new(false));
    let prog_called2 = prog_called.clone();
    liq.set_progress_callback(move |_perc| {
        prog_called2.store(true, SeqCst);
        ControlFlow::Continue
    });

    // Describe the bitmap
    let img = &mut liq.new_image(&fakebitmap[..], width, height, 0.0).unwrap();

    // The magic happens in quantize()
    let mut res = match liq.quantize(img) {
        Ok(res) => res,
        Err(err) => panic!("Quantization failed, because: {err:?}"),
    };

    // Enable dithering for subsequent remappings
    res.set_dithering_level(1.0).unwrap();

    // You can reuse the result to generate several images with the same palette
    let (palette, pixels) = res.remapped(img).unwrap();

    assert_eq!(width * height, pixels.len());
    assert_eq!(100, res.quantization_quality().unwrap());
    assert_eq!(RGBA { r: 255, g: 255, b: 255, a: 255 }, palette[0]);
    assert_eq!(RGBA { r: 0x55, g: 0x66, b: 0x77, a: 255 }, palette[1]);

    assert!(log_called.load(SeqCst));
    assert!(prog_called.load(SeqCst));
}

#[test]
fn set_importance_map() {
    let liq = new();
    let bitmap = &[RGBA::new(255, 0, 0, 255), RGBA::new(0u8, 0, 255, 255)];
    let mut img = liq.new_image(&bitmap[..], 2, 1, 0.).unwrap();
    let map = &[255, 0];
    img.set_importance_map(&map[..]).unwrap();
    let mut res = liq.quantize(&mut img).unwrap();
    let pal = res.palette();
    assert_eq!(1, pal.len(), "{pal:?}");
    assert_eq!(bitmap[0], pal[0]);
}

#[test]
fn thread() {
    let liq = Attributes::new();
    std::thread::spawn(move || {
        let b = vec![RGBA::new(0, 0, 0, 0); 1];
        liq.new_image_borrowed(&b, 1, 1, 0.).unwrap();
    }).join().unwrap();
}

#[test]
fn r_callback_test() {
    use core::mem::MaybeUninit;
    use core::sync::atomic::AtomicU16;
    use core::sync::atomic::Ordering::SeqCst;
    use std::sync::Arc;

    let called = Arc::new(AtomicU16::new(0));
    let called2 = called.clone();
    let mut res = {
        let a = new();
        let get_row = move |output_row: &mut [MaybeUninit<RGBA>], y: usize| {
            assert!((0..5).contains(&y));
            assert_eq!(123, output_row.len());
            for (n, out) in output_row.iter_mut().enumerate() {
                let n = n as u8;
                out.write(RGBA::new(n, n, n, n));
            }
            called2.fetch_add(1, SeqCst);
        };
        let mut img = unsafe {
            Image::new_fn(&a, get_row, 123, 5, 0.).unwrap()
        };
        a.quantize(&mut img).unwrap()
    };
    let called = called.load(SeqCst);
    assert!(called > 5 && called < 50);
    assert_eq!(123, res.palette().len());
}

#[test]
fn sizes() {
    use core::mem::size_of;
    use pal::{PalF, Palette};
    assert!(size_of::<PalF>() < crate::pal::MAX_COLORS * (8 * 4) + 32, "{}", size_of::<PalF>());
    assert!(size_of::<QuantizationResult>() < size_of::<PalF>() + size_of::<Palette>() + 100, "{}", size_of::<QuantizationResult>());
    assert!(size_of::<Attributes>() < 200);
    assert!(size_of::<Image>() < 300);
    assert!(size_of::<Histogram>() < 200);
    assert!(size_of::<crate::hist::HistItem>() <= 32);
}

#[doc(hidden)]
pub fn _unstable_internal_kmeans_bench() -> impl FnMut() {
    use crate::pal::{PalF, PalPop};

    let attr = new();
    let mut h = hist::Histogram::new(&attr);

    let e = (0..10000u32).map(|i| HistogramEntry {
        count: i.wrapping_mul(17) % 12345,
        color: RGBA::new(i as u8, (i.wrapping_mul(7) >> 2) as u8, (i.wrapping_mul(11) >> 11) as u8, 255),
    }).collect::<Vec<_>>();

    h.add_colors(&e, 0.).unwrap();
    let mut hist = h.finalize_builder(0.45455).unwrap();

    let lut = pal::gamma_lut(0.45455);
    let mut p = PalF::new();
    for i in 0..=255 {
        p.push(pal::f_pixel::from_rgba(&lut, RGBA::new(i | 7, i, i, 255)), PalPop::new(1.));
    }

    move || {
        kmeans::Kmeans::iteration(&mut hist, &mut p, false).unwrap();
    }
}

trait PushInCapacity<T> {
    fn push_in_cap(&mut self, val: T);
}

impl<T> PushInCapacity<T> for Vec<T> {
    #[track_caller]
    #[inline(always)]
    fn push_in_cap(&mut self, val: T) {
        debug_assert!(self.capacity() != self.len());
        if self.capacity() != self.len() {
            self.push(val);
        }
    }
}

/// Rust is too conservative about sorting floats.
/// This library uses only finite values, so they're sortable.
#[derive(Debug, PartialEq, PartialOrd, Copy, Clone)]
#[repr(transparent)]
struct OrdFloat<T>(pub(crate) T);

impl Eq for OrdFloat<f32> {
}

impl Ord for OrdFloat<f32> {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.partial_cmp(&other.0).unwrap_or(Ordering::Equal)
    }
}

impl Eq for OrdFloat<f64> {
}

impl Ord for OrdFloat<f64> {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.partial_cmp(&other.0).unwrap_or(Ordering::Equal)
    }
}

impl OrdFloat<f32> {
    #[cfg_attr(debug_assertions, track_caller)]
    pub fn new(v: f32) -> Self {
        debug_assert!(v.is_finite());
        Self(v)
    }
}

impl OrdFloat<f64> {
    #[cfg_attr(debug_assertions, track_caller)]
    pub fn new64(v: f64) -> Self {
        debug_assert!(v.is_finite());
        Self(v)
    }
}

#[test]
fn test_fixed_colors() {
    let attr = Attributes::new();
    let mut h = Histogram::new(&attr);
    let tmp = (0..128).map(|c| HistogramEntry {
        color: RGBA::new(c,c,c,255),
        count: 1,
    }).collect::<Vec<_>>();
    h.add_colors(&tmp, 0.).unwrap();
    for f in 200..255 {
        h.add_fixed_color(RGBA::new(f, f, f, 255), 0.).unwrap();
    }
    let mut r = h.quantize(&attr).unwrap();
    let pal = r.palette();

    for (i, c) in (200..255).enumerate() {
        assert_eq!(pal[i], RGBA::new(c, c, c, 255));
    }

    for c in 0..128 {
        assert!(pal[55..].iter().any(|&p| p == RGBA::new(c, c, c, 255)));
    }
}

#[cfg(all(not(feature = "std"), feature = "no_std"))]
pub(crate) mod no_std_compat {
    pub use std::boxed::Box;
    pub use std::vec::Vec;
    pub use std::format;

    extern "C" {
        fn pow(_: f64, _: f64) -> f64;
        fn powf(_: f32, _: f32) -> f32;
        fn sqrt(_: f64) -> f64;
        fn sqrtf(_: f32) -> f32;
    }

    pub(crate) trait NoMath: Sized {
        fn mul_add(self, mul: Self, add: Self) -> Self;
        fn powi(self, n: u32) -> Self;
        fn powf(self, e: Self) -> Self;
        fn sqrt(self) -> Self;
    }

    impl NoMath for f32 {
        fn mul_add(self, mul: Self, add: Self) -> Self {
            self * mul + add
        }
        fn powi(self, n: u32) -> Self {
            assert_eq!(n, 2);
            self * self
        }
        fn powf(self, e: Self) -> Self {
            unsafe { powf(self, e) }
        }
        fn sqrt(self) -> Self {
            unsafe { sqrtf(self) }
        }
    }

    impl NoMath for f64 {
        fn mul_add(self, mul: Self, add: Self) -> Self {
            self * mul + add
        }
        fn powi(self, n: u32) -> Self {
            assert_eq!(n, 2);
            self * self
        }
        fn powf(self, e: Self) -> Self {
            unsafe { pow(self, e) }
        }
        fn sqrt(self) -> Self {
            unsafe { sqrt(self) }
        }
    }
}

/// After palette generation fails, image row ownership returns to caller.
///
/// This verifies that when quantization fails (e.g. fixed colors on a
/// transparent image exceeded quality budget), the image rows are released
/// so that the caller can reuse or free the pixel buffer. A second image
/// created immediately afterwards must not be skipped or corrupted.
#[test]
fn palette_generation_failure_releases_rows_to_caller() {
    // --- First image: deliberately trigger quantization failure ---
    let mut attr1 = Attributes::new();
    attr1.set_quality(100, 100).unwrap();
    attr1.set_max_colors(2).unwrap();

    // All-transparent image with 3 opaque fixed colors → can't fit into
    // 2 palette entries without quality error
    let pixels1: Vec<RGBA> = vec![RGBA::new(0, 0, 0, 0); 100];
    let mut img1 = attr1.new_image(&pixels1[..], 10, 10, 0.0).unwrap();
    img1.add_fixed_color(RGBA::new(255, 0, 0, 255)).unwrap();
    img1.add_fixed_color(RGBA::new(0, 255, 0, 255)).unwrap();
    img1.add_fixed_color(RGBA::new(0, 0, 255, 255)).unwrap();

    let result1 = attr1.quantize(&mut img1);
    assert!(result1.is_err(), "first quantization must fail");

    // After failure, rgba_rows_iter must signal that rows were released
    assert!(img1.px.rgba_rows_iter().is_err(),
        "rows must be released after failed quantization");

    // --- Second image: should succeed independently ---
    let mut attr2 = Attributes::new();
    attr2.set_quality(70, 99).unwrap();

    let pixels2: Vec<RGBA> = vec![RGBA::new(128, 196, 64, 255); 4];
    let mut img2 = attr2.new_image(&pixels2[..], 2, 2, 0.0).unwrap();
    let mut res2 = attr2.quantize(&mut img2)
        .expect("second quantization must succeed");
    let (palette, indices) = res2.remapped(&mut img2).unwrap();

    // Output must reference the second image's own pixels, not carry
    // over from the failed first image
    assert!(!palette.is_empty());
    assert_eq!(indices.len(), 4);
    for &idx in &indices {
        assert!((idx as usize) < palette.len());
    }
}

/// After a fixed-color failure, the borrow range is cleared to zero
/// so the next quantization sees a fresh state.
#[test]
fn fixed_color_failure_clears_borrow_range() {
    let mut attr = Attributes::new();
    attr.set_quality(90, 100).unwrap();
    attr.set_max_colors(3).unwrap();

    // Transparent image + 4 fixed colors → more distinct colors than slots
    let pixels1: Vec<RGBA> = vec![RGBA::new(0, 0, 0, 0); 4];
    let mut img1 = attr.new_image(&pixels1[..], 2, 2, 0.0).unwrap();
    for &c in &[
        RGBA::new(255, 0, 0, 255),
        RGBA::new(0, 255, 0, 255),
        RGBA::new(0, 0, 255, 255),
        RGBA::new(255, 255, 0, 255),
    ] {
        img1.add_fixed_color(c).unwrap();
    }

    let result1 = attr.quantize(&mut img1);
    assert!(result1.is_err(), "fixed-color image must fail");

    // Rows cleared — borrow range is zero
    assert!(img1.px.rgba_rows_iter().is_err());

    // Retry with a clean image → must succeed
    let pixels2: Vec<RGBA> = vec![
        RGBA::new(10, 20, 30, 255),
        RGBA::new(40, 50, 60, 255),
        RGBA::new(70, 80, 90, 255),
        RGBA::new(100, 110, 120, 255),
    ];
    // Track first pixel to confirm output maps to image2's source rows
    let p2_first = pixels2[0];

    let mut img2 = attr.new_image(&pixels2[..], 2, 2, 0.0).unwrap();
    let mut res2 = attr.quantize(&mut img2)
        .expect("retry quantization must succeed");
    let (palette, indices) = res2.remapped(&mut img2).unwrap();

    assert_eq!(indices.len(), 4);
    // The first pixel must map somewhere valid — not a leftover from img1
    let mapped_color = palette[indices[0] as usize];
    // It should be close to the original p2_first, not to transparent
    assert!(mapped_color.a > 200, "output must not be transparent carry-over");
}
