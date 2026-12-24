use std::sync::Arc;

use crate::resource::SubmissionSerial;

#[cfg(all(target_os = "macos", not(feature = "test-vulkan")))]
pub mod metal;

#[cfg(any(not(target_os = "macos"), feature = "test-vulkan"))]
pub mod vulkan;

/// Callback invoked asynchronously when a GPU submission finishes executing.
pub type CompletionWakeup = Arc<dyn Fn(SubmissionSerial) + Send + Sync>;

/// Capability summary for optional per-pass GPU hardware timestamp counter sampling,
/// falling back safely to command-buffer execution duration when unavailable (§6.1, §6.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PassTimingSupport {
    pub has_timestamp_counter_set: bool,
    pub supports_stage_boundary: bool,
    pub supports_draw_boundary: bool,
    pub supports_dispatch_boundary: bool,
    pub supports_blit_boundary: bool,
}

impl PassTimingSupport {
    #[inline]
    pub fn can_time_passes(&self) -> bool {
        self.has_timestamp_counter_set && self.supports_stage_boundary
    }
}

/// Converts an IEEE 754 binary16 half-float bit pattern to `f32`.
pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            f32::from_bits(sign | (e << 23) | (m << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | (0xFF << 23) | (mant << 13))
    } else {
        let e = exp + (127 - 15);
        f32::from_bits(sign | (e << 23) | (mant << 13))
    }
}
