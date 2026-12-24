use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSRange, NSString};
use objc2_metal::{
    MTLCommonCounterSetTimestamp, MTLCounterResultTimestamp, MTLCounterSampleBuffer,
    MTLCounterSampleBufferDescriptor, MTLCounterSamplingPoint, MTLCounterSet, MTLDevice,
    MTLStorageMode,
};

use super::MetalGpu;
use crate::backend::PassTimingSupport;
use crate::resource::{GpuError, ProfilingLevel};

impl MetalGpu {
    #[inline]
    pub fn pass_timing_support(&self) -> PassTimingSupport {
        self.pass_timing_support
    }

    #[inline]
    pub fn profiling_level(&self) -> ProfilingLevel {
        self.profiling_level
    }

    pub fn set_profiling_level(&mut self, level: ProfilingLevel) {
        self.profiling_level = level;
        if !level.is_enabled() {
            self.ring.clear_timings();
            self.timestamp_calibration = None;
        } else if level.is_detailed() && self.timestamp_calibration.is_none() {
            self.timestamp_calibration = Some(self.sample_cpu_gpu_timestamps());
        }
    }

    /// Updates correlated CPU/GPU timestamp calibration non-blockingly and returns the current
    /// conversion factor from `MTLCounterResultTimestamp` ticks to milliseconds (default `1e-6` = 1 ns/tick).
    pub fn update_gpu_ticks_to_ms(&mut self) -> f64 {
        let (cpu_now, gpu_now) = self.sample_cpu_gpu_timestamps();
        if let Some((cpu_prev, gpu_prev)) = self.timestamp_calibration {
            let d_cpu = cpu_now.saturating_sub(cpu_prev);
            let d_gpu = gpu_now.saturating_sub(gpu_prev);
            if d_cpu >= 500_000 && d_gpu > 0 {
                let ratio = (d_cpu as f64) / (d_gpu as f64);
                if ratio.is_finite() && (0.01..=100.0).contains(&ratio) {
                    self.gpu_ticks_to_ms_scale = ratio * 1e-6;
                }
                self.timestamp_calibration = Some((cpu_now, gpu_now));
            }
        } else if cpu_now > 0 && gpu_now > 0 {
            self.timestamp_calibration = Some((cpu_now, gpu_now));
        }
        self.gpu_ticks_to_ms_scale
    }

    #[inline]
    pub fn gpu_ticks_to_ms(&self) -> f64 {
        self.gpu_ticks_to_ms_scale
    }

    /// Creates an optional Metal timestamp `MTLCounterSampleBuffer` when the hardware supports
    /// stage-boundary timestamp counters; returns `Ok(None)` for safe fallback to `GPUStartTime..GPUEndTime` (§6.1).
    pub fn create_timestamp_sample_buffer(
        &self,
        sample_count: usize,
        label: &str,
    ) -> Result<Option<Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>>, GpuError> {
        if !self.pass_timing_support.can_time_passes() || sample_count == 0 {
            return Ok(None);
        }
        let Some(ref cs) = self.timestamp_counter_set else {
            return Ok(None);
        };
        let desc = MTLCounterSampleBufferDescriptor::new();
        desc.setCounterSet(Some(cs));
        desc.setStorageMode(MTLStorageMode::Shared);
        unsafe {
            desc.setSampleCount(sample_count);
        }
        desc.setLabel(&NSString::from_str(label));
        match self.device.newCounterSampleBufferWithDescriptor_error(&desc) {
            Ok(buf) => Ok(Some(buf)),
            Err(_) => Ok(None),
        }
    }

    /// Samples correlated `(cpu_timestamp, gpu_timestamp)` ticks from Metal for calibrating pass counter deltas.
    pub fn sample_cpu_gpu_timestamps(&self) -> (u64, u64) {
        let mut cpu_ts: u64 = 0;
        let mut gpu_ts: u64 = 0;
        unsafe {
            self.device.sampleTimestamps_gpuTimestamp(
                NonNull::from(&mut cpu_ts),
                NonNull::from(&mut gpu_ts),
            );
        }
        (cpu_ts, gpu_ts)
    }

    /// Resolves a start/end timestamp sample pair into milliseconds, returning `None` if unavailable or invalid.
    pub fn resolve_timestamp_range_ms(
        sample_buf: &ProtocolObject<dyn MTLCounterSampleBuffer>,
        start_idx: usize,
        end_idx: usize,
        gpu_ticks_to_ms: f64,
    ) -> Option<f64> {
        if end_idx <= start_idx || end_idx >= sample_buf.sampleCount() || gpu_ticks_to_ms <= 0.0 {
            return None;
        }
        let count = end_idx - start_idx + 1;
        let data = unsafe { sample_buf.resolveCounterRange(NSRange::new(start_idx, count)) }?;
        let raw = data.to_vec();
        let entry_size = std::mem::size_of::<MTLCounterResultTimestamp>();
        if raw.len() < count * entry_size {
            return None;
        }
        let t0 = u64::from_ne_bytes(raw[0..8].try_into().ok()?);
        let last_off = (count - 1) * entry_size;
        let t1 = u64::from_ne_bytes(raw[last_off..last_off + 8].try_into().ok()?);
        if t0 == u64::MAX || t1 == u64::MAX || t1 < t0 {
            return None;
        }
        Some((t1 - t0) as f64 * gpu_ticks_to_ms)
    }
}

pub(super) fn probe_pass_timing_support(
    device: &ProtocolObject<dyn MTLDevice>,
) -> (
    PassTimingSupport,
    Option<Retained<ProtocolObject<dyn MTLCounterSet>>>,
) {
    let mut timestamp_set: Option<Retained<ProtocolObject<dyn MTLCounterSet>>> = None;
    if let Some(sets) = device.counterSets() {
        let target = unsafe { MTLCommonCounterSetTimestamp };
        let count = sets.count();
        for idx in 0..count {
            let cs = sets.objectAtIndex(idx);
            if cs.name().isEqualToString(target) {
                timestamp_set = Some(cs);
                break;
            }
        }
    }
    let support = PassTimingSupport {
        has_timestamp_counter_set: timestamp_set.is_some(),
        supports_stage_boundary: device
            .supportsCounterSampling(MTLCounterSamplingPoint::AtStageBoundary),
        supports_draw_boundary: device
            .supportsCounterSampling(MTLCounterSamplingPoint::AtDrawBoundary),
        supports_dispatch_boundary: device
            .supportsCounterSampling(MTLCounterSamplingPoint::AtDispatchBoundary),
        supports_blit_boundary: device
            .supportsCounterSampling(MTLCounterSamplingPoint::AtBlitBoundary),
    };
    (support, timestamp_set)
}
