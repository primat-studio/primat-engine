use std::sync::Arc;

use ash::vk;

use super::VulkanGpu;
use super::loader::VulkanDeviceCore;
use crate::backend::PassTimingSupport;
use crate::resource::{GpuError, ProfilingLevel};

/// Managed RAII wrapper around a Vulkan `TIMESTAMP` `VkQueryPool` for per-pass GPU stage timing.
pub struct VulkanTimestampPool {
    core: Arc<VulkanDeviceCore>,
    pool: vk::QueryPool,
    sample_count: u32,
    timestamp_mask: u64,
}

impl VulkanTimestampPool {
    #[inline]
    pub fn raw(&self) -> vk::QueryPool {
        self.pool
    }

    #[inline]
    pub fn sample_count(&self) -> usize {
        self.sample_count as usize
    }

    #[inline]
    pub fn reset(&self, cmd_buf: vk::CommandBuffer, first_query: u32, query_count: u32) {
        unsafe {
            self.core
                .device
                .cmd_reset_query_pool(cmd_buf, self.pool, first_query, query_count);
        }
    }

    #[inline]
    pub fn write_timestamp(
        &self,
        cmd_buf: vk::CommandBuffer,
        stage: vk::PipelineStageFlags2,
        query_idx: u32,
    ) {
        unsafe {
            self.core
                .device
                .cmd_write_timestamp2(cmd_buf, stage, self.pool, query_idx);
        }
    }

    pub fn resolve_range_ms(
        &self,
        start_idx: usize,
        end_idx: usize,
        gpu_ticks_to_ms: f64,
    ) -> Option<f64> {
        if end_idx <= start_idx
            || end_idx >= self.sample_count as usize
            || gpu_ticks_to_ms <= 0.0
        {
            return None;
        }
        let mut t0 = [0u64; 1];
        let mut t1 = [0u64; 1];
        unsafe {
            self.core
                .device
                .get_query_pool_results(
                    self.pool,
                    start_idx as u32,
                    &mut t0,
                    vk::QueryResultFlags::TYPE_64,
                )
                .ok()?;
            self.core
                .device
                .get_query_pool_results(
                    self.pool,
                    end_idx as u32,
                    &mut t1,
                    vk::QueryResultFlags::TYPE_64,
                )
                .ok()?;
        }
        let delta = t1[0].wrapping_sub(t0[0]) & self.timestamp_mask;
        Some((delta as f64) * gpu_ticks_to_ms)
    }
}

impl Drop for VulkanTimestampPool {
    fn drop(&mut self) {
        unsafe {
            self.core.device.destroy_query_pool(self.pool, None);
        }
    }
}

impl VulkanGpu {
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
        }
    }

    #[inline]
    pub fn gpu_ticks_to_ms(&self) -> f64 {
        self.gpu_ticks_to_ms_scale
    }

    #[inline]
    pub fn update_gpu_ticks_to_ms(&mut self) -> f64 {
        self.gpu_ticks_to_ms_scale
    }

    /// Creates an optional `VulkanTimestampPool` when hardware timestamps are supported,
    /// returning `Ok(None)` for safe fallback when unsupported.
    pub fn create_timestamp_sample_buffer(
        &self,
        sample_count: usize,
        _label: &str,
    ) -> Result<Option<VulkanTimestampPool>, GpuError> {
        if !self.pass_timing_support.can_time_passes() || sample_count == 0 {
            return Ok(None);
        }
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(sample_count as u32);
        match unsafe { self.core.device.create_query_pool(&info, None) } {
            Ok(pool) => Ok(Some(VulkanTimestampPool {
                core: Arc::clone(&self.core),
                pool,
                sample_count: sample_count as u32,
                timestamp_mask: timestamp_mask_for_bits(self.core.timestamp_valid_bits),
            })),
            Err(_) => Ok(None),
        }
    }

    #[inline]
    pub fn resolve_timestamp_range_ms(
        sample_buf: &VulkanTimestampPool,
        start_idx: usize,
        end_idx: usize,
        gpu_ticks_to_ms: f64,
    ) -> Option<f64> {
        sample_buf.resolve_range_ms(start_idx, end_idx, gpu_ticks_to_ms)
    }
}

pub(super) fn timestamp_mask_for_bits(bits: u32) -> u64 {
    if bits == 0 {
        0
    } else if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

pub(super) fn probe_pass_timing_support(core: &VulkanDeviceCore) -> PassTimingSupport {
    let ok = core.timestamp_compute_and_graphics
        && core.timestamp_valid_bits > 0
        && core.timestamp_period_ns > 0.0;
    PassTimingSupport {
        has_timestamp_counter_set: ok,
        supports_stage_boundary: ok,
        supports_draw_boundary: ok,
        supports_dispatch_boundary: ok,
        supports_blit_boundary: ok,
    }
}

pub(super) fn read_frame_slot_gpu_ms(
    core: &VulkanDeviceCore,
    pool: vk::QueryPool,
    slot: usize,
    timestamp_mask: u64,
    gpu_ticks_to_ms: f64,
) -> Option<f64> {
    if pool == vk::QueryPool::null() || timestamp_mask == 0 || gpu_ticks_to_ms <= 0.0 {
        return None;
    }
    let mut pair = [0u64; 2];
    let res = unsafe {
        core.device.get_query_pool_results(
            pool,
            (slot * 2) as u32,
            &mut pair,
            vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
        )
    };
    if res.is_err() {
        return None;
    }
    let delta = pair[1].wrapping_sub(pair[0]) & timestamp_mask;
    let ms = (delta as f64) * gpu_ticks_to_ms;
    // Clamp non-negative tiny completions to 1 tick when timestamps succeeded so Basic profiling observes > 0.0ms.
    Some(ms.max(gpu_ticks_to_ms))
}
