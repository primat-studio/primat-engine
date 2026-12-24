//! Runtime-configurable Vulkan 1.4 GPU pass timestamp query support (`Off` / `Basic` / `Detailed`)
//! with lazy 2-slot `VulkanTimestampPool` allocation and non-blocking asynchronous resolution (§6.1).

use primat_gpu::vulkan_sys::vk;
use primat_gpu::{
    FRAME_SLOT_COUNT, GpuError, PassTimingSupport, ProfilingLevel, SubmissionSerial, TransactionId,
    VulkanGpu, VulkanTimestampPool, WorkLifecycle,
};
use primat_view3d::ViewId;

pub use crate::view_state::{
    PendingSlotPassTimings, ResolvedPassTimings, TIMESTAMP_SAMPLES_PER_SLOT, TS_FORWARD_END,
    TS_FORWARD_START, TS_GTAO_END, TS_GTAO_START, TS_POST_END, TS_POST_START, TS_SHADOW_END,
    TS_SHADOW_START, TS_SSR_END, TS_SSR_START,
};

const MAX_TIMED_VIEWS_PER_SLOT: usize = 8;
const POOL_QUERIES_PER_SLOT: usize = TIMESTAMP_SAMPLES_PER_SLOT * MAX_TIMED_VIEWS_PER_SLOT;

#[derive(Debug, Clone, Copy)]
pub struct PendingVkViewTimings {
    pub base_query: usize,
    pub info: PendingSlotPassTimings,
}

/// Active timestamp recording handle for one view within a `FrameTransaction`.
pub struct ActiveTimestampRecorder<'a> {
    pool: &'a VulkanTimestampPool,
    base_query: u32,
}

impl<'a> ActiveTimestampRecorder<'a> {
    #[inline]
    pub fn write_start(&self, cmd_buf: vk::CommandBuffer, rel_idx: usize) {
        self.pool.write_timestamp(
            cmd_buf,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            self.base_query + rel_idx as u32,
        );
    }

    #[inline]
    pub fn write_end(&self, cmd_buf: vk::CommandBuffer, rel_idx: usize) {
        self.pool.write_timestamp(
            cmd_buf,
            vk::PipelineStageFlags2::ALL_COMMANDS,
            self.base_query + rel_idx as u32,
        );
    }
}

pub struct PassTimingState {
    pub support: PassTimingSupport,
    pools: [Option<VulkanTimestampPool>; FRAME_SLOT_COUNT],
    slot_tx_state: [Option<(TransactionId, usize)>; FRAME_SLOT_COUNT],
    pending_slots: [Vec<PendingVkViewTimings>; FRAME_SLOT_COUNT],
    latest_by_view: std::collections::HashMap<ViewId, (SubmissionSerial, ResolvedPassTimings)>,
}

impl PassTimingState {
    pub fn new(gpu: &VulkanGpu) -> Result<Self, GpuError> {
        Ok(Self {
            support: gpu.pass_timing_support(),
            pools: [None, None],
            slot_tx_state: [None, None],
            pending_slots: [Vec::new(), Vec::new()],
            latest_by_view: std::collections::HashMap::new(),
        })
    }

    #[inline]
    pub fn has_pass_counters(&self) -> bool {
        self.support.can_time_passes()
    }

    pub fn clear(&mut self) {
        for v in &mut self.pending_slots {
            v.clear();
        }
        self.slot_tx_state = [None, None];
        self.latest_by_view.clear();
    }

    pub fn remove_view(&mut self, view_id: ViewId) {
        self.latest_by_view.remove(&view_id);
        for v in &mut self.pending_slots {
            v.retain(|p| p.info.view_id != view_id);
        }
    }

    pub fn reconcile_completed(&mut self, gpu: &VulkanGpu) {
        if gpu.profiling_level() != ProfilingLevel::Detailed {
            if !gpu.profiling_level().is_enabled() {
                self.clear();
            }
            return;
        }
        let ticks_to_ms = gpu.gpu_ticks_to_ms();
        for slot_idx in 0..FRAME_SLOT_COUNT {
            if self.pending_slots[slot_idx].is_empty() {
                continue;
            }
            let first = self.pending_slots[slot_idx][0].info;
            match gpu.ring().work_state(first.tx_id, first.serial) {
                WorkLifecycle::Completed => {
                    if let Some(ref pool) = self.pools[slot_idx] {
                        for item in self.pending_slots[slot_idx].drain(..) {
                            let bq = item.base_query;
                            let p = item.info;
                            let resolved = ResolvedPassTimings {
                                shadow_ms: if p.has_shadow {
                                    VulkanGpu::resolve_timestamp_range_ms(
                                        pool,
                                        bq + TS_SHADOW_START,
                                        bq + TS_SHADOW_END,
                                        ticks_to_ms,
                                    )
                                    .map(|ms| ms.max(ticks_to_ms))
                                    .unwrap_or(0.0)
                                } else {
                                    0.0
                                },
                                gtao_ms: if p.has_gtao {
                                    VulkanGpu::resolve_timestamp_range_ms(
                                        pool,
                                        bq + TS_GTAO_START,
                                        bq + TS_GTAO_END,
                                        ticks_to_ms,
                                    )
                                    .map(|ms| ms.max(ticks_to_ms))
                                    .unwrap_or(0.0)
                                } else {
                                    0.0
                                },
                                forward_ms: if p.has_forward {
                                    VulkanGpu::resolve_timestamp_range_ms(
                                        pool,
                                        bq + TS_FORWARD_START,
                                        bq + TS_FORWARD_END,
                                        ticks_to_ms,
                                    )
                                    .map(|ms| ms.max(ticks_to_ms))
                                    .unwrap_or(0.0)
                                } else {
                                    0.0
                                },
                                ssr_ms: if p.has_ssr {
                                    VulkanGpu::resolve_timestamp_range_ms(
                                        pool,
                                        bq + TS_SSR_START,
                                        bq + TS_SSR_END,
                                        ticks_to_ms,
                                    )
                                    .map(|ms| ms.max(ticks_to_ms))
                                    .unwrap_or(0.0)
                                } else {
                                    0.0
                                },
                                post_ms: if p.has_post {
                                    VulkanGpu::resolve_timestamp_range_ms(
                                        pool,
                                        bq + TS_POST_START,
                                        bq + TS_POST_END,
                                        ticks_to_ms,
                                    )
                                    .map(|ms| ms.max(ticks_to_ms))
                                    .unwrap_or(0.0)
                                } else {
                                    0.0
                                },
                            };
                            self.latest_by_view.insert(p.view_id, (p.serial, resolved));
                        }
                    } else {
                        self.pending_slots[slot_idx].clear();
                    }
                }
                WorkLifecycle::Cancelled | WorkLifecycle::Failed => {
                    self.pending_slots[slot_idx].clear();
                }
                WorkLifecycle::Encoded | WorkLifecycle::Submitted => {}
            }
        }
    }

    /// Prepares and resets a 16-query slice in `frame_slot`'s `VulkanTimestampPool` (must be called
    /// OUTSIDE any `vkCmdBeginRendering` scope!).
    pub fn begin_view_recording<'a>(
        &'a mut self,
        gpu: &VulkanGpu,
        frame_slot: usize,
        tx_id: TransactionId,
        cmd_buf: vk::CommandBuffer,
    ) -> Option<(usize, ActiveTimestampRecorder<'a>)> {
        self.reconcile_completed(gpu);
        if gpu.profiling_level() != ProfilingLevel::Detailed || !self.support.can_time_passes() {
            return None;
        }
        let idx = frame_slot % FRAME_SLOT_COUNT;
        if self.pools[idx].is_none() {
            let label = format!("primat_render3d_vk_ts_slot{idx}");
            if let Ok(Some(pool)) = gpu.create_timestamp_sample_buffer(POOL_QUERIES_PER_SLOT, &label)
            {
                self.pools[idx] = Some(pool);
            }
        }
        let view_ordinal = match self.slot_tx_state[idx] {
            Some((prev_tx, count)) if prev_tx == tx_id => {
                if count >= MAX_TIMED_VIEWS_PER_SLOT {
                    return None;
                }
                self.slot_tx_state[idx] = Some((tx_id, count + 1));
                count
            }
            _ => {
                self.pending_slots[idx].clear();
                self.slot_tx_state[idx] = Some((tx_id, 1));
                0
            }
        };
        let base_query = view_ordinal * TIMESTAMP_SAMPLES_PER_SLOT;
        let pool = self.pools[idx].as_ref()?;
        pool.reset(cmd_buf, base_query as u32, TIMESTAMP_SAMPLES_PER_SLOT as u32);
        Some((
            base_query,
            ActiveTimestampRecorder {
                pool,
                base_query: base_query as u32,
            },
        ))
    }

    pub fn record_pending_view(
        &mut self,
        frame_slot: usize,
        base_query: usize,
        info: PendingSlotPassTimings,
    ) {
        self.pending_slots[frame_slot % FRAME_SLOT_COUNT].push(PendingVkViewTimings {
            base_query,
            info,
        });
    }

    #[inline]
    pub fn latest_for_view(
        &self,
        view_id: ViewId,
    ) -> Option<(SubmissionSerial, ResolvedPassTimings)> {
        self.latest_by_view.get(&view_id).copied()
    }
}
