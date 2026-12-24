//! Runtime-configurable Metal GPU pass timestamp counter support (`Off` / `Basic` / `Detailed`)
//! with lazy 2-slot `MTLCounterSampleBuffer` allocation and non-blocking asynchronous resolution (§6.1).

use primat_gpu::metal_sys::objc2::rc::Retained;
use primat_gpu::metal_sys::objc2::runtime::ProtocolObject;
use primat_gpu::metal_sys::objc2_metal::{
    MTLCommandBuffer, MTLComputeCommandEncoder, MTLComputePassDescriptor, MTLCounterSampleBuffer,
    MTLRenderPassDescriptor,
};
use primat_gpu::{
    FRAME_SLOT_COUNT, GpuError, MetalGpu, PassTimingSupport, ProfilingLevel, SubmissionSerial,
    WorkLifecycle,
};
use primat_view3d::ViewId;

pub use crate::view_state::{
    PendingSlotPassTimings, ResolvedPassTimings, TIMESTAMP_SAMPLES_PER_SLOT, TS_FORWARD_END,
    TS_FORWARD_START, TS_GTAO_END, TS_GTAO_START, TS_POST_END, TS_POST_START, TS_SHADOW_END,
    TS_SHADOW_START, TS_SSR_END, TS_SSR_START,
};

pub const MTL_COUNTER_DONT_SAMPLE: usize = usize::MAX;

/// Tracks per-device Metal counter sampling capability and lazy per-slot timestamp buffers.
///
/// Allocates zero `MTLCounterSampleBuffer`s while `ProfilingLevel` is `Off` (default) or `Basic`.
pub struct PassTimingState {
    pub support: PassTimingSupport,
    sample_buffers:
        [Option<Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>>; FRAME_SLOT_COUNT],
    pending_slots: [Option<PendingSlotPassTimings>; FRAME_SLOT_COUNT],
    latest_by_view: std::collections::HashMap<ViewId, (SubmissionSerial, ResolvedPassTimings)>,
}

impl PassTimingState {
    pub fn new(gpu: &MetalGpu) -> Result<Self, GpuError> {
        Ok(Self {
            support: gpu.pass_timing_support(),
            sample_buffers: [None, None],
            pending_slots: [None, None],
            latest_by_view: std::collections::HashMap::new(),
        })
    }

    #[inline]
    pub fn has_pass_counters(&self) -> bool {
        self.support.can_time_passes()
    }

    pub fn clear(&mut self) {
        self.pending_slots = [None, None];
        self.latest_by_view.clear();
    }

    pub fn remove_view(&mut self, view_id: ViewId) {
        self.latest_by_view.remove(&view_id);
        for slot in &mut self.pending_slots {
            if slot.is_some_and(|p| p.view_id == view_id) {
                *slot = None;
            }
        }
    }

    /// Non-blockingly resolves any already-completed slot timestamp ranges into `latest_by_view`.
    pub fn reconcile_completed(&mut self, gpu: &MetalGpu) {
        if gpu.profiling_level() != ProfilingLevel::Detailed {
            if !gpu.profiling_level().is_enabled() {
                self.clear();
            }
            return;
        }
        let ticks_to_ms = gpu.gpu_ticks_to_ms();
        for slot_idx in 0..FRAME_SLOT_COUNT {
            let Some(pending) = self.pending_slots[slot_idx] else {
                continue;
            };
            match gpu.ring().work_state(pending.tx_id, pending.serial) {
                WorkLifecycle::Completed => {
                    if let Some(ref sb) = self.sample_buffers[slot_idx] {
                        let resolved = ResolvedPassTimings {
                            shadow_ms: if pending.has_shadow {
                                MetalGpu::resolve_timestamp_range_ms(
                                    sb,
                                    TS_SHADOW_START,
                                    TS_SHADOW_END,
                                    ticks_to_ms,
                                )
                                .unwrap_or(0.0)
                            } else {
                                0.0
                            },
                            gtao_ms: if pending.has_gtao {
                                MetalGpu::resolve_timestamp_range_ms(
                                    sb,
                                    TS_GTAO_START,
                                    TS_GTAO_END,
                                    ticks_to_ms,
                                )
                                .unwrap_or(0.0)
                            } else {
                                0.0
                            },
                            forward_ms: if pending.has_forward {
                                MetalGpu::resolve_timestamp_range_ms(
                                    sb,
                                    TS_FORWARD_START,
                                    TS_FORWARD_END,
                                    ticks_to_ms,
                                )
                                .unwrap_or(0.0)
                            } else {
                                0.0
                            },
                            ssr_ms: if pending.has_ssr {
                                MetalGpu::resolve_timestamp_range_ms(
                                    sb,
                                    TS_SSR_START,
                                    TS_SSR_END,
                                    ticks_to_ms,
                                )
                                .unwrap_or(0.0)
                            } else {
                                0.0
                            },
                            post_ms: if pending.has_post {
                                MetalGpu::resolve_timestamp_range_ms(
                                    sb,
                                    TS_POST_START,
                                    TS_POST_END,
                                    ticks_to_ms,
                                )
                                .unwrap_or(0.0)
                            } else {
                                0.0
                            },
                        };
                        self.latest_by_view
                            .insert(pending.view_id, (pending.serial, resolved));
                    }
                    self.pending_slots[slot_idx] = None;
                }
                WorkLifecycle::Cancelled | WorkLifecycle::Failed => {
                    self.pending_slots[slot_idx] = None;
                }
                WorkLifecycle::Encoded | WorkLifecycle::Submitted => {}
            }
        }
    }

    /// Lazily acquires the `MTLCounterSampleBuffer` for `frame_slot` when `ProfilingLevel::Detailed`
    /// is active and stage-boundary timestamps are supported by the GPU; returns `None` otherwise.
    pub fn prepare_slot_buffer(
        &mut self,
        gpu: &MetalGpu,
        frame_slot: usize,
    ) -> Option<Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>> {
        self.reconcile_completed(gpu);
        if gpu.profiling_level() != ProfilingLevel::Detailed || !self.support.can_time_passes() {
            return None;
        }
        let idx = frame_slot % FRAME_SLOT_COUNT;
        if self.sample_buffers[idx].is_none() {
            let label = format!("primat_render3d_ts_slot{idx}");
            if let Ok(Some(buf)) =
                gpu.create_timestamp_sample_buffer(TIMESTAMP_SAMPLES_PER_SLOT, &label)
            {
                self.sample_buffers[idx] = Some(buf);
            }
        }
        self.sample_buffers[idx].clone()
    }

    pub fn record_pending_slot(&mut self, frame_slot: usize, pending: PendingSlotPassTimings) {
        self.pending_slots[frame_slot % FRAME_SLOT_COUNT] = Some(pending);
    }

    #[inline]
    pub fn latest_for_view(
        &self,
        view_id: ViewId,
    ) -> Option<(SubmissionSerial, ResolvedPassTimings)> {
        self.latest_by_view.get(&view_id).copied()
    }
}

/// Attaches optional stage-boundary start/end sample indices to `rpd` when `sample_buf` is `Some`.
pub fn attach_render_pass_timestamps(
    rpd: &MTLRenderPassDescriptor,
    sample_buf: Option<&ProtocolObject<dyn MTLCounterSampleBuffer>>,
    start_idx: Option<usize>,
    end_idx: Option<usize>,
    vertex_only_end: bool,
) {
    let Some(buf) = sample_buf else {
        return;
    };
    if start_idx.is_none() && end_idx.is_none() {
        return;
    }
    unsafe {
        let att = rpd.sampleBufferAttachments().objectAtIndexedSubscript(0);
        att.setSampleBuffer(Some(buf));
        att.setStartOfVertexSampleIndex(start_idx.unwrap_or(MTL_COUNTER_DONT_SAMPLE));
        att.setStartOfFragmentSampleIndex(MTL_COUNTER_DONT_SAMPLE);
        if vertex_only_end {
            att.setEndOfVertexSampleIndex(end_idx.unwrap_or(MTL_COUNTER_DONT_SAMPLE));
            att.setEndOfFragmentSampleIndex(MTL_COUNTER_DONT_SAMPLE);
        } else {
            att.setEndOfVertexSampleIndex(MTL_COUNTER_DONT_SAMPLE);
            att.setEndOfFragmentSampleIndex(end_idx.unwrap_or(MTL_COUNTER_DONT_SAMPLE));
        }
    }
}

/// Opens a `MTLComputeCommandEncoder` with optional stage-boundary timestamp attachments.
pub fn begin_compute_encoder_timed(
    cmd_buf: &ProtocolObject<dyn MTLCommandBuffer>,
    sample_buf: Option<&ProtocolObject<dyn MTLCounterSampleBuffer>>,
    start_idx: Option<usize>,
    end_idx: Option<usize>,
) -> Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>> {
    if let Some(buf) = sample_buf
        && (start_idx.is_some() || end_idx.is_some())
    {
        let cpd = MTLComputePassDescriptor::new();
        unsafe {
            let att = cpd.sampleBufferAttachments().objectAtIndexedSubscript(0);
            att.setSampleBuffer(Some(buf));
            att.setStartOfEncoderSampleIndex(start_idx.unwrap_or(MTL_COUNTER_DONT_SAMPLE));
            att.setEndOfEncoderSampleIndex(end_idx.unwrap_or(MTL_COUNTER_DONT_SAMPLE));
        }
        cmd_buf.computeCommandEncoderWithDescriptor(&cpd)
    } else {
        cmd_buf.computeCommandEncoder()
    }
}
